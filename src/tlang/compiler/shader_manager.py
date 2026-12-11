# -------------------------------------------------------------
# @file          shader_manager.py
# @author        Priyangkar Ghosh
# @created       2025-06-04
# @description   ShaderManager: builds the modules of a folder and gives access to them.
# @license       MIT
# -------------------------------------------------------------

import logging

from tlang.compiler.binding_registry import BindingRegistry, context_limits
logger = logging.getLogger(__name__)

import itertools
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from moderngl import Buffer, Context
from tlang.compiler.declarations import normalize_declarations
from tlang.compiler.dependency_manager import DependencyManager
from tlang.errors import (
    SourceLocation, TlangAttributeError, TlangBindingError, TlangBuildError, TlangCompileError,
    TlangDependencyError, TlangError, TlangLinkError, TlangSyntaxError,
)
from tlang.frontend.function_manager import param_type_signature
from tlang.frontend.interface_registry import InterfaceDecl, InterfaceTable, extern_literal
from tlang.compiler.build_cache import BuildCache, LogCapture, LogLine, TreeRecord, cache_enabled, tree_key
from tlang.compiler.shader import Shader, ShaderRecord
from tlang.compiler.shader_group import ShaderGroup
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.runtime.resource_kinds import Declaration, describe
from tlang.runtime.printf_log import DEFAULT_LOG_CAPACITY, PrintfLog, PrintfStream, PrintfTable


def _lookup(table: InterfaceTable, name: str) -> InterfaceDecl | None:
    for decl in table:
        if decl.name == name: return decl
    return None


def _check_duplicate_declarations(
    processors: dict[str, ShaderProcessor], dm: DependencyManager,
) -> dict[str, list[str]]:
    """The errors of each module that has something declared twice among its includes.

    The driver would report a redefinition, in the generated GLSL.
    """
    by_module: dict[str, list[str]] = {}

    for name in processors:
        problems: list[str] = []
        reported: set[tuple] = set()

        def _report(kind: str, ident: str, loc_a: SourceLocation, loc_b: SourceLocation) -> None:
            a, b = sorted((loc_a, loc_b), key=lambda l: (l.module or '', l.line or 0))
            key = (kind, ident, a.module, a.line, b.module, b.line)
            if key in reported: return
            reported.add(key)
            problems.append(f"{kind} '{ident}' is declared twice across the include closure (first at {a}, again at {b})")

        funcs_seen: dict[tuple[str, tuple[str, ...]], SourceLocation] = {}
        consts_seen: dict[str, SourceLocation] = {}
        blocks_seen: dict[str, SourceLocation] = {}

        for dep in dm.resolve_dependencies(name):
            process = processors[dep]

            for fn in process.funcs.items:
                if fn.stage is not None or not fn.exported or fn.conditional: continue
                if (sig := param_type_signature(fn.params)) is None: continue  # unreadable
                key = (fn.name, sig)
                loc = SourceLocation(dep, fn.line_start)
                if (prev := funcs_seen.get(key)) is not None:
                    _report('function', f"{fn.name}({', '.join(sig)})", prev, loc)
                else:
                    funcs_seen[key] = loc

            for decl in process.funcs.decls:
                seen = consts_seen if decl.kind == 'const' else blocks_seen
                label = 'const' if decl.kind == 'const' else f'{decl.kind} block'
                loc = SourceLocation(dep, decl.line)
                if (prev := seen.get(decl.name)) is not None:
                    _report(label, decl.name, prev, loc)
                else:
                    seen[decl.name] = loc

        if problems: by_module[name] = problems

    return by_module


FILE_EXT = '.tlang'
class ShaderManager:
    def __init__(
        self, ctx: Context, version: str, dir: str | os.PathLike | Sequence[str | os.PathLike],
        constants: dict | None = None, strict: bool = True,
        keep_sources: bool = False, debug: bool = False, debug_log_capacity: int = DEFAULT_LOG_CAPACITY,
        cache: bool | None = None, cache_dir: str | os.PathLike | None = None,
    ) -> None:
        self._ctx = ctx
        self._version = version
        self._strict = strict
        # without debug too, as it checks each call's arguments
        self._printf_table = PrintfTable()
        self._printf_log: PrintfLog | None = PrintfLog(ctx, self._printf_table, debug_log_capacity) if debug else None
        self._stdout: PrintfStream | None = PrintfStream(self._printf_log) if self._printf_log is not None else None
        self._keep_sources = keep_sources
        constants = constants if constants is not None else {}

        t0 = time.perf_counter()

        # a relative folder is relative to the file of the immediate caller
        caller = Path(sys._getframe(1).f_code.co_filename).resolve().parent
        roots = [dir] if isinstance(dir, (str, os.PathLike)) else list(dir)

        sources: list[tuple[str, Path, str]] = []
        found: dict[str, Path] = {}
        for root in roots:
            path = Path(root)
            if not path.is_absolute(): path = (caller / path).resolve()
            if not path.is_dir():
                raise TlangDependencyError(f"Shader directory does not exist: '{path}'", SourceLocation(module=str(root)))

            filepaths = sorted(path.rglob(f'*{FILE_EXT}'))
            if not filepaths:
                raise TlangDependencyError(f"No '{FILE_EXT}' files found under '{path}'", SourceLocation(module=str(root)))

            for fp in filepaths:
                name = '.'.join(fp.relative_to(path).with_suffix('').parts)
                if name in found:
                    raise TlangDependencyError(
                        f"Duplicate module name '{name}' (from '{found[name]}' and '{fp}')", SourceLocation(module=name)
                    )
                found[name] = fp
                try: text = fp.read_text(encoding='utf-8-sig')  # an editor may write a BOM
                except UnicodeDecodeError as e:
                    raise TlangSyntaxError(f"'{fp}' is not UTF-8: {e}", SourceLocation(module=name)) from None
                sources.append((name, fp, text))

        self._shaders: dict[str, Shader] = {}
        self._failures: dict[str, list[Exception]] = {}
        # the modules that failed only because one they include did
        self._blocked: set[str] = set()

        # a hit still links its own programs, as managers mustn't share uniforms
        self.cache_status = 'off'
        store: BuildCache | None = None
        key = ''
        if ctx is not None and cache_enabled(cache):
            try:
                key = tree_key(
                    {name: text for name, _, text in sources}, constants, version,
                    {'strict': strict, 'keep_sources': keep_sources, 'debug': debug,
                     'debug_log_capacity': debug_log_capacity},
                    context_limits(ctx),
                )
            except Exception as e:
                logger.info("Not caching this build, as its constants can't be hashed: %s", e)
        if key:
            store = BuildCache(cache_dir)
            record, self.cache_status = store.get(key)
            if record is not None and not self._load_tree(ctx, version, record, keep_sources, debug):
                first = next(iter(self._failures.values()))[0]
                logger.warning("Cached shader build %s failed to link (%s); discarding it and rebuilding", key[:12], first)
                store.forget(key)
                self._shaders, self._failures = {}, {}
                self._printf_table.restore([], [])
                self.cache_status = 'miss'

        if self.cache_status in ('off', 'miss'):
            if store is None:
                self._build_tree(ctx, version, sources, constants, keep_sources, debug)
            else:
                capture = LogCapture()
                with capture.capture():
                    self._build_tree(ctx, version, sources, constants, keep_sources, debug)
                if not self._failures: self._store_tree(store, key, capture.lines)

        self._name_conflicts = self._find_name_conflicts()

        if self._strict and self._failures:
            named = [(name, err) for name, errs in self._failures.items() for err in errs]
            # a module that only includes a failed one adds nothing
            causes = [(name, err) for name, err in named if name not in self._blocked]
            if len(causes) == 1:
                raise causes[0][1]  # keeps its type

            lines = '\n'.join(f'{name}: {err}' for name, err in named)
            raise TlangBuildError(
                f"{len(self._failures)} shader module(s) failed to build:\n{lines}",
                failures=dict(self._failures),
            )

        t1 = time.perf_counter()
        logger.info(
            'Built and compiled %d shaders in %.2f seconds',
            len(self._shaders), t1 - t0
        )

        self._buffer_source: Mapping[str, Buffer] | None = None

    def _fail_module(self, name: str, err: Exception, stage: str) -> None:
        """Records that a module can't be built. The constructor raises it if `strict`."""
        logger.error("Shader module '%s' failed while %s: %s", name, stage, err)
        self._failures.setdefault(name, []).append(err)

    @staticmethod
    def _failed_include(dm: DependencyManager, name: str, failed: set[str]) -> str | None:
        """The nearest failed module that `name` includes, or None."""
        seen, queue = {name}, [name]
        while queue:
            node = queue.pop(0)
            for dep in sorted(dm.dps_graph.get(node, ())):
                if dep in failed: return dep
                if dep in seen: continue
                seen.add(dep)
                queue.append(dep)
        return None

    def _drop_blocked(self, dm: DependencyManager, processors: dict[str, ShaderProcessor]) -> None:
        """Drops the modules that failed, and those with an include that failed or isn't there."""
        failed = set(self._failures)
        for name in list(processors):
            if name not in failed:
                try:
                    if (bad := self._failed_include(dm, name, failed)) is not None:
                        self._blocked.add(name)
                        raise TlangDependencyError(
                            f"[include({bad})] failed to build, so '{name}' cannot either (see '{bad}' for the cause)",
                            SourceLocation(module=name),
                        )
                    dm.resolve_dependencies(name)
                except TlangDependencyError as e:
                    self._fail_module(name, e, 'resolving its includes')
            if name in self._failures: del processors[name]

    def _build_tree(
        self, ctx: Context, version: str, sources: list[tuple[str, Path, str]], constants: dict,
        keep_sources: bool, debug: bool,
    ) -> None:
        # a module that fails leaves the rest to build
        dm = DependencyManager(constants)
        processors: dict[str, ShaderProcessor] = {}
        for name, fp, text in sources:
            try:
                process = ShaderProcessor(name, text, strict=self._strict)
                # before dm.register, which copies the text
                process.resolve_externs(constants)
            except Exception as e:
                self._fail_module(name, e, 'processing its source')
                continue
            processors[name] = process
            dm.register(process)

        self._drop_blocked(dm, processors)

        # before the constants are filled in, as the sizes of an interface's arrays may be some
        for name, process in list(processors.items()):
            iface_problems: list[str] = []
            merged = InterfaceTable()
            for dep in dm.resolve_dependencies(name):
                for decl in processors[dep].interfaces:
                    if (existing := _lookup(merged, decl.name)) is None: continue
                    if existing.signature == decl.signature: continue
                    a_txt, b_txt = ShaderProcessor._first_signature_diff(existing, decl)
                    iface_problems.append(
                        f"{name}: '{decl.name}' is declared differently in two modules: "
                        f"{existing.location} has '{a_txt}' but {decl.location} has '{b_txt}'"
                    )
                merged = processors[dep].interfaces.merged_with(merged)
            try:
                if iface_problems:
                    if self._strict: raise TlangAttributeError('\n'.join(iface_problems))
                    for line in iface_problems: logger.warning("%s (continuing: strict=False)", line)
                process.resolve_interfaces(merged)
            except Exception as e:
                self._fail_module(name, e, 'resolving its interfaces')
        self._drop_blocked(dm, processors)

        warned: set[str] = set()
        for name, problems in _check_duplicate_declarations(processors, dm).items():
            if self._strict:
                self._fail_module(name, TlangAttributeError('\n'.join(problems)), 'checking its include closure')
                continue
            for line in problems:
                if line in warned: continue
                warned.add(line)
                logger.warning("%s (continuing: strict=False)", line)
        self._drop_blocked(dm, processors)

        # dm.build leaves out the functions' bodies
        for name, process in list(processors.items()):
            try:
                for func in process.funcs.items:
                    for index, line in func.line_body.items():
                        line.data = dm.render(line.data, process.name, line=index)
                    func.config = [dm.render(cfg, process.name, line=func.line_start) for cfg in func.config]
            except Exception as e:
                self._fail_module(name, e, 'substituting constants')

        # ranked over the whole tree, so that a block has the same binding in every kernel
        commons: dict[str, str] = {}
        for name in processors:
            if name in self._failures: continue
            try:
                commons[name] = dm.build(name)
            except Exception as e:
                # the module at fault may be one it includes
                at_fault = e.location.module if isinstance(e, TlangError) and e.location else name
                if at_fault not in self._failures: self._fail_module(at_fault, e, 'substituting constants')
        self._drop_blocked(dm, processors)
        commons = {name: text for name, text in commons.items() if name in processors}
        usage = BindingRegistry.compute_usage({name: normalize_declarations(text) for name, text in commons.items()})
        pref_rank = BindingRegistry.preference_rank(usage)

        # all are tried before any raises
        for name, common in commons.items():
            process = processors[name]

            # the functions of all it includes, for the error about one that isn't exported
            dep_plain_funcs: dict[str, str] = {}
            for dep in dm.resolve_dependencies(name):
                if dep == name: continue
                process.ext.update(processors[dep].ext)
                for fn in processors[dep].funcs.items:
                    if fn.stage is None: dep_plain_funcs.setdefault(fn.name, dep)

            try:
                variant_shaders = self._build_precompiled_variants(
                    ctx, version, name, process, dm, pref_rank, dep_plain_funcs, keep_sources,
                    self._strict, debug=debug, printf_table=self._printf_table,
                    printf_log=self._printf_log,
                )
                shader = Shader(
                    ctx, name, version, common, process, pref_rank, strict=self._strict,
                    dep_plain_funcs=dep_plain_funcs, keep_sources=keep_sources,
                    debug=debug, printf_table=self._printf_table, printf_log=self._printf_log,
                    variants=variant_shaders,
                )
            except (TlangCompileError, TlangLinkError, TlangBindingError) as e:
                self._failures[name] = [e]  # logged where it happened
                continue
            except Exception as e:
                self._fail_module(name, e, 'building')
                continue

            self._shaders[name] = shader
            if not shader.ok: self._failures[name] = shader.failures

    def _store_tree(self, store: BuildCache, key: str, log: list[LogLine]) -> None:
        shaders: dict[str, ShaderRecord] = {}
        for name, shader in self._shaders.items():
            if (rec := shader.record()) is None: return
            shaders[name] = rec
        formats, callsites = self._printf_table.snapshot()
        store.put(key, TreeRecord(shaders=shaders, printf_formats=formats, printf_callsites=callsites, log=list(log)))

    def _load_tree(self, ctx: Context, version: str, record: TreeRecord, keep_sources: bool, debug: bool) -> bool:
        """Links a cached tree, and logs its warnings if all of it links. Returns whether it did."""
        self._printf_table.restore(record.printf_formats, record.printf_callsites)

        def make(name: str, rec: ShaderRecord, variants: dict | None = None) -> Shader:
            return Shader(
                ctx, name, version, None, None, strict=self._strict, keep_sources=keep_sources,
                debug=debug, printf_table=self._printf_table, printf_log=self._printf_log,
                variants=variants, record=rec,
            )

        for name, rec in record.shaders.items():
            try:
                variants = {key: make(name, vrec) for key, vrec in rec.variants.items()}
                shader = make(name, rec, variants)
            except Exception as e:
                self._failures[name] = [e]
                continue
            self._shaders[name] = shader
            if not shader.ok: self._failures[name] = shader.failures
        if self._failures: return False
        for line in record.log: logging.getLogger(line.logger).log(line.level, '%s', line.message)
        return True

    @staticmethod
    def _build_precompiled_variants(
        ctx: Context, version: str, name: str, process: ShaderProcessor, dm: DependencyManager,
        pref_rank: dict[str, int], dep_plain_funcs: dict[str, str], keep_sources: bool, strict: bool,
        debug: bool = False, printf_table: 'PrintfTable | None' = None,
        printf_log: 'PrintfLog | None' = None,
    ) -> dict[tuple[tuple[str, Any], ...], Shader]:
        """The module built once for each combination of its `[extern(precompile=[...])]` values.

        It has no other build, as each kernel needs every value.
        """
        axis_decls = [d for d in process.funcs.externs if d.precompile]
        if not axis_decls:
            return {}

        variants: dict[tuple[tuple[str, Any], ...], Shader] = {}
        for combo in itertools.product(*(d.precompile for d in axis_decls)):
            for decl, value in zip(axis_decls, combo):
                decl.value = value
                decl.literal = extern_literal(decl.type_name, value)
                decl.resolved = True
                process.src_map[decl.line].data = f'const {decl.type_name} {decl.name} = {decl.literal};' + decl.trailing

            dm.modules[name] = Shader.build_map(process.module)
            variant_common = dm.build(name)
            key = tuple(sorted((decl.name, value) for decl, value in zip(axis_decls, combo)))
            variants[key] = Shader(
                ctx, name, version, variant_common, process, pref_rank, strict=strict,
                dep_plain_funcs=dep_plain_funcs, keep_sources=keep_sources,
                debug=debug, printf_table=printf_table, printf_log=printf_log,
            )

        for decl in axis_decls:
            decl.value = None
            decl.literal = ''
            decl.resolved = False
            process.src_map[decl.line].data = '\n'
        dm.modules[name] = Shader.build_map(process.module)

        return variants

    @property
    def ctx(self) -> Context: return self._ctx

    def __getitem__(self, name: str) -> Shader | None:
        return self.get_shader(name)

    def __contains__(self, value: str) -> bool:
        return value in self._shaders

    def __getattr__(self, name: str) -> Any:
        """The modules under `name`, so that `shaders.optics.probe_find` is one."""
        if name.startswith('_'): raise AttributeError(name)
        groups = self.__dict__.setdefault('_groups', {})
        group = groups.get(name)
        if group is None:
            if not any(m == name or m.startswith(name + '.') for m in self._shaders):
                raise AttributeError(f"'ShaderManager' has no attribute or module '{name}'")
            group = groups[name] = ShaderGroup(name, self._shaders)
        return group

    @property
    def failures(self) -> dict[str, list[Exception]]:
        """The errors of each module that failed to build."""
        return self._failures

    @property
    def name_conflicts(self) -> dict[str, dict[str, str]]:
        """Names that mean different things to different kernels, which no one `bind` can serve:

            {'size': {'a:kernel': 'uniform (vec2)', 'b:kernel': 'uniform (float)'}}
        """
        return self._name_conflicts

    def _find_name_conflicts(self) -> dict[str, dict[str, str]]:
        """Finds those names, and warns of each once."""
        uses: dict[str, dict[str, Declaration]] = {}
        for module, shader in sorted(self._shaders.items()):
            variants = sorted(shader._variants.items(), key=lambda kv: repr(kv[0])) or [((), shader)]
            for key, built in variants:
                suffix = f"[{', '.join(f'{k}={v!r}' for k, v in key)}]" if key else ''
                for name, artifact in (*built.kernels.items(), *built.pipelines.items()):
                    label = f'{module}:{name}{suffix}'
                    for res, decl in artifact.resource_declarations.items():
                        uses.setdefault(res, {})[label] = decl

        conflicts: dict[str, dict[str, str]] = {}
        for res, by_artifact in sorted(uses.items()):
            if len(set(by_artifact.values())) < 2: continue
            conflicts[res] = {label: describe(decl) for label, decl in by_artifact.items()}
            listing = '; '.join(f'{label} as {text}' for label, text in conflicts[res].items())
            logger.warning(
                "Resource name '%s' means different things across artifacts: %s. One "
                "bind(**resources) dict cannot serve these artifacts together -- rename one if they share one.",
                res, listing,
            )
        return conflicts

    @property
    def declared_blocks(self) -> frozenset[str]:
        """The name of every buffer that some shader of the tree has."""
        names: set[str] = set()
        for shader in self._shaders.values(): names.update(shader.declared_blocks)
        return frozenset(names)

    @property
    def buffer_source(self) -> Mapping[str, Buffer] | None:
        """Where every kernel and pipeline of the tree finds the buffers it isn't given."""
        return self._buffer_source

    @buffer_source.setter
    def buffer_source(self, value: Mapping[str, Buffer] | None) -> None:
        self._buffer_source = value
        for shader in self._shaders.values(): shader.buffer_source = value

    @property
    def stdout(self) -> PrintfStream | None:
        """What the shaders print, or None without `debug`:

            sm.stdout.stream(sink=print)  # on a background thread
            sm.stdout.stop()
            sm.stdout.drain()  # the lines so far
        """
        return self._stdout

    def get_shader(self, name: str, *, allow_failed: bool = False) -> Shader | None:
        """The shader `name`, or None if there is none. One that failed counts if `allow_failed`."""
        shader = self._shaders.get(name)
        if shader is None: return None
        if not allow_failed and not shader.ok: return None
        return shader

