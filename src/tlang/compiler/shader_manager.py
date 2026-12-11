# -------------------------------------------------------------
# @file          shader_manager.py
# @author        Priyangkar Ghosh
# @created       2025-06-04
# @description   Main entry point: compiles all shaders in a directory and gives access to them.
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
    """Same-named top-level declarations -- plain exported functions, `const`s, raw
    `buffer`/`uniform` blocks -- collide the instant two included modules' text lands in
    the same translation unit; the driver reports that as a redefinition at a
    generated-GLSL line number, not in tlang's own terms. This runs over each module's
    MERGED include closure, before any of that text is rendered or handed to a driver.

    Only a plain (no [shader(...)] stage) *exported* function can actually appear in a
    dependent's merged module text (see `ShaderProcessor._create_module` / T15) -- a
    non-exported helper never leaves its own file, so it can't collide with anything
    outside it. A `const`/raw block, by contrast, is always part of that shared text.

    GLSL overloading (same name, different parameter types) is legal and used for real
    (utils.tlang's three `hash` overloads) -- see `param_type_signature`'s own docstring
    for why an unreadable signature is skipped rather than guessed at.

    `dm.resolve_dependencies` already dedupes a module's transitive closure with a
    visited set, so a diamond include graph lists each shared dependency once; nothing
    here needs to guard against comparing a module's declarations against themselves.

    Collects every duplicate across the whole tree and returns them per module -- module name
    -> the collisions in ITS include closure (modules with none are absent) -- so the caller can
    fail exactly the modules that cannot build and keep building the rest. One collision never
    hides another, consistent with `ShaderProcessor._process_global_attrs`.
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
                if (sig := param_type_signature(fn.params)) is None: continue  # unreadable -- stay quiet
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
        # strict: forwarded to every built `Shader`. True raises TlangCompileError/TlangLinkError
        # on a failed compile/link; False logs and continues, leaving that kernel/program missing.
        # keep_sources: forwarded to every built `Shader`. False (default) drops a successfully
        # compiled/linked entry point's generated GLSL once its artifact exists; a failed entry
        # point's source is always kept. True keeps every entry point's source, always.
        # debug: turns on `printf(...)` inside shader code (see references/runtime.md). False
        # (default) is completely inert: every `printf(...)` overload compiles to an empty body
        # with no backing buffer anywhere in the tree -- the driver eliminates it for free. True
        # allocates ONE pinned `PrintfLog` ring buffer (sized for `debug_log_capacity` records,
        # shared by every kernel/pipeline this manager builds) and gives a real body to
        # `printf(...)` in whichever artifacts actually call it. `self.stdout` is the shader's
        # stdout either way -- `None` when `debug=False`.
        #
        # `[extern(precompile=[...])]` needs no flag here at all: everything it builds happens
        # eagerly, inside this constructor, for every declared value -- see the per-module loop
        # below. Nothing about it is deferred, so nothing about it is retained once this
        # constructor returns; a module declaring no `precompile=[...]` axis costs exactly what
        # it always did.
        self._ctx = ctx
        self._version = version
        self._strict = strict
        # Always built, regardless of `debug` -- every printf(...) call site is scanned and its
        # specifier/argument count validated at build time even in a release build; only the
        # GPU-side ring buffer (`_printf_log` below) is debug-only.
        self._printf_table = PrintfTable()
        self._printf_log: PrintfLog | None = PrintfLog(ctx, self._printf_table, debug_log_capacity) if debug else None
        self._stdout: PrintfStream | None = PrintfStream(self._printf_log) if self._printf_log is not None else None
        self._keep_sources = keep_sources
        constants = constants if constants is not None else {}

        t0 = time.perf_counter()

        # `dir` is one folder or several. A module's name is its path relative to its own folder,
        # and one name in two folders raises. A relative folder resolves against the immediate
        # caller's file (sys._getframe(1), cheaper than inspect.stack()). Pass absolute folders
        # if constructing ShaderManager indirectly.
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
        # Modules that failed only because an [include] of theirs failed (see the strict raise).
        self._blocked: set[str] = set()

        # cache: None defers to the TLANG_CACHE environment variable (on unless '0'/'false'/
        # 'off'/'no'); cache_dir: None defers to TLANG_CACHE_DIR, then the per-user default
        # (see `build_cache.default_cache_dir`). A hit skips the whole front end but still links
        # fresh GL objects, so no two managers ever share a program or its uniform state.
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
            # Dependents of a failed module add no information: one real cause is re-raised as is.
            causes = [(name, err) for name, err in named if name not in self._blocked]
            if len(causes) == 1:
                raise causes[0][1]  # sole failure: preserve its exact type/attributes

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

        # buffer source shared by every Shader (and, transitively, every kernel/pipeline) in the
        # tree -- see the `source` property.
        self._buffer_source: Mapping[str, Buffer] | None = None

    def _fail_module(self, name: str, err: Exception, stage: str) -> None:
        """Record that module `name` cannot build. Logged here; raised (once, for the whole
        tree) by the constructor under strict=True, kept in `failures` under strict=False."""
        logger.error("Shader module '%s' failed while %s: %s", name, stage, err)
        self._failures.setdefault(name, []).append(err)

    @staticmethod
    def _failed_include(dm: DependencyManager, name: str, failed: set[str]) -> str | None:
        """The first module in `name`'s [include] closure (breadth-first, sorted for
        determinism) that is in `failed`, or `None`."""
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
        """Drops the modules that failed, and fails those that include one or whose includes can't be resolved."""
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
        # Every stage below is per module: a failing module is recorded in `self._failures` and
        # dropped from `processors`; the rest carry on. The constructor raises (strict=True).
        dm = DependencyManager(constants)
        processors: dict[str, ShaderProcessor] = {}
        for name, fp, text in sources:
            try:
                process = ShaderProcessor(name, text, strict=self._strict)
                # Must run before `dm.register` below: that call snapshots this module's text
                # for the {{ CONSTANT }}/[include] pass, so an [extern] constant has to already
                # be resolved to its final `const ...;` line by then, or the snapshot never sees it.
                process.resolve_externs(constants)
            except Exception as e:
                self._fail_module(name, e, 'processing its source')
                continue
            processors[name] = process
            dm.register(process)

        self._drop_blocked(dm, processors)

        # Resolve [uses(...)] before the {{ CONSTANT }} pass so emitted array suffixes are
        # substituted too. A same-name/different-signature conflict is caught here, while both
        # declarations are still visible.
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

        # Same-named top-level functions/consts/raw buffer-uniform blocks across a module's
        # merged include closure -- a plain GLSL redefinition, not an interface conflict --
        # also has to be caught before this text is rendered or handed to a driver. Under
        # strict=False they are warned about (once each) and left for the driver.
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

        # `dm.build()` only renders module-scope text; function bodies were already popped
        # out into `FunctionDef.line_body`/`.config` and never see that substitution, so patch
        # them here directly before any `Shader` is built.
        for name, process in list(processors.items()):
            try:
                for func in process.funcs.items:
                    for index, line in func.line_body.items():
                        line.data = dm.render(line.data, process.name, line=index)
                    func.config = [dm.render(cfg, process.name, line=func.line_start) for cfg in func.config]
            except Exception as e:
                self._fail_module(name, e, 'substituting constants')

        # `commons` is rendered GLSL text; each `Shader` runs its own DCE-then-allocate binding
        # pass per artifact. `usage`/`pref_rank` stay global: a project-wide popularity ranking
        # of block names, used by every Shader as a tie-break so a shared block (e.g. `Globals`)
        # gets the same binding across every kernel/program that uses it.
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
        usage = BindingRegistry.compute_usage(commons)
        pref_rank = BindingRegistry.preference_rank(usage)

        # Each module is built in isolation: one module's failure (a broken kernel, a bad link)
        # must never prevent the rest of the tree from building, and must never be reported only
        # as "the first thing that went wrong" -- under strict=True every module is still
        # attempted, and every failure collected, before a single error is raised at the end.
        for name, common in commons.items():
            process = processors[name]

            # Consolidate extensions from transitive dependencies too, not just direct
            # [include(...)] targets. Also collect every module-scope function name declared
            # anywhere in the dependency closure (module it's defined in, first one wins on a
            # name clash) -- `Shader` uses this only to name the module in its T15 diagnostic
            # when a call resolves to a real function that was simply never exported.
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
                self._failures[name] = [e]  # `Shader` logged it where it happened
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
        """Link a cached tree. True on success; False leaves partial state for the caller to
        discard. The front end's warnings are replayed only once every artifact has linked."""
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
        """Builds one additional, fully independent `Shader` for module `name` per COMBINATION
        of every declared `[extern(precompile=[...])]` axis in it -- the full cross product,
        not one axis at a time. This is required, not just simpler: a precompile-axis extern
        has no default artifact at all (see `resolve_externs`), so a module with two axes has
        no text where only one of them is resolved -- every axis needs a concrete value for
        the module to compile at all. A module with exactly one axis (the common case) still
        gets exactly `len(that axis's precompile)` variants, one combination each.

        Each variant is keyed the same way `Shader.get_kernel`'s `**variant` kwargs are:
        `tuple(sorted({name: value, ...}.items()))`, spanning every axis in the module. Returns
        `{}` for a module with no precompile axis at all -- the caller then builds that module's
        ordinary default `Shader` instead (see `Shader.__init__`: a non-empty `variants` mapping
        means there IS no default artifact to build).

        This is the entire mechanism: every value is compiled right here, at ordinary
        `ShaderManager` build time, so nothing needs to be retained afterward for a later
        on-demand compile -- there isn't one. `process`/`dm` are mutated to render each
        combination's text and reset back to the (blank) unresolved placeholder before
        returning, so nothing downstream ever sees a half-resolved module.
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
            variant_common = dm._build(name)
            key = tuple(sorted((decl.name, value) for decl, value in zip(axis_decls, combo)))
            variants[key] = Shader(
                ctx, name, version, variant_common, process, pref_rank, strict=strict,
                dep_plain_funcs=dep_plain_funcs, keep_sources=keep_sources,
                debug=debug, printf_table=printf_table, printf_log=printf_log,
            )

        # Reset every axis back to its unresolved (blank) placeholder -- this module has no
        # default build that would otherwise see a stale const from the last combination above.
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
        """The modules under `name` as a `ShaderGroup`: `shaders.optics.probe_find`. The manager's own
        attributes come first."""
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
        """Module name -> the errors it hit while building (only failed modules are keys)."""
        return self._failures

    @property
    def name_conflicts(self) -> dict[str, dict[str, str]]:
        """Resource names that artifacts of this tree use with different meanings: name ->
        {'module:entry': 'uniform (vec2)', ...}. One `bind(**resources)` dict cannot serve
        artifacts that disagree on a name. Empty when every shared name means the same thing."""
        return self._name_conflicts

    def _find_name_conflicts(self) -> dict[str, dict[str, str]]:
        """Collect, and warn once per name about, every resource name whose kind or GLSL type
        differs between built artifacts (`resource_declarations`, so only what each linked
        artifact keeps)."""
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
        """Every SSBO block name declared anywhere in the whole shader tree -- the union of
        every built `Shader.declared_blocks`. Lets a caller validate a `BufferPool` tag (or any
        other buffer name) against reality before it becomes an orphan nothing ever binds."""
        names: set[str] = set()
        for shader in self._shaders.values(): names.update(shader.declared_blocks)
        return frozenset(names)

    @property
    def buffer_source(self) -> Mapping[str, Buffer] | None:
        """The buffer source shared by every `Shader` in the tree. Setting it here is the one
        call that reaches every kernel and pipeline this manager built -- equivalent to setting
        `.buffer_source` on each `Shader` individually."""
        return self._buffer_source

    @buffer_source.setter
    def buffer_source(self, value: Mapping[str, Buffer] | None) -> None:
        self._buffer_source = value
        for shader in self._shaders.values(): shader.buffer_source = value

    @property
    def stdout(self) -> PrintfStream | None:
        """The shader's stdout -- every `printf(...)` call from every kernel/pipeline this
        manager built streams (or drains) through this ONE object, or `None` when this
        manager was built with `debug=False` (the default):

            sm.stdout.stream(sink=print)   # background thread -> sink(line) per record
            sm.stdout.stop()
            sm.stdout.drain()              # -> formatted lines available right now

        See `references/runtime.md` for the full contract (dedup, rate limiting, the ring
        buffer's ACK'd flow control)."""
        return self._stdout

    def get_shader(self, name: str, *, allow_failed: bool = False) -> Shader | None:
        """Look up a built shader by name, returning `None` if it wasn't built (unlike
        `Shader.get_kernel`/`get_program`, which raise `KeyError`) OR if it built but didn't
        fully compile (`strict=False`) -- `shader.ok` is False. Pass `allow_failed=True` to get
        the `Shader` back anyway, e.g. to inspect `.failures` for diagnosis."""
        shader = self._shaders.get(name)
        if shader is None: return None
        if not allow_failed and not shader.ok: return None
        return shader

