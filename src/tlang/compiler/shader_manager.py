# -------------------------------------------------------------
# @file          shader_manager.py
# @author        Priyangkar Ghosh
# @created       2025-06-04
# @description   ShaderManager: builds the modules of a folder and gives access to them.
# @license       MIT
# -------------------------------------------------------------

import difflib
import logging
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from moderngl import Buffer, Context, get_context
from OpenGL.raw.GL.KHR.shader_subgroup import GL_SUBGROUP_SIZE_KHR

from tlang.compiler.binding_registry import context_limits
from tlang.compiler.build_cache import BuildCache, LogCapture, TreeRecord, cache_enabled, tree_key
from tlang.compiler.compile_ahead import compiled_ahead
from tlang.compiler.entry_store import BinaryStore, StageStore
from tlang.compiler.own_names import OwnNames, clashing_arguments
from tlang.compiler.plan import NAMED_LINES, BuildOptions, ShaderPlan
from tlang.compiler.shader import Shader
from tlang.compiler.shader_group import ShaderGroup
from tlang.compiler.tree import TreePlanner
from tlang.errors import SourceLocation, TlangBuildError, TlangDependencyError, TlangError, TlangSyntaxError
from tlang.runtime import gl_raw
from tlang.runtime.arena import Arena, own
from tlang.runtime.printf_log import DEFAULT_LOG_CAPACITY, PrintfLog, PrintfStream, PrintfTable
from tlang.runtime.resource_kinds import Declaration, describe, meaning
from tlang.runtime.tree_names import TreeNames

logger = logging.getLogger(__name__)

FILE_EXT = '.tlang'

Folders = str | os.PathLike | Sequence[str | os.PathLike]


class ShaderManager(ShaderGroup):
    """Builds every shader in a folder, and has their kernels and pipelines as attributes.

    Example:
        shaders = ShaderManager('shaders', {'TILE': 16})
        shaders.fx.blur.dispatch_for(w, h, _input=texture)  # `blur`, somewhere under shaders/fx

    Several folders may be given. A relative one is relative to the file that calls this. In a dict
    each has a namespace, which its modules' names start with, or '' for none:

        shaders = ShaderManager({'engine': engine_folder, '': 'shaders'})
        shaders.engine.blur  # and [include(engine.blur)]
    """

    def __init__(
        self, dir: Folders | Mapping[str, Folders],
        constants: Mapping[str, Any] | None = None, *, ctx: Context | None = None,
        version: str | None = None, strict: bool = True, keep_sources: bool = False,
        debug: bool = False, debug_log_capacity: int = DEFAULT_LOG_CAPACITY,
        cache: bool | None = None, cache_dir: str | os.PathLike | None = None,
    ) -> None:
        """Builds them, with `constants` for their `[extern]`s and `{{ }}`s.

        A shader that fails raises once the rest are built, or if not `strict` is in `failures`.
        `version` is GLSL's, such as '460 core'. `keep_sources` keeps each stage's GLSL, for
        `shaders['fx.blur'].sources`, and `debug` has `printf` print, to `stdout`. `cache` lets a
        later run reuse this build.
        """
        if ctx is None: ctx = get_context()
        # a relative folder is relative to the file of the immediate caller
        caller = Path(sys._getframe(1).f_code.co_filename).resolve().parent
        folders = dir if isinstance(dir, Mapping) else {'': dir}

        self._made = Arena()  # which an error releases
        with self._made:
            self._build(folders, caller, constants, ctx, version, strict, keep_sources, debug,
                        debug_log_capacity, cache, cache_dir)
        own(self)

    def _build(
        self, folders: Mapping[str, Folders], caller: Path, constants: Mapping[str, Any] | None,
        ctx: Context, version: str | None, strict: bool, keep_sources: bool, debug: bool,
        debug_log_capacity: int, cache: bool | None, cache_dir: str | os.PathLike | None,
    ) -> None:
        if version is None: version = f'{ctx.version_code} core'
        self._ctx = ctx
        self._strict = strict
        # without debug too, as it checks each call's arguments
        table = PrintfTable()
        log = PrintfLog(ctx, table, debug_log_capacity) if debug else None
        self._stdout: PrintfStream | None = PrintfStream(log) if log is not None else None
        if self._stdout is not None: own(self._stdout)
        subgroup_size = gl_raw.get_integer(GL_SUBGROUP_SIZE_KHR)
        named_lines = NAMED_LINES in ctx.extensions
        self._options = BuildOptions(version, strict, keep_sources, debug, table, log, subgroup_size, named_lines,
                                     _OWN_NAMES)
        constants = dict(constants or {})

        t0 = time.perf_counter()

        sources = self._read(folders, caller)

        self._shaders: dict[str, Shader] = {}
        self._failures: dict[str, list[Exception]] = {}
        # the modules that failed only because one they include did
        self._blocked: set[str] = set()

        self.cache_status = 'off'
        store: BuildCache | None = None
        self._binaries: BinaryStore | None = None
        key = ''
        if cache_enabled(cache):
            self._binaries = BinaryStore(cache_dir)
            try:
                key = tree_key(
                    sources, constants, version,
                    {'strict': strict, 'keep_sources': keep_sources, 'debug': debug,
                     'debug_log_capacity': debug_log_capacity, 'subgroup_size': subgroup_size,
                     'named_lines': named_lines},
                    context_limits(ctx),
                )
            except Exception as e:
                logger.info("Not caching this build, as its constants can't be hashed: %s", e)
        if key:
            store = BuildCache(cache_dir)
            record, self.cache_status = store.get(key)
            if record is not None: plans = record.shaders
            if record is not None and not self._load(record):
                first = next(iter(self._failures.values()))[0]
                logger.warning("Cached shader build %s failed to link (%s); discarding it and rebuilding", key[:12], first)
                store.forget(key)
                self._shaders, self._failures = {}, {}
                table.restore([], [])
                self.cache_status = 'miss'

        if self.cache_status in ('off', 'miss'):
            capture = LogCapture()
            stages = StageStore(cache_dir, capture.lines) if store is not None else None
            planner = TreePlanner(ctx, self._options, constants, stages)
            with capture.capture() if store is not None else nullcontext():
                plans = planner.plan(sources)
            if stages is not None: stages.save()
            self._failures, self._blocked = planner.failures, planner.blocked
            self._link(plans)
            if store is not None and not self._failures:
                formats, callsites = table.snapshot()
                store.put(key, TreeRecord(plans, formats, callsites, capture.lines))

        super().__init__('', self._shaders, self._failures)
        uses = self._uses()
        self._name_conflicts = self._find_name_conflicts(uses)
        texts = [src for plan in plans.values() for a in plan.all_artifacts() for src in a.sources.values()]
        names = TreeNames(uses, [*texts, *sources.values()])
        for artifact in self._all(): artifact._names = names
        for label, artifact in self._labelled():
            for clash in clashing_arguments(label, artifact): logger.warning(clash)
        for shader in self._shaders.values(): shader._tree = self._shaders, self._failures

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

    @staticmethod
    def _read(folders: Mapping[str, Folders], caller: Path) -> dict[str, str]:
        """The text of every module, by its name."""
        roots: list[tuple[str, str | os.PathLike]] = []
        for space, given in folders.items():
            if space and not all(part.isidentifier() for part in space.split('.')):
                raise TlangDependencyError(
                    f"'{space}' can't be a namespace: it's names joined by dots, as in 'engine.fx'")
            for root in [given] if isinstance(given, (str, os.PathLike)) else given:
                roots.append((space, root))

        sources: dict[str, str] = {}
        found: dict[str, Path] = {}
        for space, root in roots:
            path = Path(root)
            if not path.is_absolute(): path = (caller / path).resolve()
            if not path.is_dir():
                raise TlangDependencyError(f"Shader directory does not exist: '{path}'", SourceLocation(module=str(root)))

            filepaths = sorted(path.rglob(f'*{FILE_EXT}'))
            if not filepaths:
                raise TlangDependencyError(f"No '{FILE_EXT}' files found under '{path}'", SourceLocation(module=str(root)))

            for fp in filepaths:
                parts = fp.relative_to(path).with_suffix('').parts
                name = '.'.join((space, *parts) if space else parts)
                if name in found:
                    raise TlangDependencyError(
                        f"Duplicate module name '{name}' (from '{found[name]}' and '{fp}')", SourceLocation(module=name)
                    )
                found[name] = fp
                try: sources[name] = fp.read_text(encoding='utf-8-sig')  # an editor may write a BOM
                except UnicodeDecodeError as e:
                    raise TlangSyntaxError(f"'{fp}' is not UTF-8: {e}", SourceLocation(module=name)) from None
        return sources

    def _link(self, plans: Mapping[str, ShaderPlan]) -> None:
        artifacts = [a for plan in plans.values() for a in plan.all_artifacts()]
        with compiled_ahead(self._ctx, artifacts, self._binaries) as compiled:
            for name, plan in plans.items():
                try: shader = Shader(self._ctx, plan, self._options, compiled)
                except Exception as e:
                    # tlang's own are logged where they happen
                    if not isinstance(e, TlangError):
                        logger.error("Shader module '%s' failed while linking: %s", name, e)
                    self._failures[name] = [e]
                    continue
                self._shaders[name] = shader
                if not shader.ok: self._failures[name] = shader.failures

    def _load(self, record: TreeRecord) -> bool:
        """Links a cached tree, and logs its warnings if all of it links. Returns whether it did.

        Each manager links its own programs, as they mustn't share uniforms.
        """
        self._options.printf_table.restore(record.printf_formats, record.printf_callsites)
        self._link(record.shaders)
        if self._failures: return False
        for line in record.log: logging.getLogger(line.logger).log(line.level, '%s', line.message)
        return True

    def release(self) -> None:
        """Frees its programs, so its kernels and pipelines can't run any more. Idempotent."""
        for artifact in self._all(): artifact._forget_program()
        self._made.release()

    @property
    def ctx(self) -> Context: return self._ctx

    @property
    def subgroup_size(self) -> int | None:
        """The card's threads per subgroup, or None if it has none. A shader's `SUBGROUP_SIZE`."""
        return self._options.subgroup_size

    def __getitem__(self, module: str) -> Shader:
        """A module, such as `shaders['fx.blur']`."""
        if module in self._shaders: return self._shaders[module]
        if module in self._failures: raise self._failures[module][0]
        near = difflib.get_close_matches(module, self._shaders, n=1)
        raise KeyError(f"no module '{module}'" + (f". Did you mean '{near[0]}'?" if near else ''))

    def __iter__(self) -> Iterator[str]: return iter(self._shaders)

    def __contains__(self, module: str) -> bool:
        return module in self._shaders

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

    def _uses(self) -> dict[str, dict[str, Declaration]]:
        """What each kernel and pipeline declares each name as."""
        uses: dict[str, dict[str, Declaration]] = {}
        for label, artifact in sorted(self._labelled(), key=lambda pair: pair[0]):
            for res, decl in artifact.resource_declarations.items():
                uses.setdefault(res, {})[label] = decl
        return uses

    @staticmethod
    def _find_name_conflicts(uses: Mapping[str, dict[str, Declaration]]) -> dict[str, dict[str, str]]:
        """Finds those names, and warns of each once."""
        conflicts: dict[str, dict[str, str]] = {}
        for res, by_artifact in sorted(uses.items()):
            if len(set(map(meaning, by_artifact.values()))) < 2: continue
            conflicts[res] = {label: describe(decl) for label, decl in by_artifact.items()}
            listing = '; '.join(f'{label} as {text}' for label, text in conflicts[res].items())
            logger.warning(
                "Resource name '%s' means different things across artifacts: %s. One "
                "bind(**resources) dict cannot serve these artifacts together -- rename one if they share one.",
                res, listing,
            )
        return conflicts

    @property
    def buffer_source(self) -> Mapping[str, Buffer] | None:
        """Where the kernels and pipelines find the buffers they aren't given."""
        return self._buffer_source

    @buffer_source.setter
    def buffer_source(self, value: Mapping[str, Buffer] | None) -> None:
        self._buffer_source = value
        for artifact in self._all(): artifact.buffer_source = value

    @property
    def stdout(self) -> PrintfStream | None:
        """What the shaders print, or None without `debug`:

            shaders.stdout.drain()  # the lines so far
            shaders.stdout.stream(print)  # as they come, from a background thread
            shaders.stdout.stop()
        """
        return self._stdout


def _public(cls: type) -> frozenset[str]:
    return frozenset(name for name in dir(cls) if not name.startswith('_'))


# `cache_status` is set on each manager
_OWN_NAMES = OwnNames(_public(ShaderManager) | {'cache_status'}, _public(ShaderGroup))
