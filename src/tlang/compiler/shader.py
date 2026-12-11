# -------------------------------------------------------------
# @file          shader.py
# @author        Priyangkar Ghosh
# @created       2025-06-13
# @description   Compiles a module's stage functions into kernels and programs.
# @license       MIT
# -------------------------------------------------------------

import logging

from tlang.compiler.access_scan import scan_writes
from tlang.compiler.binding_registry import BindingRegistry
from tlang.compiler.build_cache import link_step
from tlang.compiler.declarations import normalize_declarations, resolve_bindings
from tlang.compiler.extern_structs import inline_extern_structs
from tlang.compiler.struct_blocks import expand_struct_buffers
from tlang.compiler.dead_code import CALL_SITE_PATTERN, find_missing_export_calls, remove_dead_blocks, remove_dead_functions, remove_dead_opaque
from tlang.compiler.glsl_scan import mask
from tlang.errors import SourceLocation, TlangAttributeError, TlangBindingError, TlangCompileError, TlangError, TlangLinkError
logger = logging.getLogger(__name__)

import difflib
import time
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Mapping
import regex as re
from moderngl import Buffer, Context, Program
from tlang.compiler.printf_glsl import render_printf_module, rewrite_printf_calls
from tlang.frontend.function_manager import FunctionDef
from tlang.runtime.printf_log import BUFFER_HANDLE as PRINTF_BUFFER_HANDLE, DEFAULT_LOG_CAPACITY, PrintfLog, PrintfTable
from tlang.runtime.kernel import Kernel
from tlang.runtime.pipeline import Pipeline
from tlang.frontend.interface_registry import ExternConst, InterfaceDecl, InterfaceKind
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.shader_source_line import ShaderSourceLine
from tlang.shader_stages import ShaderStage

# Best-effort match of a driver GLSL error's source location, so a compile failure can point
# back at a `#line N "module"` directive. Handles NVIDIA Cg-style `module(line)`/`0(line)` and
# glslang/ANGLE-style `"module":line`; falls back to just the module name if neither matches.
DRIVER_LOCATION_PATTERN = re.compile(
    r'"?FUNC_CONFIG\((?P<config>\w+)\)'
    r'|"?(?P<paren_module>(?<=")[^"]+(?=")|[\w./-]+)"?\(\s*(?P<paren_line>\d+)\s*\)'
    r'|"(?P<colon_module>[^"]+)"\s*:\s*(?P<colon_line>\d+)'
)


@dataclass(frozen=True)
class KernelPlan:
    """One compute artifact as the front end leaves it: the exact GLSL for the driver plus the
    canons that GLSL was patched with. Canon keys are emitted GLSL block names."""
    name: str
    source: str
    canon: dict[str, int]
    uniform_canon: dict[str, int]
    texture_units: dict[str, int]
    image_units: dict[str, int]
    counters: dict[str, tuple[int, int]]


@dataclass(frozen=True)
class ProgramPlan:
    name: str
    sources: dict[ShaderStage, str]
    entries: dict[ShaderStage, str]
    canon: dict[str, int]
    uniform_canon: dict[str, int]
    texture_units: dict[str, int]
    image_units: dict[str, int]
    counters: dict[str, tuple[int, int]]


@dataclass(frozen=True)
class ShaderRecord:
    """A successfully built `Shader` minus its GL objects; `Shader.from_record` links fresh
    GL objects from it. `plans` is in build order; `sources` is `Shader.sources` as the build
    left it."""
    name: str
    interfaces: dict[str, InterfaceDecl]
    externs: dict[str, ExternConst]
    handle_of: dict[str, str]
    declared_entries: frozenset[str]
    plans: tuple['KernelPlan | ProgramPlan', ...]
    sources: dict[str, str]
    variants: dict[tuple[tuple[str, Any], ...], 'ShaderRecord']


class Shader:
    def __init__(
        self, ctx: Context, name: str, version: str, module: str | None, processor: ShaderProcessor | None,
        pref_rank: dict[str, int] | None = None, strict: bool = True,
        dep_plain_funcs: dict[str, str] | None = None, keep_sources: bool = False,
        debug: bool = False, printf_table: PrintfTable | None = None, printf_log: PrintfLog | None = None,
        variants: Mapping[tuple[tuple[str, Any], ...], 'Shader'] | None = None,
        record: ShaderRecord | None = None,
    ) -> None:
        # record: link fresh GL objects from a cached front-end result instead of running the
        # front end; `module`/`processor` are then unused (see `from_record`).
        self._ctx = ctx
        self._name = name
        self._version = version
        self._strict = strict  # raise TlangCompileError/TlangLinkError instead of logging and continuing
        # debug: emit real printf(...) bodies (writing into printf_log's ring buffer) instead
        # of empty stubs, but only in an artifact whose own source actually calls printf --
        # see `tlang.compiler.printf_glsl.render_printf_module`. `printf_table` is the
        # shared call-site/format registry (see `tlang.runtime.printf_log.PrintfTable`),
        # always present regardless of `debug` -- the build-time specifier/argument-count
        # check it backs is not a debug-only nicety. `printf_log` is the ONE `PrintfLog`
        # (the actual GPU ring buffer) shared by every Shader/Kernel/Pipeline `ShaderManager`
        # builds; always non-None when `debug` is True (ShaderManager's job to guarantee that).
        self._debug = debug
        self._printf_table = printf_table if printf_table is not None else PrintfTable()
        self._printf_log = printf_log
        # False (default): a successfully compiled/linked entry point's generated GLSL is
        # dropped once its artifact is built and its bindings verified -- nothing downstream
        # needs the text once the driver has compiled it. A failed entry point's source is
        # always kept regardless of this flag (see `_build`), since that's exactly when
        # someone needs to read it.
        self._keep_sources = keep_sources

        self._kernels: dict[str, Kernel] = {}
        self._programs: dict[str, Program] = {}
        self._pipelines: dict[str, Pipeline] = {}
        self._sources: dict[str, str] = {}
        self._plans: list[KernelPlan | ProgramPlan] = []
        if record is not None:
            self._interfaces = dict(record.interfaces)
            self._externs = {n: replace(e) for n, e in record.externs.items()}
            self._handle_of = dict(record.handle_of)
        else:
            assert processor is not None
            self._init_from_processor(processor)
        self._failures: list[Exception] = []
        self._declared_entries: set[str] = set()
        self._entry_lines: dict[str, int] = {}
        self._ok = True
        # buffer source shared by every kernel/pipeline in this module -- see the `source`
        # property. Kept here (rather than only pushed out) so setting it after construction
        # still reaches kernels/pipelines built by `_build` below.
        self._buffer_source: Mapping[str, Buffer] | None = None

        # Every precompiled variant of this module (see `get_kernel`), already fully built by
        # `ShaderManager._build_precompiled_variants` -- one entry per combination of every
        # declared `[extern(precompile=[...])]` axis in this module, keyed
        # `tuple(sorted({name: value, ...}.items()))`. Nothing here is lazy: every variant that
        # will ever exist for this `Shader` exists by the time this constructor returns, so
        # `get_kernel` is a plain lookup, never a compile.
        self._variants: dict[tuple[tuple[str, Any], ...], 'Shader'] = dict(variants) if variants else {}

        if self._variants:
            # A module declaring a precompile axis has NO default artifact: `module` here
            # still has a blank, unresolved line for every such constant (see
            # `resolve_externs`), so compiling it directly would fail on every kernel that
            # references one (an undefined identifier) -- there is nothing to `_build` here.
            # Every kernel this module declares only exists inside `self._variants`; aggregate
            # this container's `ok`/`failures`/declared-entries from them instead so `get_kernel`,
            # `.ok`, and `.failures` all still mean the same thing they always have.
            self._ok = all(v.ok for v in self._variants.values())
            self._failures = [f for v in self._variants.values() for f in v.failures]
            self._declared_entries = set().union(*(v._declared_entries for v in self._variants.values()))
        elif record is not None:
            self._replay(record)
        else:
            assert module is not None and processor is not None
            self._build(module, processor, pref_rank or {}, dep_plain_funcs or {})

    def _init_from_processor(self, processor: ShaderProcessor) -> None:
        self._interfaces: dict[str, InterfaceDecl] = {d.name: d for d in processor.resolved_interfaces}
        # [extern] constants this module declares, resolved (see ExternConst.value/.literal)
        # by the time `processor` reached here -- ShaderManager resolves them right after
        # constructing each ShaderProcessor, before this Shader is ever built. Snapshotted
        # with `replace(e)` (a shallow copy of each small dataclass), not just re-keyed into a
        # new dict: `processor.funcs.externs`'s own `ExternConst` objects are mutated in place,
        # once per declared `[extern(precompile=[...])]` value, while `ShaderManager` builds
        # each precompiled variant of this same module (see `_build_precompiled_variants`) --
        # without this copy, this `Shader`'s `.externs` would go stale the moment the NEXT
        # variant (or the module's own default reset) overwrites the same `ExternConst` object.
        self._externs: dict[str, ExternConst] = {n: replace(e) for n, e in processor.externs.items()}
        # emitted GLSL block name -> HANDLE (InterfaceDecl.name), for every [buffer] interface.
        # Identity for a struct-form block or raw GLSL (never in this map at all, so a lookup
        # miss just falls back to the emitted name itself) -- only the [buffer] single-
        # declarator shorthand's synthesised block name differs from its handle. `BindingRegistry`
        # scans emitted GLSL, so its canon comes back keyed by emitted name; every canon handed
        # to a `Kernel`/`Pipeline` below is re-keyed through `_to_handles` before construction,
        # so `kernel.bindings`/`bind()`/`bind_ssbo`/`declared_blocks` only ever see handles.
        self._handle_of: dict[str, str] = {
            d.emitted_name: d.name for d in processor.resolved_interfaces if d.kind is InterfaceKind.BUFFER
        }

    def record(self) -> ShaderRecord | None:
        """This Shader's front-end result for the build cache, or None when anything failed
        (a failed build is never cached)."""
        if not self._ok or self._failures: return None
        variants: dict[tuple[tuple[str, Any], ...], ShaderRecord] = {}
        for key, shader in self._variants.items():
            if (rec := shader.record()) is None: return None
            variants[key] = rec
        return ShaderRecord(
            name=self._name, interfaces=dict(self._interfaces),
            externs={n: replace(e) for n, e in self._externs.items()},
            handle_of=dict(self._handle_of), declared_entries=frozenset(self._declared_entries),
            plans=tuple(self._plans), sources=dict(self._sources), variants=variants,
        )

    @property
    def ok(self) -> bool:
        """True when every declared entry point of this module produced a kernel (compute) or
        was part of a successfully linked program (vert/frag/geom/tesc/tese). False means at
        least one entry point failed -- the natural `get_shader(name) is not None` check on
        `ShaderManager` reflects this, so a module that didn't fully compile is never mistaken
        for one that did."""
        return self._ok

    @property
    def failures(self) -> list[Exception]:
        """Errors this module hit while compiling/linking (empty when `ok`). Populated even
        under `strict=False`, where the module otherwise builds silently around the gap."""
        return self._failures

    @property
    def kernels(self) -> dict[str, Kernel]:
        return self._kernels

    @property
    def programs(self) -> dict[str, Program]:
        return self._programs

    @property
    def pipelines(self) -> dict[str, Pipeline]:
        """Name-keyed `Pipeline` wrapper for every linked `[program(...)]`, the graphics-side
        counterpart of `kernels`; adds the same bind_ssbo/set_uniform ergonomics as `Kernel`."""
        return self._pipelines

    @property
    def interfaces(self) -> Mapping[str, InterfaceDecl]:
        """Every [varyings]/[uniforms]/[buffer] interface visible to this module,
        its transitive includes included. Use `member_locations` for assignments."""
        return self._interfaces

    @property
    def variants(self) -> Mapping[tuple[tuple[str, Any], ...], 'Shader']:
        """Every precompiled variant, keyed `tuple(sorted({axis: value}.items()))`. Empty without a precompile axis."""
        return self._variants

    @property
    def externs(self) -> Mapping[str, ExternConst]:
        """Every [extern] constant this module declares -- what it requires from
        `ShaderManager(constants={...})`, and what it actually resolved to."""
        return self._externs

    @property
    def declared_blocks(self) -> frozenset[str]:
        """Every SSBO block HANDLE declared anywhere in this module -- the union of every
        kernel's and pipeline's `bindings`. A tag a caller is about to hand to
        `BufferPool.alloc_temp`/`persistent_buffer` can be checked against this to catch a typo
        that would otherwise just create a buffer nothing ever binds."""
        names: set[str] = set()
        for kernel in self._kernels.values(): names.update(kernel.bindings)
        for pipeline in self._pipelines.values(): names.update(pipeline.bindings)
        return frozenset(names)

    def _to_handles(self, canon: Mapping[str, int]) -> dict[str, int]:
        """Re-key an SSBO canon from `BindingRegistry` (keyed by the emitted GLSL block name)
        onto tlang's own handles, via `self._handle_of` -- see its docstring. A `Kernel`/
        `Pipeline` must never see the emitted name for a [buffer] shorthand block, only the
        handle the author actually wrote."""
        return {self._handle_of.get(emitted, emitted): binding for emitted, binding in canon.items()}

    def _attach_printf_log(self, artifact: Kernel | Pipeline) -> None:
        """Bind the shared printf ring-buffer to `artifact`, but only when `artifact`
        actually declared the block (i.e. its own source called `printf(...)` -- see
        `render_printf_module`). Never runs at all outside a `debug=True` build. The buffer
        itself is a `PinnedBuffer` (see `pinned_buffer.py`), which duck-types
        `moderngl.Buffer` for everything `bind_ssbo` touches, so no special-casing is
        needed here. `Pipeline.bind_ssbo` binds immediately (no dispatch-time hook to defer
        to); `Kernel.bind_ssbo` records and is re-asserted on the next dispatch, same as any
        other required block."""
        if self._printf_log is None or PRINTF_BUFFER_HANDLE not in artifact.bindings: return
        artifact.bind_ssbo(PRINTF_BUFFER_HANDLE, self._printf_log.buffer)

    @property
    def buffer_source(self) -> Mapping[str, Buffer] | None:
        """The buffer source (`Kernel.buffer_source`/`Pipeline.buffer_source`) shared by every kernel and
        pipeline in this module. Setting it here reaches all of them in one call, rather than
        setting `.buffer_source` on each individually."""
        return self._buffer_source

    @buffer_source.setter
    def buffer_source(self, value: Mapping[str, Buffer] | None) -> None:
        self._buffer_source = value
        for kernel in self._kernels.values(): kernel.buffer_source = value
        for pipeline in self._pipelines.values(): pipeline.buffer_source = value

    @property
    def sources(self) -> dict[str, str]:
        """Read-only map of entry-point name -> the exact generated GLSL handed to the driver,
        for whichever entry points actually retained their source: every one of them under
        `keep_sources=True`, only the failed ones otherwise."""
        return self._sources

    def get_kernel(self, name: str, **variant: Any) -> Kernel:
        """The kernel named `name`.

        A module declaring no `[extern(precompile=[...])]` axis at all (`self._variants` is
        empty) works exactly as it always has -- `variant` is expected to be empty, and `name`
        is looked up in this `Shader`'s own compiled kernels.

        A module declaring one or more precompile axes has NO default artifact -- selecting a
        value for EVERY axis is mandatory for every kernel in it, `name` included, regardless
        of whether `name` itself references that particular constant. `variant` must supply
        exactly the axes this module declares (`tuple(sorted(variant.items()))` is the same key
        `ShaderManager._build_precompiled_variants` built), each with one of its precompiled
        values; the lookup is then a plain dict hit -- every combination that will ever exist
        was already compiled at ordinary `ShaderManager` build time, so this never compiles
        anything itself.

        Raises `TlangAttributeError` -- naming the constant(s), the module, and the permitted
        values -- if `variant` is missing a required axis, names something that isn't a
        precompile axis in this module, or gives a value outside that axis's declared list.
        """
        if not self._variants:
            if variant:
                raise TlangAttributeError(
                    self._describe_variant_miss(name, variant), SourceLocation(module=self._name),
                )
            return self._named('kernel', self._kernels, name)

        key = tuple(sorted(variant.items()))
        if (found := self._variants.get(key)) is not None:
            return found.get_kernel(name)
        raise TlangAttributeError(self._describe_variant_miss(name, variant), SourceLocation(module=self._name))

    def _describe_variant_miss(self, name: str, variant: Mapping[str, Any]) -> str:
        axis_decls = sorted((e for e in self._externs.values() if e.precompile), key=lambda e: e.name)
        axis_names = [d.name for d in axis_decls]
        problems: list[str] = []

        for key in variant:
            if key in axis_names: continue
            suggestion = ''
            if (matches := difflib.get_close_matches(key, axis_names, n=1)):
                suggestion = f" Did you mean '{matches[0]}'?"
            problems.append(
                f"'{key}' is not declared with [extern(precompile=[...])] in module "
                f"'{self._name}' (precompiled axes: {', '.join(axis_names) or '(none)'}).{suggestion}"
            )

        for decl in axis_decls:
            shown = ', '.join(repr(v) for v in decl.precompile)
            if decl.name not in variant:
                problems.append(
                    f"'{decl.name}' needs a value -- module '{self._name}' has no default "
                    f"artifact once it declares [extern(precompile=[...])]; call "
                    f"get_kernel('{name}', {decl.name}=<one of {{{shown}}}>{', ...' if len(axis_decls) > 1 else ''})"
                )
            elif variant[decl.name] not in decl.precompile:
                problems.append(
                    f"'{decl.name}={variant[decl.name]!r}' was not precompiled -- module "
                    f"'{self._name}' only precompiled {decl.name} in {{{shown}}}"
                )

        if not problems:
            # Every individual name/value pair is valid on its own, but this exact combination
            # isn't in `self._variants` -- shouldn't happen (every combination of every axis's
            # declared values is built, see `_build_precompiled_variants`), kept only as a
            # never-silent fallback rather than a confusing KeyError.
            shown = ', '.join(f'{k}={v!r}' for k, v in sorted(variant.items()))
            problems.append(f"get_kernel('{name}', {shown}): this combination was not found")

        return '\n'.join(problems)

    def get_program(self, name: str) -> Program:
        return self._named('program', self._programs, name)

    def get_pipeline(self, name: str) -> Pipeline:
        return self._named('pipeline', self._pipelines, name)

    def _named(self, kind: str, items: Mapping[str, Any], name: str) -> Any:
        if name in items: return items[name]
        why = 'it failed to build' if self._failures and name in self._declared_entries else \
              f"it has {', '.join(items) or 'none'}"
        raise KeyError(f"module '{self._name}' has no {kind} '{name}': {why}")

    def get_source(self, name: str) -> str:
        """The generated GLSL for entry point `name`. Always available for a failed entry
        point, or for any entry point when this `Shader` was built with `keep_sources=True`;
        otherwise raises `TlangError` naming `name` -- a successfully compiled entry point's
        source is dropped by default once nothing needs it anymore."""
        if name not in self._sources:
            if name in self._declared_entries:
                raise TlangError(
                    f"'{name}': source was not retained (built with keep_sources=False) -- "
                    f"rebuild the ShaderManager/Shader with keep_sources=True to inspect it.",
                    SourceLocation(module=self._name),
                )
            raise TlangError(f"'{name}' is not a declared entry point of '{self._name}'", SourceLocation(module=self._name))
        return self._sources[name]

    @staticmethod
    def _in_shared_module(f: FunctionDef) -> bool:
        """A plain (no-stage) [export]ed helper is already folded into the shared module text,
        so it must not also be re-emitted via [link] (that would redefine it in GLSL)."""
        return f.stage is None and f.exported

    @staticmethod
    def _dependency_order(links: list[FunctionDef]) -> list[FunctionDef]:
        """`links` reordered so every helper follows the linked helpers it calls (GLSL needs a
        definition before its call site). Among helpers that are ready, the earliest in the source
        file goes first, so the order is deterministic. Calls are found textually, on masked text.
        A cycle (illegal in GLSL) falls back to source order and is left for the driver to report.
        """
        if len(links) < 2: return list(links)
        by_name = {f.name: f for f in links}
        callees: dict[int, set[str]] = {}
        for f in links:
            called = {m.group(1) for m in CALL_SITE_PATTERN.finditer(mask(Shader.build_map(f.line_body)))}
            callees[id(f)] = (called & by_name.keys()) - {f.name}

        pending = sorted(links, key=lambda f: f.line_start)
        emitted: set[str] = set()
        ordered: list[FunctionDef] = []
        while pending:
            ready = next((f for f in pending if callees[id(f)] <= emitted), pending[0])
            pending.remove(ready)
            ordered.append(ready)
            emitted.add(ready.name)
        return ordered

    @staticmethod
    def _func_header_regex(ret_type: str, name: str) -> re.Pattern:
        ret = r'\s+'.join([re.escape(w) for w in ret_type.split()])
        return re.compile(rf'\b{ret}\s+{re.escape(name)}\s*\(', re.MULTILINE)

    def _raise_missing_export(
        self, func: FunctionDef, missing: set[str], process: ShaderProcessor, dep_plain_funcs: dict[str, str],
        links: list[FunctionDef] | tuple[FunctionDef, ...] = (),
    ) -> None:
        """Raises for the first `missing` name (sorted for determinism) that resolves to a
        real module-scope function -- same file or an [include]d one -- so T15's raw driver
        error ("undefined variable") gets a tlang diagnostic naming the fix instead. A name
        matching neither is a genuine unknown (builtin, typo, macro) and is left alone; the
        driver's own message will name it.
        """
        same_file = {f.name: f for f in process.funcs.items if f.stage is None}

        def linked_caller(name: str) -> FunctionDef | None:
            # The [link]ed helper whose own body makes the call, if the entry point's doesn't.
            pattern = re.compile(rf'\b{re.escape(name)}\s*\(')
            if pattern.search(mask(Shader.build_map(func.line_body))): return None
            return next((f for f in links if pattern.search(mask(Shader.build_map(f.line_body)))), None)

        for name in sorted(missing):
            if (helper := same_file.get(name)) is not None and (via := linked_caller(name)) is not None:
                # [link] is not transitive: a linked helper's callees need their own [link].
                raise TlangAttributeError(
                    f"'{via.name}' (linked into '{func.name}') calls '{name}', a module-scope function "
                    f"defined in '{self._name}' but never emitted into this translation unit. [link(...)] "
                    f"emits only the helpers it names, not the helpers they call. Fix: add "
                    f"[link('{name}')] on '{func.name}', or [export()] to '{name}'.",
                    SourceLocation(self._name, helper.line_start),
                )

            if helper is not None:
                note = ''
                if helper.links:
                    # T10: [link(...)] was attached to the helper instead of the caller, so
                    # the helper gained a link of its own instead of being pulled into `func`.
                    note = (
                        f" Note: '{name}' itself carries a [link(...)] -- if that was meant to pull "
                        f"'{name}' into '{func.name}', [link(...)] belongs on '{func.name}', not on '{name}'."
                    )
                raise TlangAttributeError(
                    f"'{func.name}' calls '{name}', a module-scope function defined in '{self._name}' "
                    f"but never emitted into this translation unit.{note} Fix: add [export()] to "
                    f"'{name}', or [link('{name}')] on '{func.name}'.",
                    SourceLocation(self._name, helper.line_start),
                )

            if (owner := dep_plain_funcs.get(name)) is not None:
                raise TlangAttributeError(
                    f"'{func.name}' calls '{name}', a module-scope function defined in included "
                    f"module '{owner}' but never exported, so it was never emitted into this "
                    f"translation unit. [link(...)] can't reach across modules -- fix: add "
                    f"[export()] to '{name}' in '{owner}'.",
                    SourceLocation(self._name, func.line_start),
                )

        # None of `missing` matched a known module-scope function -- an ordinary undefined
        # identifier (builtin typo, etc), not this diagnostic's concern.

    def _parse_error_location(self, message: str) -> SourceLocation:
        # a driver lists its warnings with its errors
        message = '\n'.join(line for line in message.splitlines() if 'error' in line.lower()) or message
        if (m := DRIVER_LOCATION_PATTERN.search(message)) is None: return SourceLocation(self._name)
        if m.group('config'): return SourceLocation(self._name, self._entry_lines.get(m.group('config')))
        module, line = m.group('paren_module') or m.group('colon_module'), m.group('paren_line') or m.group('colon_line')
        return SourceLocation(self._name if module == '0' else module, int(line))

    def _build(
        self, module: str, process: ShaderProcessor, pref_rank: dict[str, int],
        dep_plain_funcs: dict[str, str],
    ):
        t0 = time.perf_counter()
        logger.info("Starting build for %s...", self._name)

        def printf_module() -> str:
            capacity = self._printf_log.capacity if self._printf_log is not None else DEFAULT_LOG_CAPACITY
            return render_printf_module(debug=self._debug, capacity=capacity, used=True)

        module, module_prints = rewrite_printf_calls(module, self._name, self._printf_table)
        ext_lines = [f"#extension {ext}" for ext in sorted(process.ext)]
        if module_prints: module = printf_module() + module  # dead-code removal takes it out where it isn't called
        base = '\n'.join(['#line 1 "VCTX_EXTENSION_LIST"', *ext_lines, module]) + '\n'

        # Pass 1: assemble + dead-code-eliminate every stage entry point's source. Bindings are
        # assigned later, per artifact, so a binding is only ever spent on a block that survives
        # DCE into the exact text handed to the driver.
        stage_of: dict[str, ShaderStage] = {}
        dced: dict[str, str] = {}
        for func in process.funcs.items:
            if func.stage is None: continue  # plain helper, already folded into `module`/links

            pattern = Shader._func_header_regex(func.return_type, func.name)

            src = f'#version {self._version}\n' + base
            src += f'#line 1 "FUNC_CONFIG({func.name})"\n' + '\n'.join(func.config) + '\n'

            # Linked helpers are emitted from `f.line_body` (already processed: attributes
            # rewritten, constants substituted), not raw `f.body`. Skip helpers already folded
            # into the shared module so each appears exactly once.
            # Callees before callers, regardless of the order the [link(...)]s are listed in.
            links = Shader._dependency_order([f for f in func.links if not Shader._in_shared_module(f)])
            body_text = ''.join(Shader.build_map(f.line_body) for f in links)
            body_text += pattern.sub('void main(', Shader.build_map(func.line_body), count=1)

            # printf(...): the format string never reaches GLSL -- `rewrite_printf_calls`
            # replaces each call's format-string argument with a call-site id resolving
            # host-side (see `tlang.runtime.printf_log.PrintfTable`) BEFORE this text is
            # assembled any further, so every downstream pass only ever sees plain GLSL.
            #
            # GLSL, like C, has no forward declaration across a call site -- the overloads
            # (and, in debug, the ring buffer they write into) must appear in `src` BEFORE
            # `body_text`, not after, or a real call reads as an undefined identifier despite
            # `printf` being defined later in the same unit. Also must land before the
            # missing-export check below, for the same reason. `used` gates injection in BOTH
            # modes identically -- an artifact whose own source never calls printf(...) gets
            # nothing at all, release or debug (see render_printf_module's docstring: this
            # mirrors v1's `print`, where unconditionally injecting every artifact in release
            # measurably cost real driver-side parse time across a many-kernel project).
            body_text, used = rewrite_printf_calls(body_text, self._name, self._printf_table)
            if used and not module_prints: src += printf_module()
            src += body_text
            if func.stage == ShaderStage.COMP and 'local_size' not in src:
                raise TlangAttributeError(f"compute shader '{func.name}' has no [numthreads(...)]",
                                          SourceLocation(self._name, func.line_start))

            # buffers declared from a struct ending in a runtime-sized array become that
            # struct's block (the struct itself isn't GLSL); before anything scans blocks
            src = normalize_declarations(resolve_bindings(src, self._name))
            src = expand_struct_buffers(src)
            src = inline_extern_structs(src)

            # T15: before DFE removes anything, check whether reachable code calls a name
            # that exists as a module-scope function (this file, or an [include]d one) but
            # was never emitted into this unit -- an `[export()]`/`[link(...)]` omission,
            # not a real "undefined variable". Once DFE runs, an unreachable caller's call
            # sites are gone; a reachable caller's aren't, but the check is cheap enough
            # to just always run here rather than depend on that distinction.
            if (missing := find_missing_export_calls(src)):
                self._raise_missing_export(func, missing, process, dep_plain_funcs, links)

            # strip functions unreachable from `main` -- must run before the block DCE below
            # so it only sees blocks text `main` can actually reach.
            src = remove_dead_functions(src)

            # strip SSBO blocks this entry point never references
            src = remove_dead_blocks(src)
            src = remove_dead_opaque(src)

            stage_of[func.name] = func.stage
            dced[func.name] = src
            self._declared_entries.add(func.name)
            self._entry_lines[func.name] = func.line_start

            # Provisional, no bindings assigned; overwritten below once an artifact's bindings
            # are known (or retained as-is, for an entry point neither a kernel nor a program
            # ever attempts). Pruned at the end of `_build` for anything that isn't a failure,
            # unless `keep_sources` was requested.
            self._sources[func.name] = src

        # Every entry point that hit an exception below -- its source stays in `self._sources`
        # regardless of `keep_sources`, since a failure is exactly when the text is needed.
        failed_entries: set[str] = set()

        # Pass 2: compute kernels -- each is its own artifact.
        for name, stage in stage_of.items():
            if stage != ShaderStage.COMP: continue
            logger.info("-> Compiling kernel: %s", name)

            def plan_kernel(name: str = name) -> KernelPlan:
                patched, canon, uniform_canon = BindingRegistry.allocate_artifact(
                    self._ctx, name, {ShaderStage.COMP: dced[name]}, pref_rank
                )
                src = patched[ShaderStage.COMP]
                texture_canon, image_canon = BindingRegistry.allocate_opaque_units(
                    self._ctx, name, {ShaderStage.COMP: src}
                )
                counter_patched, counter_canon = BindingRegistry.allocate_atomic_counters(
                    self._ctx, name, {ShaderStage.COMP: src}
                )
                src = self._sources[name] = counter_patched[ShaderStage.COMP]
                return KernelPlan(name, src, canon, uniform_canon, texture_canon, image_canon, counter_canon)

            self._kernel_artifact(name, plan_kernel, dced[name], failed_entries)

        # Pass 3: programs -- every stage of one [program(...)] is one
        # artifact, so a block shared across e.g. vertex + fragment keeps
        # exactly one binding everywhere it's declared.
        for prog_name, pdef in process.programs.items():
            logger.info("-> Linking program: %s", prog_name)

            def plan_program(prog_name: str = prog_name, pdef=pdef) -> ProgramPlan:
                # `pdef.stages` was fully validated in ShaderProcessor, so `dced[fn.name]` is
                # guaranteed to exist here.
                stage_srcs: dict[ShaderStage, str] = {stage: dced[fn.name] for stage, fn in pdef.stages.items()}
                entries: dict[ShaderStage, str] = {stage: fn.name for stage, fn in pdef.stages.items()}

                patched, canon, uniform_canon = BindingRegistry.allocate_artifact(self._ctx, prog_name, stage_srcs, pref_rank)
                texture_canon, image_canon = BindingRegistry.allocate_opaque_units(self._ctx, prog_name, patched)
                patched, counter_canon = BindingRegistry.allocate_atomic_counters(self._ctx, prog_name, patched)
                for stage, entry in entries.items(): self._sources[entry] = patched[stage]
                return ProgramPlan(
                    prog_name, dict(patched), entries, canon, uniform_canon, texture_canon, image_canon, counter_canon,
                )

            self._program_artifact(prog_name, plan_program, [fn.name for fn in pdef.stages.values()], failed_entries)

        # A declared entry point is "ok" when it produced a kernel (compute) or belongs to a
        # program that linked (raster). A raster entry orphaned from every [program(...)] was
        # never going to produce anything either way -- `_warn_orphan_stage_functions` already
        # flags that (non-fatally) at process time, so it's excluded here rather than counted
        # as a build failure.
        entry_programs: dict[str, list[str]] = {}
        for prog_name, pdef in process.programs.items():
            for fn in pdef.stages.values():
                entry_programs.setdefault(fn.name, []).append(prog_name)

        def _entry_ok(name: str, stage: ShaderStage) -> bool:
            if stage == ShaderStage.COMP: return name in self._kernels
            progs = entry_programs.get(name)
            return progs is None or any(p in self._programs for p in progs)

        self._ok = all(_entry_ok(name, stage) for name, stage in stage_of.items())

        # Drop every entry point's source that isn't a failure -- a compiled kernel or a
        # linked program's stage no longer needs its generated GLSL text once the artifact
        # exists and its bindings are verified. `keep_sources=True` opts out entirely; a
        # failed entry point (in `failed_entries`) is never dropped either way.
        if not self._keep_sources:
            for name in list(self._sources):
                if name not in failed_entries: del self._sources[name]

        t1 = time.perf_counter()
        logger.info(
            'Shader built in %.2f seconds with %d kernels and %d programs',
            t1 - t0, len(self._kernels), len(self._programs)
        )

    def _kernel_artifact(self, name: str, make_plan, error_source: str, failed_entries: set[str]) -> None:
        stage = ShaderStage.COMP
        try:
            plan = make_plan()
            self._plans.append(plan)
            self._link_kernel(plan)

        except TlangBindingError as e:
            logger.error(str(e))
            self._failures.append(e)
            failed_entries.add(name)
            if self._strict: raise

        except Exception as e:
            logger.error("Failed to compile %s shader '%s': %s", stage, name, e)
            err = TlangCompileError(
                f"Failed to compile {stage} shader '{name}': {e}",
                self._parse_error_location(str(e)),
                stage=str(stage), entry_point=name, source=error_source,
            )
            self._failures.append(err)
            failed_entries.add(name)
            if self._strict: raise err from e

    def _program_artifact(self, prog_name: str, make_plan, entry_names: list[str], failed_entries: set[str]) -> None:
        try:
            plan = make_plan()
            self._plans.append(plan)
            self._link_program(plan)

        except (TlangLinkError, TlangBindingError) as e:
            logger.error(str(e))
            self._failures.append(e)
            failed_entries.update(entry_names)
            if self._strict: raise

        except Exception as e:
            logger.error("Failed to link program '%s': %s", prog_name, e)
            err = TlangLinkError(
                f"Failed to link program '{prog_name}': {e}",
                self._parse_error_location(str(e)),
            )
            self._failures.append(err)
            failed_entries.update(entry_names)
            if self._strict: raise err from e

    def _link_kernel(self, plan: KernelPlan) -> None:
        with link_step(): self._link_kernel_gl(plan)

    def _link_kernel_gl(self, plan: KernelPlan) -> None:
        shader = self._ctx.compute_shader(plan.source)
        BindingRegistry.verify_link(shader, plan.canon, plan.name, plan.uniform_canon)
        texture_units, image_units = dict(plan.texture_units), dict(plan.image_units)
        BindingRegistry.assign_opaque_units(shader, texture_units, image_units)
        active_bindings = BindingRegistry.active_atomic_counter_bindings(shader)
        counters = {n: pos for n, pos in plan.counters.items() if pos[0] in active_bindings}
        kernel = self._kernels[plan.name] = Kernel(
            self._ctx, plan.name, shader, bindings=self._to_handles(plan.canon),
            texture_units=texture_units, image_units=image_units,
            atomic_counters=counters,
        )
        kernel._scan_writes = partial(scan_writes, plan.source)
        self._attach_printf_log(kernel)

    def _link_program(self, plan: ProgramPlan) -> None:
        with link_step(): self._link_program_gl(plan)

    def _link_program_gl(self, plan: ProgramPlan) -> None:
        program = self._ctx.program(
            vertex_shader=plan.sources.get(ShaderStage.VERT),
            fragment_shader=plan.sources.get(ShaderStage.FRAG),
            geometry_shader=plan.sources.get(ShaderStage.GEOM),
            tess_control_shader=plan.sources.get(ShaderStage.TESC),
            tess_evaluation_shader=plan.sources.get(ShaderStage.TESE),
        )
        BindingRegistry.verify_link(program, plan.canon, plan.name, plan.uniform_canon)
        texture_units, image_units = dict(plan.texture_units), dict(plan.image_units)
        BindingRegistry.assign_opaque_units(program, texture_units, image_units)
        active_bindings = BindingRegistry.active_atomic_counter_bindings(program)
        counters = {n: pos for n, pos in plan.counters.items() if pos[0] in active_bindings}
        self._programs[plan.name] = program
        pipeline = self._pipelines[plan.name] = Pipeline(
            self._ctx, plan.name, program, bindings=self._to_handles(plan.canon),
            texture_units=texture_units, image_units=image_units,
            atomic_counters=counters,
        )
        self._attach_printf_log(pipeline)

    def _replay(self, record: ShaderRecord) -> None:
        """Link fresh GL objects for every artifact of a cached build, in build order."""
        self._declared_entries = set(record.declared_entries)
        self._sources = dict(record.sources)
        failed_entries: set[str] = set()
        for plan in record.plans:
            if isinstance(plan, KernelPlan):
                logger.info("-> Compiling kernel: %s", plan.name)
                self._kernel_artifact(plan.name, lambda plan=plan: plan, plan.source, failed_entries)
                if plan.name in failed_entries: self._sources[plan.name] = plan.source
            else:
                logger.info("-> Linking program: %s", plan.name)
                self._program_artifact(plan.name, lambda plan=plan: plan, list(plan.entries.values()), failed_entries)
                for stage, entry in plan.entries.items():
                    if entry in failed_entries: self._sources[entry] = plan.sources[stage]
        self._ok = not self._failures

    @staticmethod
    def build_map(map: dict[int, ShaderSourceLine]) -> str:
        parts = []
        prev_index, prev_vctx = 0, None
        for index, ssl in sorted(map.items()):
            span = ssl.data.count('\n') > 1
            incl = '{%' in ssl.data  # a Jinja statement may add lines
            emit = ssl.vctx != prev_vctx or (index - prev_index) != 1

            if emit or span or incl: parts.append(f'#line {index} "{ssl.vctx}"\n')
            parts.append(ssl.data)
            if span or incl: parts.append(f'#line {index + 1} "{ssl.vctx}"\n')

            prev_index, prev_vctx = index, ssl.vctx
        return "".join(parts) + '\n'
    