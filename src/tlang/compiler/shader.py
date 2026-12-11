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
from tlang.shader_utils import GLSL_FUNCTIONS
from tlang.shader_source_line import ShaderSourceLine
from tlang.shader_stages import ShaderStage

# where an error is, as NVIDIA writes it, `module(line)`, or as others do, `"module":line`
DRIVER_LOCATION_PATTERN = re.compile(
    r'"?FUNC_CONFIG\((?P<config>\w+)\)'
    r'|"?(?P<paren_module>(?<=")[^"]+(?=")|[\w./-]+)"?\(\s*(?P<paren_line>\d+)\s*\)'
    r'|"(?P<colon_module>[^"]+)"\s*:\s*(?P<colon_line>\d+)'
)

# how moderngl names the stage of a program that failed to compile
_FAILED_STAGE = re.compile(r'GLSL Compiler failed\s+(\w+)_shader\b')
_MODERNGL_STAGE = {
    'vertex': ShaderStage.VERT, 'fragment': ShaderStage.FRAG, 'geometry': ShaderStage.GEOM,
    'tess_control': ShaderStage.TESC, 'tess_evaluation': ShaderStage.TESE,
}


@dataclass(frozen=True)
class KernelPlan:
    """A kernel to link: its GLSL, and the bindings in it by the names of their blocks."""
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
    """A built `Shader` but for its GL objects, which `Shader.from_record` links."""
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
        self._ctx = ctx
        self._name = name
        self._version = version
        self._strict = strict
        self._debug = debug
        self._printf_table = printf_table if printf_table is not None else PrintfTable()
        self._printf_log = printf_log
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
        self._buffer_source: Mapping[str, Buffer] | None = None

        # one per combination of `[extern(precompile=[...])]` values
        self._variants: dict[tuple[tuple[str, Any], ...], 'Shader'] = dict(variants) if variants else {}

        if self._variants:
            # only its variants can be built, as their constants have no value here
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
        # copied, as the manager gives the originals the next variant's value
        self._externs: dict[str, ExternConst] = {n: replace(e) for n, e in processor.externs.items()}
        # a `[buffer] vec2 name[];` has another name in the GLSL
        self._handle_of: dict[str, str] = {
            d.emitted_name: d.name for d in processor.resolved_interfaces if d.kind is InterfaceKind.BUFFER
        }

    def record(self) -> ShaderRecord | None:
        """What the cache keeps of it, or None if something failed."""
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
        """Whether every kernel and program was built."""
        return self._ok

    @property
    def failures(self) -> list[Exception]:
        """The errors of its kernels and programs."""
        return self._failures

    @property
    def kernels(self) -> dict[str, Kernel]:
        return self._kernels

    @property
    def programs(self) -> dict[str, Program]:
        return self._programs

    @property
    def pipelines(self) -> dict[str, Pipeline]:
        """The programs that are linked, by name."""
        return self._pipelines

    @property
    def interfaces(self) -> Mapping[str, InterfaceDecl]:
        """The interfaces it declares or includes, by name."""
        return self._interfaces

    @property
    def variants(self) -> Mapping[tuple[tuple[str, Any], ...], 'Shader']:
        """The precompiled variants, each by its values, as `(('FLAG', True),)`."""
        return self._variants

    @property
    def externs(self) -> Mapping[str, ExternConst]:
        """The `[extern]` constants it declares, and their values."""
        return self._externs

    @property
    def declared_blocks(self) -> frozenset[str]:
        """The name of every buffer that some kernel or pipeline of it has."""
        names: set[str] = set()
        for kernel in self._kernels.values(): names.update(kernel.bindings)
        for pipeline in self._pipelines.values(): names.update(pipeline.bindings)
        return frozenset(names)

    def _to_handles(self, canon: Mapping[str, int]) -> dict[str, int]:
        """`canon` by the names Python binds by."""
        return {self._handle_of.get(emitted, emitted): binding for emitted, binding in canon.items()}

    def _attach_printf_log(self, artifact: Kernel | Pipeline) -> None:
        """Binds the log of `printf` to an artifact that prints."""
        if self._printf_log is None or PRINTF_BUFFER_HANDLE not in artifact.bindings: return
        artifact.bind_ssbo(PRINTF_BUFFER_HANDLE, self._printf_log.buffer)

    @property
    def buffer_source(self) -> Mapping[str, Buffer] | None:
        """Where its kernels and pipelines find the buffers they aren't given."""
        return self._buffer_source

    @buffer_source.setter
    def buffer_source(self, value: Mapping[str, Buffer] | None) -> None:
        self._buffer_source = value
        for kernel in self._kernels.values(): kernel.buffer_source = value
        for pipeline in self._pipelines.values(): pipeline.buffer_source = value

    @property
    def sources(self) -> dict[str, str]:
        """The GLSL of each stage that failed, or with `keep_sources` of each one."""
        return self._sources

    def get_kernel(self, name: str, **variant: Any) -> Kernel:
        """The kernel `name`. `variant` is a value for each `[extern(precompile=[...])]`."""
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
            # every combination is built, so this shouldn't happen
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
        """The GLSL of a stage that failed, or with `keep_sources` of any."""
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
        """Whether the module's text has it already, so that it isn't linked as well."""
        return f.stage is None and f.exported

    @staticmethod
    def _dependency_order(links: list[FunctionDef]) -> list[FunctionDef]:
        """`links` with each function after those it calls, which GLSL needs."""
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
        """Raises if a name in `missing` is a function that was never exported or linked."""
        same_file = {f.name: f for f in process.funcs.items if f.stage is None}

        def linked_caller(name: str) -> FunctionDef | None:
            # the linked function that calls `name`, if the entry point doesn't
            pattern = re.compile(rf'\b{re.escape(name)}\s*\(')
            if pattern.search(mask(Shader.build_map(func.line_body))): return None
            return next((f for f in links if pattern.search(mask(Shader.build_map(f.line_body)))), None)

        for name in sorted(missing):
            if (helper := same_file.get(name)) is not None and (via := linked_caller(name)) is not None:
                # [link] doesn't link what the function calls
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
                    # the [link] may be on the wrong function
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

            # GLSL's own, as the include's isn't visible here
            if name in GLSL_FUNCTIONS: continue
            if (owner := dep_plain_funcs.get(name)) is not None:
                raise TlangAttributeError(
                    f"'{func.name}' calls '{name}', a module-scope function defined in included "
                    f"module '{owner}' but never exported, so it was never emitted into this "
                    f"translation unit. [link(...)] can't reach across modules -- fix: add "
                    f"[export()] to '{name}' in '{owner}'.",
                    SourceLocation(self._name, func.line_start),
                )

        # any other name is a typo or one of GLSL's, which the driver knows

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
        if module_prints: module = printf_module() + module  # stripped where nothing calls it
        base = '\n'.join(['#line 1 "VCTX_EXTENSION_LIST"', *ext_lines, module]) + '\n'

        def stage_source(func: FunctionDef) -> str:
            pattern = Shader._func_header_regex(func.return_type, func.name)

            src = f'#version {self._version}\n' + base
            src += f'#line 1 "FUNC_CONFIG({func.name})"\n' + '\n'.join(func.config) + '\n'

            # `line_body`, as `body` still has its attributes
            links = Shader._dependency_order([f for f in func.links if not Shader._in_shared_module(f)])
            body_text = ''.join(Shader.build_map(f.line_body) for f in links)
            body_text += pattern.sub('void main(', Shader.build_map(func.line_body), count=1)

            # above the body, as GLSL wants a function before its calls
            body_text, used = rewrite_printf_calls(body_text, self._name, self._printf_table)
            if used and not module_prints: src += printf_module()
            src += body_text
            if func.stage == ShaderStage.COMP and 'local_size' not in src:
                raise TlangAttributeError(f"compute shader '{func.name}' has no [numthreads(...)]",
                                          SourceLocation(self._name, func.line_start))

            # before anything looks for blocks
            src = normalize_declarations(resolve_bindings(src, self._name))
            src = expand_struct_buffers(src)
            src = inline_extern_structs(src)

            # before the calls are removed with the functions that make them
            if (missing := find_missing_export_calls(src)):
                self._raise_missing_export(func, missing, process, dep_plain_funcs, links)

            # before the blocks, as functions that go may use some
            src = remove_dead_functions(src)
            src = remove_dead_blocks(src)
            return remove_dead_opaque(src)

        # first every stage's source, without what it doesn't use
        stage_of: dict[str, ShaderStage] = {}
        dced: dict[str, str] = {}
        for func in process.funcs.items:
            if func.stage is None: continue

            stage_of[func.name] = func.stage
            self._declared_entries.add(func.name)
            self._entry_lines[func.name] = func.line_start
            try:
                # replaced by one with bindings
                dced[func.name] = self._sources[func.name] = stage_source(func)
            except TlangError as e:
                if self._strict: raise
                logger.error("'%s' failed to build: %s", func.name, e)
                self._failures.append(e)

        # the stages whose source is kept
        failed_entries: set[str] = set()

        # then the kernels
        for name, stage in stage_of.items():
            if stage != ShaderStage.COMP or name not in dced: continue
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

        # then the programs, all stages of one at once, so that they share bindings
        for prog_name, pdef in process.programs.items():
            if broken := [fn.name for fn in pdef.stages.values() if fn.name not in dced]:
                logger.error("Program '%s' can't be linked without '%s'", prog_name, broken[0])
                continue
            logger.info("-> Linking program: %s", prog_name)

            def plan_program(prog_name: str = prog_name, pdef=pdef) -> ProgramPlan:
                stage_srcs: dict[ShaderStage, str] = {stage: dced[fn.name] for stage, fn in pdef.stages.items()}
                entries: dict[ShaderStage, str] = {stage: fn.name for stage, fn in pdef.stages.items()}

                patched, canon, uniform_canon = BindingRegistry.allocate_artifact(self._ctx, prog_name, stage_srcs, pref_rank)
                texture_canon, image_canon = BindingRegistry.allocate_opaque_units(self._ctx, prog_name, patched)
                patched, counter_canon = BindingRegistry.allocate_atomic_counters(self._ctx, prog_name, patched)
                # a stage may be in several programs, and one that failed is the one to read
                for stage, entry in entries.items():
                    if entry not in failed_entries: self._sources[entry] = patched[stage]
                return ProgramPlan(
                    prog_name, dict(patched), entries, canon, uniform_canon, texture_canon, image_canon, counter_canon,
                )

            self._program_artifact(prog_name, plan_program, [fn.name for fn in pdef.stages.values()], failed_entries)

        # a raster stage in no program was warned of, and isn't a failure
        entry_programs: dict[str, list[str]] = {}
        for prog_name, pdef in process.programs.items():
            for fn in pdef.stages.values():
                entry_programs.setdefault(fn.name, []).append(prog_name)

        def _entry_ok(name: str, stage: ShaderStage) -> bool:
            if stage == ShaderStage.COMP: return name in self._kernels
            progs = entry_programs.get(name)
            return progs is None or any(p in self._programs for p in progs)

        self._ok = not self._failures and all(_entry_ok(name, stage) for name, stage in stage_of.items())

        if not self._keep_sources:
            for name in list(self._sources):
                if name not in failed_entries: del self._sources[name]

        t1 = time.perf_counter()
        logger.info(
            'Shader built in %.2f seconds with %d kernels and %d programs',
            t1 - t0, len(self._kernels), len(self._programs)
        )

    def _kernel_artifact(self, name: str, make_plan, error_source: str, failed_entries: set[str]) -> None:
        stage, plan = ShaderStage.COMP, None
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
            logger.error("Failed to compile %s shader '%s': %s", stage.value, name, e)
            err = TlangCompileError(
                f"Failed to compile {stage.value} shader '{name}': {e}",
                self._parse_error_location(str(e)),
                stage=str(stage), entry_point=name, source=plan.source if plan else error_source,
            )
            self._failures.append(err)
            failed_entries.add(name)
            if self._strict: raise err from e

    def _program_artifact(self, prog_name: str, make_plan, entry_names: list[str], failed_entries: set[str]) -> None:
        plan = None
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
            location = self._parse_error_location(str(e))
            if plan and (m := _FAILED_STAGE.search(str(e))) and (stage := _MODERNGL_STAGE.get(m.group(1))):
                err = TlangCompileError(
                    f"Failed to compile {stage.value} shader '{plan.entries[stage]}' of program '{prog_name}': {e}",
                    location, stage=str(stage), entry_point=plan.entries[stage], source=plan.sources[stage],
                )
            else:
                err = TlangLinkError(f"Failed to link program '{prog_name}': {e}", location)
            logger.error(str(err))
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
        """Links the artifacts of a cached build."""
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
