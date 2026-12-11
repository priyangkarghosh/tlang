# -------------------------------------------------------------
# @file          shader.py
# @author        Priyangkar Ghosh
# @created       2025-06-13
# @description   A module's kernels and programs, linked from its plan.
# @license       MIT
# -------------------------------------------------------------

import difflib
import logging
from dataclasses import replace
from functools import partial
from typing import Any, Mapping

import regex as re
from moderngl import Buffer, Context, Program

from tlang.compiler.access_scan import scan_writes
from tlang.compiler.binding_registry import BindingRegistry
from tlang.compiler.plan import ArtifactPlan, BuildOptions, ShaderPlan, VariantKey
from tlang.errors import SourceLocation, TlangAttributeError, TlangCompileError, TlangError, TlangLinkError
from tlang.frontend.interface_registry import ExternConst, InterfaceDecl
from tlang.runtime.kernel import Kernel
from tlang.runtime.pipeline import Pipeline
from tlang.runtime.printf_log import BUFFER_HANDLE as PRINTF_BUFFER_HANDLE
from tlang.shader_stages import ShaderStage

logger = logging.getLogger(__name__)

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


class Shader:
    def __init__(self, ctx: Context, plan: ShaderPlan, options: BuildOptions) -> None:
        self._ctx = ctx
        self._name = plan.name
        self._options = options
        self._interfaces = dict(plan.interfaces)
        # copies, as managers may share a plan
        self._externs = {name: replace(extern) for name, extern in plan.externs.items()}
        self._handles = plan.handles
        self._entry_lines = plan.entry_lines

        self._kernels: dict[str, Kernel] = {}
        self._programs: dict[str, Program] = {}
        self._pipelines: dict[str, Pipeline] = {}
        self._sources: dict[str, str] = dict(plan.sources)
        self._failures: list[Exception] = list(plan.errors)
        self._buffer_source: Mapping[str, Buffer] | None = None

        self._variants = {key: Shader(ctx, variant, options) for key, variant in plan.variants.items()}
        for variant in self._variants.values():
            self._failures += variant._failures
            self._entry_lines = self._entry_lines | variant._entry_lines
        self._link_all(plan)

    @property
    def ok(self) -> bool:
        """Whether every kernel and program was built."""
        return not self._failures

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
    def variants(self) -> Mapping[VariantKey, 'Shader']:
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

    def _attach_printf_log(self, artifact: Kernel | Pipeline) -> None:
        """Binds the log of `printf` to an artifact that prints."""
        if (log := self._options.printf_log) is None or PRINTF_BUFFER_HANDLE not in artifact.bindings: return
        artifact.bind_ssbo(PRINTF_BUFFER_HANDLE, log.buffer)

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
        why = 'it failed to build' if self._failures and name in self._entry_lines else \
              f"it has {', '.join(items) or 'none'}"
        raise KeyError(f"module '{self._name}' has no {kind} '{name}': {why}")

    def get_source(self, name: str) -> str:
        """The GLSL of a stage that failed, or with `keep_sources` of any."""
        if name not in self._sources:
            if name in self._entry_lines:
                raise TlangError(
                    f"'{name}': source was not retained (built with keep_sources=False) -- "
                    f"rebuild the ShaderManager/Shader with keep_sources=True to inspect it.",
                    SourceLocation(module=self._name),
                )
            raise TlangError(f"'{name}' is not a declared entry point of '{self._name}'", SourceLocation(module=self._name))
        return self._sources[name]

    def _parse_error_location(self, message: str) -> SourceLocation:
        # a driver lists its warnings with its errors
        message = '\n'.join(line for line in message.splitlines() if 'error' in line.lower()) or message
        if (m := DRIVER_LOCATION_PATTERN.search(message)) is None: return SourceLocation(self._name)
        if m.group('config'): return SourceLocation(self._name, self._entry_lines.get(m.group('config')))
        module, line = m.group('paren_module') or m.group('colon_module'), m.group('paren_line') or m.group('colon_line')
        return SourceLocation(self._name if module == '0' else module, int(line))

    def _link_all(self, plan: ShaderPlan) -> None:
        failed = set(plan.sources)  # those whose source is kept whatever else links
        for artifact in plan.artifacts:
            stages = {entry: artifact.sources[stage] for stage, entry in artifact.entries.items()}
            try: self._link(artifact)
            except Exception as e:
                error = e if isinstance(e, TlangError) else self._driver_error(artifact, e)
                logger.error(str(error))
                if self._options.strict: raise error from e
                self._failures.append(error)
                self._sources.update(stages)
                failed.update(stages)
            else:
                if not self._options.keep_sources: continue
                # a stage may be in several programs, and one that failed is the one to read
                self._sources.update({entry: src for entry, src in stages.items() if entry not in failed})

    def _link(self, plan: ArtifactPlan) -> None:
        logger.info("-> Linking %s '%s'", 'kernel' if plan.is_kernel else 'program', plan.name)
        sources = plan.sources
        linked = self._ctx.compute_shader(sources[ShaderStage.COMP]) if plan.is_kernel else self._ctx.program(
            vertex_shader=sources.get(ShaderStage.VERT),
            fragment_shader=sources.get(ShaderStage.FRAG),
            geometry_shader=sources.get(ShaderStage.GEOM),
            tess_control_shader=sources.get(ShaderStage.TESC),
            tess_evaluation_shader=sources.get(ShaderStage.TESE),
        )
        BindingRegistry.verify_link(linked, plan.buffers, plan.name, plan.uniform_blocks)
        texture_units, image_units = dict(plan.texture_units), dict(plan.image_units)
        BindingRegistry.assign_opaque_units(linked, texture_units, image_units)
        active = BindingRegistry.active_atomic_counter_bindings(linked)

        artifact = (Kernel if plan.is_kernel else Pipeline)(
            self._ctx, plan.name, linked, texture_units=texture_units, image_units=image_units,
            bindings={self._handles.get(name, name): binding for name, binding in plan.buffers.items()},
            atomic_counters={name: at for name, at in plan.counters.items() if at[0] in active},
        )
        if plan.is_kernel:
            artifact._scan_writes = partial(scan_writes, sources[ShaderStage.COMP])
            self._kernels[plan.name] = artifact
        else:
            self._programs[plan.name] = linked
            self._pipelines[plan.name] = artifact
        self._attach_printf_log(artifact)

    def _driver_error(self, plan: ArtifactPlan, error: Exception) -> TlangError:
        """What `error` is, with the line of the .tlang file that it's at."""
        location = self._parse_error_location(str(error))
        failed = ShaderStage.COMP if plan.is_kernel else \
            (m := _FAILED_STAGE.search(str(error))) and _MODERNGL_STAGE.get(m.group(1))
        if not failed: return TlangLinkError(f"Failed to link program '{plan.name}': {error}", location)

        entry = plan.entries[failed]
        of = '' if plan.is_kernel else f" of program '{plan.name}'"
        return TlangCompileError(
            f"Failed to compile {failed.value} shader '{entry}'{of}: {error}", location,
            stage=str(failed), entry_point=entry, source=plan.sources[failed],
        )
