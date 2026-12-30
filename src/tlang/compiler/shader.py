# -------------------------------------------------------------
# @file          shader.py
# @author        Priyangkar Ghosh
# @created       2025-06-13
# @description   A module's kernels and programs, linked from its plan.
# @license       MIT
# -------------------------------------------------------------

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Mapping, Sequence

import regex as re
from moderngl import ComputeShader, Context, Program

from tlang.compiler.binding_registry import finish_link
from tlang.compiler.compile_ahead import Compiled
from tlang.compiler.declarations import is_opaque
from tlang.compiler.plan import ArtifactPlan, BuildOptions, ShaderPlan, VariantKey
from tlang.errors import SourceLocation, TlangCompileError, TlangError, TlangLinkError
from tlang.frontend.interface_registry import ExternConst, InterfaceDecl, UniformDecl
from tlang.runtime.arena import own
from tlang.runtime.kernel import Kernel
from tlang.runtime.pipeline import Pipeline
from tlang.runtime.printf_log import BUFFER_HANDLE as PRINTF_BUFFER_HANDLE
from tlang.shader_stages import ShaderStage

if TYPE_CHECKING: from tlang.compiler.shader_group import ShaderGroup

logger = logging.getLogger(__name__)

# where an error is: `module(line)` as NVIDIA writes it, and `"module":line` or `0:line` as others do
DRIVER_LOCATION_PATTERN = re.compile(
    r'(?<![\w.])(?P<module>\d+):(?P<line>\d+)\b'
    r'|"?(?P<module>(?<=")[^"]+(?=")|[\w./-]+)"?\(\s*(?P<line>\d+)\s*\)'
    r'|"(?P<module>[^"]+)"\s*:\s*(?P<line>\d+)'
)
# the number of a module where one of those starts a line
_NUMBERED = re.compile(r'^(\s*(?:[A-Za-z]+:\s*)?)(\d+)(?=:\d|\(\d+\))', re.MULTILINE)

# how moderngl names the stage of a program that failed to compile
_FAILED_STAGE = re.compile(r'GLSL Compiler failed\s+(\w+)_shader\b')
_MODERNGL_STAGE = {
    'vertex': ShaderStage.VERT, 'fragment': ShaderStage.FRAG, 'geometry': ShaderStage.GEOM,
    'tess_control': ShaderStage.TESC, 'tess_evaluation': ShaderStage.TESE,
}


# the names tlang gives what it writes
_NO_FUNCTION = r'(?:unable to find [\w ]+ "|no matching function for call to `)'  # NVIDIA's, and Mesa's
_WRONG_TEXEL = re.compile(rf'''{_NO_FUNCTION}tlang_(\w+)\((.*)\)["'](?:; candidates are:)?''')
_WRONG_INDEX = re.compile(
    rf'''{_NO_FUNCTION}(?:texelFetch|imageLoad|imageStore)\((?:struct )?\w+, (?!ivec)[^"'\n]*["']''')
_OWN_NAME = re.compile(r'\btlang_(?:img|blk)')
_LIST_COUNT = re.compile(r'\btlang_count(\w+)')  # a [list]'s, written `name.count`

# not in a comment
_UNIFORM = re.compile(r'(?<!//[^\n]*)\buniform\b[^;{}]*=[^;{}]*;')


def _uniform_defaults(src: str) -> set[str]:
    """The uniforms that have a default, as `uniform float gain = 1.0;` has."""
    found: set[str] = set()
    for declaration in _UNIFORM.findall(src):
        bare = re.sub(r'\([^()]*\)', '', declaration)
        found.update(re.findall(r'(\w+)\s*(?:\[[^\]]*\]\s*)*=', bare))
    return found


def _name_modules(message: str, modules: Sequence[str]) -> str:
    """A driver's `message` with the names of the modules that it has the numbers of."""
    def name(m: re.Match) -> str:
        n = int(m[2])
        return f'{m[1]}"{modules[n - 1]}"' if 0 < n <= len(modules) else m[0]

    return _NUMBERED.sub(name, message)


class Shader:
    """A module's kernels and pipelines, and what it declares."""

    def __init__(
        self, ctx: Context, plan: ShaderPlan, options: BuildOptions, compiled: Compiled | None = None,
    ) -> None:
        self._ctx = ctx
        self._compiled = compiled
        self._name = plan.name
        self._options = options
        self._interfaces = dict(plan.interfaces)
        # copies, as managers may share a plan
        self._externs = {name: replace(extern) for name, extern in plan.externs.items()}
        self._uniforms = {name: UniformDecl(name, kind) for name, kind in plan.uniforms.items()}
        self._handles = plan.handles
        # what `ShaderGroup` reads for Python
        self._extern_enums, self._extern_structs = plan.enums, plan.structs
        self._hidden = plan.hidden
        # the modules it was built with, and the errors of those that failed
        self._group: ShaderGroup | None = None
        self._tree: tuple[Mapping[str, Shader], Mapping[str, list[Exception]]] = {self._name: self}, {}

        self._kernels: dict[str, Kernel] = {}
        self._pipelines: dict[str, Pipeline] = {}
        self._sources: dict[str, str] = dict(plan.sources)
        self._failures: list[Exception] = list(plan.errors)

        self._variants = {key: Shader(ctx, variant, options, compiled) for key, variant in plan.variants.items()}
        for variant in self._variants.values():
            self._failures += variant._failures
        self._link_all(plan)
        self._compiled = None  # its binaries aren't needed any more

    @property
    def ok(self) -> bool:
        """Whether every kernel and program was built."""
        return not self._failures

    @property
    def failures(self) -> list[Exception]:
        """The errors of its kernels and programs."""
        return self._failures

    @property
    def group(self) -> ShaderGroup:
        """The module as a `ShaderGroup`, whatever its name: `shaders['_util'].group.bind(...)`."""
        from tlang.compiler.shader_group import ShaderGroup
        if self._group is None: self._group = ShaderGroup(self._name, *self._tree)
        return self._group

    @property
    def kernels(self) -> dict[str, Kernel]:
        return self._kernels

    @property
    def pipelines(self) -> dict[str, Pipeline]:
        return self._pipelines

    @property
    def artifacts(self) -> dict[str, Kernel | Pipeline]:
        """Its kernels and pipelines."""
        return self._kernels | self._pipelines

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
    def uniforms(self) -> Mapping[str, UniformDecl]:
        """The uniforms it declares or includes outside blocks, by name, also those that nothing reads."""
        return self._uniforms

    def _read_defaults(self, linked: Program | ComputeShader) -> None:
        """Reads the defaults of the uniforms that a program has, before anything is bound to it."""
        for name, uniform in self._uniforms.items():
            if uniform.default is not None or is_opaque(uniform.type_name): continue
            member = linked.get(name, None)
            if member is not None: self._uniforms[name] = replace(uniform, default=member.value)

    def _attach_printf_log(self, artifact: Kernel | Pipeline) -> None:
        """Binds the log of `printf` to an artifact that prints."""
        if (log := self._options.printf_log) is None or PRINTF_BUFFER_HANDLE not in artifact.bindings: return
        artifact.bind(**{PRINTF_BUFFER_HANDLE: log.buffer})

    @property
    def sources(self) -> dict[str, str]:
        """The GLSL of each stage that failed, or with `keep_sources` of each one."""
        return self._sources

    def _parse_error_location(self, message: str) -> SourceLocation:
        # a driver lists its warnings with its errors
        message = '\n'.join(line for line in message.splitlines() if 'error' in line.lower()) or message
        if (m := DRIVER_LOCATION_PATTERN.search(message)) is None: return SourceLocation(self._name)
        return SourceLocation(self._name if m['module'] == '0' else m['module'], int(m['line']))

    def _link_all(self, plan: ShaderPlan) -> None:
        failed = set(plan.sources)  # those whose source is kept whatever else links
        for artifact in plan.artifacts:
            stages = {entry: artifact.sources[stage] for stage, entry in artifact.entries.items()}
            try: self._link(artifact)
            except Exception as e:
                error = e if isinstance(e, TlangError) else self._driver_error(artifact, str(e))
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
        linked = self._compiled and self._compiled.program(plan) or self._compile(plan)
        own(linked)
        self._read_defaults(linked)
        bindings = finish_link(linked, f'{self._name}.{plan.name}', plan.bindings)
        handle = lambda name: self._handles.get(name, name)
        artifact = (Kernel if plan.is_kernel else Pipeline)(
            self._ctx, plan.name, linked, texture_units=bindings.textures,
            image_units={handle(name): at for name, at in bindings.images.items()},
            bindings={handle(name): at for name, at in bindings.buffers.items()},
            atomic_counters=bindings.counters,
        )
        artifact._counter_bytes = bindings.counter_bytes
        artifact._image_names = {name: handle(name) for name in bindings.images if handle(name) != name}
        artifact._defaults = frozenset().union(*map(_uniform_defaults, sources.values()))
        artifact._written_blocks, images = plan.writes
        artifact._written_images = frozenset(map(handle, images))
        if plan.is_kernel: self._kernels[plan.name] = artifact
        else:
            artifact._stages = {stage.value: entry for stage, entry in plan.entries.items()}
            artifact._state = plan.state
            self._pipelines[plan.name] = artifact
        self._attach_printf_log(artifact)

    def _compile(self, plan: ArtifactPlan) -> Program | ComputeShader:
        sources = plan.sources
        if plan.is_kernel: return self._ctx.compute_shader(sources[ShaderStage.COMP])
        return self._ctx.program(
            vertex_shader=sources.get(ShaderStage.VERT),
            fragment_shader=sources.get(ShaderStage.FRAG),
            geometry_shader=sources.get(ShaderStage.GEOM),
            tess_control_shader=sources.get(ShaderStage.TESC),
            tess_evaluation_shader=sources.get(ShaderStage.TESE),
        )

    def _driver_error(self, plan: ArtifactPlan, message: str) -> TlangError:
        """The driver's `message`, with the line of the .tlang file that it's at."""
        message = _name_modules(message, plan.modules)
        location = self._parse_error_location(message)
        message = _LIST_COUNT.sub(r'\1.count', _OWN_NAME.sub('', message))
        message = _WRONG_TEXEL.sub(r'a texel here takes a \1, not a (\2)', message)
        message = _WRONG_INDEX.sub(r"\g<0>. A texel's index is an int, ivec2 or ivec3: 'field[ivec2(q)]'", message)
        failed = ShaderStage.COMP if plan.is_kernel else \
            (m := _FAILED_STAGE.search(message)) and _MODERNGL_STAGE.get(m.group(1))
        if not failed: return TlangLinkError(f"Failed to link program '{plan.name}': {message}", location)

        entry = plan.entries[failed]
        of = '' if plan.is_kernel else f" of program '{plan.name}'"
        return TlangCompileError(
            f"Failed to compile {failed.value} shader '{entry}'{of}: {message}", location,
            stage=failed.value, entry_point=entry, source=plan.sources[failed],
        )
