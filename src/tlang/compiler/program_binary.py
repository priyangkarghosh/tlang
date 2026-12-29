# -------------------------------------------------------------
# @file          program_binary.py
# @description   Makes moderngl's programs from binaries that the driver compiled earlier, as
#                moderngl itself only compiles from source.
# @license       MIT
# -------------------------------------------------------------

import ctypes
import logging
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

import _moderngl
from moderngl import ComputeShader, Context, Program
from OpenGL import GL

from tlang.compiler.plan import ArtifactPlan
from tlang.runtime.gl_raw import clear_stale_errors, get_integer
from tlang.shader_stages import ShaderStage

logger = logging.getLogger(__name__)

# what a binary replaces, so any that link will do
_EMPTY_KERNEL = '#version 430\nlayout(local_size_x = 1) in;\nvoid main() {}\n'
_EMPTY_VERTEX = '#version 430\nvoid main() { gl_Position = vec4(0.0); }\n'
_EMPTY_FRAGMENT = '#version 430\nvoid main() {}\n'

# moderngl reads no more of a name
_NAME_BYTES = 256


class ProgramBinary(NamedTuple):
    """A linked program in the driver's own format."""

    format: int
    data: bytes


def takes_binaries() -> bool:
    return bool(get_integer('GL_NUM_PROGRAM_BINARY_FORMATS'))


def loadable(plan: ArtifactPlan) -> bool:
    """Whether `load_program` can make it. moderngl keeps more about a program with other stages."""
    stages = {ShaderStage.COMP} if plan.is_kernel else {ShaderStage.VERT, ShaderStage.FRAG}
    if plan.sources.keys() != stages: return False
    return not any('subroutine' in src for src in plan.sources.values())


def read_binary(glo: int) -> ProgramBinary | None:
    """The binary of a program, or None if it didn't link."""
    if not _get(glo, GL.GL_LINK_STATUS): return None
    if not (size := _get(glo, GL.GL_PROGRAM_BINARY_LENGTH)): return None
    data, kind = (ctypes.c_ubyte * size)(), ctypes.c_uint()
    GL.glGetProgramBinary(glo, size, None, kind, data)
    return ProgramBinary(kind.value, bytes(data))


def load_program(
    ctx: Context, binary: ProgramBinary, is_kernel: bool,
) -> Program | ComputeShader | None:
    """The program of a binary, or None if the driver doesn't take it."""
    program = ctx.compute_shader(_EMPTY_KERNEL) if is_kernel else \
        ctx.program(vertex_shader=_EMPTY_VERTEX, fragment_shader=_EMPTY_FRAGMENT)
    try:
        clear_stale_errors('program binary')
        GL.glProgramBinary(program.glo, binary.format, binary.data, len(binary.data))
        if _get(program.glo, GL.GL_LINK_STATUS):
            _describe(ctx, program)
            return program
    except Exception as e:
        logger.info("Compiling a program again, as its binary can't be used: %s", e)
    program.release()
    return None


def _describe(ctx: Context, program: Program | ComputeShader) -> None:
    # sets what moderngl reads of a program that it compiles
    glo, attributes = program.glo, {}
    for name, kind, size in _actives(glo, GL.GL_ACTIVE_ATTRIBUTES, GL.glGetActiveAttrib):
        location = GL.glGetAttribLocation(glo, name)
        name = _bare(name)
        attributes[name] = _moderngl.make_attribute(name, kind, glo, location, size)

    members: dict[str, Any] = dict(attributes)
    for name, kind, size in _actives(glo, GL.GL_ACTIVE_UNIFORMS, GL.glGetActiveUniform):
        if (location := GL.glGetUniformLocation(glo, name)) < 0: continue
        name = _bare(name)
        members[name] = _moderngl.make_uniform(name, kind, glo, location, size, ctx.mglo)

    text, size = ctypes.create_string_buffer(_NAME_BYTES), ctypes.c_int()
    for index in range(_get(glo, GL.GL_ACTIVE_UNIFORM_BLOCKS)):
        GL.glGetActiveUniformBlockName(glo, index, _NAME_BYTES, None, text)
        GL.glGetActiveUniformBlockiv(glo, index, GL.GL_UNIFORM_BLOCK_DATA_SIZE, size)
        name = _bare(text.value)
        members[name] = _moderngl.make_uniform_block(name, glo, index, size.value, ctx.mglo)

    GL.glGetProgramInterfaceiv(glo, GL.GL_SHADER_STORAGE_BLOCK, GL.GL_ACTIVE_RESOURCES, size)
    for index in range(size.value):
        GL.glGetProgramResourceName(glo, GL.GL_SHADER_STORAGE_BLOCK, index, _NAME_BYTES, None, text)
        name = _bare(text.value)
        members[name] = _moderngl.make_storage_block(name, glo, index, ctx.mglo)

    program._members = members
    if isinstance(program, Program):
        program._attribute_locations = {name: a.location for name, a in attributes.items()}
        program._attribute_types = {a.location: a for a in attributes.values()}


def _actives(glo: int, count: int, get: Callable[..., None]) -> Iterator[tuple[bytes, int, int]]:
    text, size, kind = ctypes.create_string_buffer(_NAME_BYTES), ctypes.c_int(), ctypes.c_uint()
    for index in range(_get(glo, count)):
        get(glo, index, _NAME_BYTES, None, size, kind, text)
        yield text.value, kind.value, size.value


def _bare(name: bytes) -> str:
    # as moderngl does, without the last index
    text = name.decode()
    return text[:text.rindex('[')] if text.endswith(']') else text


def _get(glo: int, what: int) -> int:
    value = ctypes.c_int()
    GL.glGetProgramiv(glo, what, value)
    return value.value
