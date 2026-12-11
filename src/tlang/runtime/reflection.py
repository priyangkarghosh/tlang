# -------------------------------------------------------------
# @file          reflection.py
# @description   What the driver says a linked program has.
# @license       MIT
# -------------------------------------------------------------

import ctypes
from collections.abc import Iterable

from OpenGL import GL


def program_resources(
    program: int, interface: int, *props: int, indices: Iterable[int] | None = None,
) -> list[tuple]:
    """The name and `props` of each resource in a program's interface, or of those at `indices`."""
    count, length = ctypes.c_int(), ctypes.c_int()
    wanted = (ctypes.c_uint * len(props))(*props)
    GL.glGetProgramInterfaceiv(program, interface, GL.GL_ACTIVE_RESOURCES, count)
    GL.glGetProgramInterfaceiv(program, interface, GL.GL_MAX_NAME_LENGTH, length)

    out = []
    for i in range(count.value) if indices is None else indices:
        name = ctypes.create_string_buffer(length.value + 1)
        values = (ctypes.c_int * len(props))()
        GL.glGetProgramResourceName(program, interface, i, length.value + 1, None, name)
        GL.glGetProgramResourceiv(
            program, interface, i, len(props), wanted, len(props), None, values)
        out.append((name.value.decode(), *values))
    return out


def block_variables(program: int, interface: int, index: int) -> list[int]:
    """The indices of a block's variables."""
    count = ctypes.c_int()
    prop = (ctypes.c_uint * 1)(GL.GL_NUM_ACTIVE_VARIABLES)
    GL.glGetProgramResourceiv(program, interface, index, 1, prop, 1, None, count)
    prop[0], found = GL.GL_ACTIVE_VARIABLES, (ctypes.c_int * count.value)()
    GL.glGetProgramResourceiv(program, interface, index, 1, prop, count.value, None, found)
    return list(found)
