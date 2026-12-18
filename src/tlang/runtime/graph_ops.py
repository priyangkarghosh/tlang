# -------------------------------------------------------------
# @file          graph_ops.py
# @description   The GL calls that a graph replays.
# @license       MIT
# -------------------------------------------------------------

import ctypes
from collections.abc import Callable, Iterable, Mapping
from functools import cache
from typing import Any

from OpenGL import GL, platform

from tlang.runtime.graph_passes import Dispatch

_U, _I, _P, _V = ctypes.c_uint, ctypes.c_int, ctypes.c_ssize_t, ctypes.c_void_p
_SIGNATURES = {
    'glUseProgram': (_U,), 'glDispatchCompute': (_U, _U, _U), 'glDispatchComputeIndirect': (_P,),
    'glMemoryBarrier': (_U,), 'glBindBuffer': (_U, _U), 'glBindBufferRange': (_U, _U, _U, _P, _P),
    'glBindTextureUnit': (_U, _U), 'glBindTextures': (_U, _I, _V),
    'glBindImageTexture': (_U, _U, _I, ctypes.c_ubyte, _I, _U, _U),
    'glCopyNamedBufferSubData': (_U, _U, _P, _P, _P),
    'glFenceSync': (_U, _U), 'glClientWaitSync': (_V, _U, ctypes.c_uint64), 'glDeleteSync': (_V,),
}
_RESULTS = {'glFenceSync': _V, 'glClientWaitSync': _U}  # the rest return nothing

Op = tuple[Callable[..., Any], tuple[Any, ...]]


@cache
def gl_function(name: str) -> Callable[..., None]:
    """A GL function by name."""
    # PyOpenGL's wrapper costs more than most of these calls
    address = platform.PLATFORM.getExtensionProcedure(name.encode())
    return ctypes.CFUNCTYPE(_RESULTS.get(name), *_SIGNATURES[name])(address)


def texture_runs(units: Mapping[int, int | None], stale: Iterable[int]) -> list[dict[int, int]]:
    """The `stale` units in runs to bind at once.

    A run may take in other units, but not ones whose texture isn't known.
    """
    runs: list[dict[int, int]] = []
    for u in sorted(stale):
        since = max(runs[-1]) + 1 if runs else 0
        between = {v: units[v] for v in range(since, u + 1)}
        if runs and None not in between.values(): runs[-1] |= between
        else: runs.append({u: units[u]})
    return runs


class _Packed:
    """Captures the bytes that setting a moderngl `Uniform` sends."""

    def __init__(self, uniform: Any) -> None:
        self.__dict__.update(uniform.__dict__)
        self.data = b''

    def write(self, data: bytes) -> None:
        self.data = data


class SharedOps:
    """What both plans of a graph use, worked out once."""

    def __init__(self) -> None:
        self._formats: dict[tuple[int, int], int] = {}
        self._uniforms: dict[tuple[int, str], Op] = {}

    def image_format(self, tex: Any, level: int) -> int:
        key = tex.glo, level
        if key not in self._formats:
            value = _I()
            GL.glGetTextureLevelParameteriv(*key, GL.GL_TEXTURE_INTERNAL_FORMAT, value)
            self._formats[key] = value.value
        return self._formats[key]

    def uniform_op(self, p: Dispatch, name: str, value: Any) -> Op:
        key = id(p), name
        if key not in self._uniforms:
            uniform = p.kernel._plan[name][1]
            packed = _Packed(uniform)
            p.kernel._send(name, packed, value)
            self._uniforms[key] = uniform.ctx._write_uniform, (
                uniform.program_obj, uniform.location, uniform.gl_type, uniform.array_length,
                uniform.element_size, packed.data)
        return self._uniforms[key]
