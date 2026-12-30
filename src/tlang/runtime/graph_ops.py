# -------------------------------------------------------------
# @file          graph_ops.py
# @description   The GL calls that a graph replays.
# @license       MIT
# -------------------------------------------------------------

import ctypes
from collections.abc import Callable, Iterable, Mapping
from functools import cache
from typing import TYPE_CHECKING, Any

from OpenGL import GL, platform

if TYPE_CHECKING:
    from tlang.runtime.graph_passes import Shaded

_U, _I, _F, _P, _V = ctypes.c_uint, ctypes.c_int, ctypes.c_float, ctypes.c_ssize_t, ctypes.c_void_p
_SIGNATURES = {
    'glUseProgram': (_U,), 'glDispatchCompute': (_U, _U, _U), 'glDispatchComputeIndirect': (_P,),
    'glBindVertexArray': (_U,), 'glDrawArraysInstanced': (_U, _I, _I, _I),
    'glDrawArraysInstancedBaseInstance': (_U, _I, _I, _I, _U), 'glDrawArraysIndirect': (_U, _P),
    'glMemoryBarrier': (_U,), 'glBindBuffer': (_U, _U), 'glBindBufferRange': (_U, _U, _U, _P, _P),
    'glBindTextureUnit': (_U, _U), 'glBindTextures': (_U, _I, _V),
    'glBindImageTexture': (_U, _U, _I, ctypes.c_ubyte, _I, _U, _U),
    'glCopyNamedBufferSubData': (_U, _U, _P, _P, _P),
    'glClearNamedFramebufferfv': (_U, _U, _I, _V),
    'glClearNamedFramebufferiv': (_U, _U, _I, _V),
    'glClearNamedFramebufferuiv': (_U, _U, _I, _V),
    'glClearNamedBufferData': (_U, _U, _U, _U, _V),
    'glCopyImageSubData': (_U, _U, _I, _I, _I, _I, _U, _U, _I, _I, _I, _I, _I, _I, _I),
    'glQueryCounter': (_U, _U), 'glGetQueryObjectiv': (_U, _U, _V),
    'glGetQueryObjectui64v': (_U, _U, _V),
    'glTextureSubImage2D': (_U, _I, _I, _I, _I, _I, _U, _U, _V),
    'glTextureSubImage3D': (_U, _I, _I, _I, _I, _I, _I, _I, _U, _U, _V),
    'glGetTextureSubImage': (_U, _I, _I, _I, _I, _I, _I, _I, _U, _U, _I, _V),
    'glPixelStorei': (_U, _I), 'glFlush': (),
    'glFenceSync': (_U, _U), 'glClientWaitSync': (_V, _U, ctypes.c_uint64), 'glDeleteSync': (_V,),
    'glProgramUniform1f': (_U, _I, _F),
    'glProgramUniform2f': (_U, _I, _F, _F),
    'glProgramUniform3f': (_U, _I, _F, _F, _F),
    'glProgramUniform4f': (_U, _I, _F, _F, _F, _F),
    'glProgramUniform1i': (_U, _I, _I),
    'glProgramUniform2i': (_U, _I, _I, _I),
    'glProgramUniform3i': (_U, _I, _I, _I, _I),
    'glProgramUniform4i': (_U, _I, _I, _I, _I, _I),
    'glProgramUniform1ui': (_U, _I, _U),
    'glProgramUniform2ui': (_U, _I, _U, _U),
    'glProgramUniform3ui': (_U, _I, _U, _U, _U),
    'glProgramUniform4ui': (_U, _I, _U, _U, _U, _U),
}
_RESULTS = {'glFenceSync': _V, 'glClientWaitSync': _U}  # the rest return nothing

# Windows exports these from the library itself
_GL_1_1 = {'glFlush', 'glPixelStorei'}

# gl_type -> (glProgramUniform name, arity, kind: 'f'|'i'|'u')
_UNIFORM_FAST = {
    int(GL.GL_FLOAT): ('glProgramUniform1f', 1, 'f'),
    int(GL.GL_FLOAT_VEC2): ('glProgramUniform2f', 2, 'f'),
    int(GL.GL_FLOAT_VEC3): ('glProgramUniform3f', 3, 'f'),
    int(GL.GL_FLOAT_VEC4): ('glProgramUniform4f', 4, 'f'),
    int(GL.GL_INT): ('glProgramUniform1i', 1, 'i'),
    int(GL.GL_BOOL): ('glProgramUniform1i', 1, 'i'),
    int(GL.GL_INT_VEC2): ('glProgramUniform2i', 2, 'i'),
    int(GL.GL_INT_VEC3): ('glProgramUniform3i', 3, 'i'),
    int(GL.GL_INT_VEC4): ('glProgramUniform4i', 4, 'i'),
    int(GL.GL_BOOL_VEC2): ('glProgramUniform2i', 2, 'i'),
    int(GL.GL_BOOL_VEC3): ('glProgramUniform3i', 3, 'i'),
    int(GL.GL_BOOL_VEC4): ('glProgramUniform4i', 4, 'i'),
    int(GL.GL_UNSIGNED_INT): ('glProgramUniform1ui', 1, 'u'),
    int(GL.GL_UNSIGNED_INT_VEC2): ('glProgramUniform2ui', 2, 'u'),
    int(GL.GL_UNSIGNED_INT_VEC3): ('glProgramUniform3ui', 3, 'u'),
    int(GL.GL_UNSIGNED_INT_VEC4): ('glProgramUniform4ui', 4, 'u'),
}
# how an image is bound, by whether the shader reads and writes it
IMAGE_ACCESS = {
    (True, True): GL.GL_READ_WRITE, (True, False): GL.GL_READ_ONLY, (False, True): GL.GL_WRITE_ONLY,
}
_LIMITS = {'i': (-0x80000000, 0x7FFFFFFF), 'u': (0, 0xFFFFFFFF)}
_INT_TYPES = (int, bool)
_FLOAT_TYPES = (int, float, bool)

Op = tuple[Callable[..., Any], tuple[Any, ...]]
UniformWriter = Callable[[Any], bool]


def uniform_writer(program_glo: int, uniform: Any) -> UniformWriter | None:
    """Fast `glProgramUniform*` writer for a non-array scalar/vector uniform, or None."""
    if uniform.array_length != 1: return None
    spec = _UNIFORM_FAST.get(uniform.gl_type)
    if spec is None: return None
    fn_name, arity, kind = spec
    limits = _LIMITS.get(kind)  # ctypes would wrap an int past them
    fn, loc = gl_function(fn_name), uniform.location

    if arity > 1:
        def write_several(v: Any) -> bool:
            if type(v) is not tuple or len(v) != arity: return False
            try:
                if limits and not (limits[0] <= min(v) and max(v) <= limits[1]): return False
                fn(program_glo, loc, *v)
            except (TypeError, ValueError, ctypes.ArgumentError): return False
            return True
        return write_several

    if limits is None:
        def write_float(v: Any) -> bool:
            if type(v) not in _FLOAT_TYPES: return False
            fn(program_glo, loc, v)
            return True
        return write_float

    least, most = limits
    def write_int(v: Any) -> bool:
        if type(v) not in _INT_TYPES or not least <= v <= most: return False
        fn(program_glo, loc, v)
        return True
    return write_int


@cache
def gl_function(name: str) -> Callable[..., Any]:
    """A GL function by name."""
    # PyOpenGL's wrapper costs more than most of these calls
    fn = _load(name, *_SIGNATURES[name])
    _names[id(fn)] = name
    return fn


def _load(name: str, *takes: Any) -> Callable[..., Any]:
    signature = ctypes.CFUNCTYPE(_RESULTS.get(name), *takes)
    if name in _GL_1_1: return signature((name, platform.PLATFORM.GL))
    return signature(platform.PLATFORM.getExtensionProcedure(name.encode()))


# by the id of what `gl_function` gave, which it keeps. ctypes' functions have no hash
_names: dict[int, str] = {}
_load_untyped = cache(_load)


def replayed(op: Op) -> Op:
    """The same call with its arguments converted once, for one that is made again and again."""
    # ctypes takes longer to convert arguments than most of these calls take
    fn, args = op
    name = _names.get(id(fn))
    if name is None: return op
    kinds = _SIGNATURES[name]
    if len(args) != len(kinds): return op
    try: return _load_untyped(name), tuple(map(_converted, kinds, args))
    except TypeError: return op  # the call itself says what is wrong


def _converted(kind: Any, value: Any) -> Any:
    # without a signature an int goes as a C int, which is as good as any type no wider
    fits = kind is not _F and ctypes.sizeof(kind) <= ctypes.sizeof(ctypes.c_int)
    if fits and isinstance(value, int): return int(value)
    return value if isinstance(value, ctypes.Array) or value is None else kind(value)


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

    def uniform_op(self, p: 'Shaded', name: str, value: Any) -> Op:
        key = id(p), name
        if key not in self._uniforms:
            uniform = p.artifact._plan[name][1]
            packed = _Packed(uniform)
            p.artifact._send(name, packed, value)
            self._uniforms[key] = uniform.ctx._write_uniform, (
                uniform.program_obj, uniform.location, uniform.gl_type, uniform.array_length,
                uniform.element_size, packed.data)
        return self._uniforms[key]
