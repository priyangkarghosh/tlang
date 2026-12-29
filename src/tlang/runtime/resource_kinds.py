# -------------------------------------------------------------
# @file          resource_kinds.py
# @description   The kinds of resource a program declares, and which values fit each.
# @license       MIT
# -------------------------------------------------------------

import ctypes
from collections.abc import Mapping
from functools import cache
from typing import Any

from moderngl import (
    Buffer, ComputeShader, Framebuffer, Program, Query, Renderbuffer, Sampler, Scope, Texture,
    Texture3D, TextureArray, TextureCube, Uniform, UniformBlock, VertexArray,
)
from OpenGL import GL
from OpenGL.GL import glGetProgramResourceIndex, glGetProgramResourceName

from tlang.errors import SourceLocation, TlangBindingError
from tlang.runtime import gl_raw
from tlang.runtime.double import Double
from tlang.runtime.texture import Texture as TlangTexture

BUFFER = 'buffer block'
SAMPLER = 'sampler'
IMAGE = 'image'
TARGET = 'texture to read and write'  # a sampler, and an image to write it by
COUNTER = 'atomic counter'
UNIFORM_BLOCK = 'uniform block'
UNIFORM = 'uniform'

Declaration = tuple[str, str]  # its kind and GLSL type, as ('uniform', 'vec2')

TEXTURE_TYPES = (Texture, Texture3D, TextureArray, TextureCube, TlangTexture)
_TEXTURE_KINDS = (SAMPLER, IMAGE, TARGET)
_GL_OBJECT_TYPES = (
    Buffer, Double, *TEXTURE_TYPES, Framebuffer, Renderbuffer, Sampler, VertexArray,
    Program, ComputeShader, Query, Scope,
)


def _gl_type_names() -> dict[int, str]:
    """The GLSL name of each GL uniform type."""
    names: dict[str, str] = {}  # GLSL name -> GL enum name
    for glsl, vec_prefix, gl in (
        ('float', '', 'FLOAT'), ('double', 'd', 'DOUBLE'), ('int', 'i', 'INT'),
        ('uint', 'u', 'UNSIGNED_INT'), ('bool', 'b', 'BOOL'),
    ):
        names[glsl] = f'GL_{gl}'
        for n in (2, 3, 4):
            names[f'{vec_prefix}vec{n}'] = f'GL_{gl}_VEC{n}'
    for prefix, gl in (('', 'FLOAT'), ('d', 'DOUBLE')):
        for c in (2, 3, 4):
            names[f'{prefix}mat{c}'] = f'GL_{gl}_MAT{c}'
            for r in (2, 3, 4):
                if r != c: names[f'{prefix}mat{c}x{r}'] = f'GL_{gl}_MAT{c}x{r}'
    dims = {
        '1D': '1D', '2D': '2D', '3D': '3D', 'Cube': 'CUBE', '1DArray': '1D_ARRAY',
        '2DArray': '2D_ARRAY', 'CubeArray': 'CUBE_MAP_ARRAY', '2DMS': '2D_MULTISAMPLE',
        '2DMSArray': '2D_MULTISAMPLE_ARRAY', 'Buffer': 'BUFFER', '2DRect': '2D_RECT',
    }
    for opaque, gl_opaque in (('sampler', 'SAMPLER'), ('image', 'IMAGE')):
        for prefix, gl_prefix in (('', ''), ('i', 'INT_'), ('u', 'UNSIGNED_INT_')):
            for dim, gl_dim in dims.items():
                names[f'{prefix}{opaque}{dim}'] = f'GL_{gl_prefix}{gl_opaque}_{gl_dim}'
    for dim in ('1D', '2D', 'Cube', '1DArray', '2DArray', 'CubeArray', '2DRect'):
        names[f'sampler{dim}Shadow'] = f'GL_SAMPLER_{dims[dim]}_SHADOW'
    enums = {glsl: getattr(GL, gl, None) for glsl, gl in names.items()}
    return {int(enum): glsl for glsl, enum in enums.items() if enum is not None}


_GLSL_TYPE = _gl_type_names()


def type_name(gl_type: int) -> str:
    """A GL type as GLSL writes it."""
    return _GLSL_TYPE.get(gl_type, f'GL type 0x{gl_type:04x}')


def is_array(uniform: Uniform) -> bool:
    """Whether the uniform is declared as an array."""
    if uniform.array_length > 1: return True
    # moderngl doesn't tell an array of one apart, but GL's name of an array ends in [0]
    program, name = uniform.program_obj, uniform.name.encode()
    index = gl_raw.call(glGetProgramResourceIndex, program, GL.GL_UNIFORM, name)
    listed = ctypes.create_string_buffer(len(name) + 4)
    gl_raw.call(glGetProgramResourceName, program, GL.GL_UNIFORM, index, len(listed), None, listed)
    return listed.value.endswith(b'[0]')


def glsl_type(uniform: Uniform) -> str:
    """The uniform's type as GLSL writes it, such as 'float[4]'."""
    name = type_name(uniform.gl_type)
    return f'{name}[{uniform.array_length}]' if is_array(uniform) else name


def declarations(
    mglo: Any, bindings: Mapping[str, Any], texture_units: Mapping[str, Any],
    image_units: Mapping[str, Any], counters: Mapping[str, Any], image_names: Mapping[str, str],
) -> dict[str, Declaration]:
    """What a linked program declares and uses, by name.

    `image_names` has the name that Python uses for an image, where the GLSL has another.
    """
    out: dict[str, Declaration] = {name: (BUFFER, 'buffer') for name in bindings}
    for name in counters: out.setdefault(name, (COUNTER, 'atomic_uint'))
    for name in mglo:
        if name in out: continue
        if name in image_names:
            in_glsl, name = name, image_names[name]
            kind = TARGET if name in texture_units else IMAGE
            out[name] = kind, glsl_type(mglo[in_glsl])
            continue
        member = mglo[name]
        if isinstance(member, UniformBlock): out[name] = UNIFORM_BLOCK, 'uniform'
        if not isinstance(member, Uniform): continue
        kind = SAMPLER if name in texture_units else IMAGE if name in image_units else UNIFORM
        out[name] = (kind, glsl_type(member))
    return out


def _is_buffer(value: Any) -> bool:
    return isinstance(value, Buffer) or hasattr(type(value), 'bind_to_storage_buffer')


def _is_gl_object(value: Any) -> bool:
    return isinstance(value, _GL_OBJECT_TYPES) or _is_buffer(value)


# for values whose fit depends on their type alone
_fit_by_type: dict[tuple[str, type], bool] = {}


def fits(kind: str, value: Any) -> bool:
    """Whether `value` can be bound to that kind of resource."""
    verdict = _fit_by_type.get((kind, type(value)))
    if verdict is not None: return verdict
    verdict = _fits(kind, value)
    if not isinstance(value, (tuple, list, Double)): _fit_by_type[kind, type(value)] = verdict
    return verdict


def only_element(value: Any) -> Any:
    """The element of a sequence of one, else the value itself."""
    try: return value[0] if len(value) == 1 else value
    except TypeError: return value


def fits_declared(decl: Declaration, value: Any) -> bool:
    """`fits()`, or for an array of samplers or images, whether `value` has one for each element.

    An array of one takes its only element without a tuple too.
    """
    kind, glsl = decl
    if kind == IMAGE and glsl.endswith(']') and not glsl.endswith('[1]'):
        return _fits_images(glsl, value)
    if kind == SAMPLER and not _compares_as(glsl, value): return False
    if not isinstance(value, (tuple, list)): glsl = glsl.removesuffix('[1]')
    if isinstance(value, TlangTexture): return kind in _TEXTURE_KINDS and _takes(kind, glsl, value)
    if kind in (IMAGE, TARGET) and value and isinstance(value, (tuple, Double)):
        parts = value if isinstance(value, Double) else value[:1]
        return all(fits_declared(decl, part) for part in parts)
    if kind != SAMPLER or not glsl.endswith(']'): return fits(kind, value)
    if not isinstance(value, (tuple, list)): return False
    length = int(glsl[glsl.index('[') + 1:-1])
    return len(value) == length and all(isinstance(v, TEXTURE_TYPES) for v in value)


def _fits_images(glsl: str, value: Any) -> bool:
    if not isinstance(value, (tuple, list)): return False
    element, length = glsl[:-1].split('[')
    return len(value) == int(length) and all(
        not isinstance(v, Double) and fits_declared((IMAGE, element), v) for v in value)


def _takes(kind: str, glsl: str, texture: TlangTexture) -> bool:
    # GL would silently read zeros of a kind that differs
    if kind != SAMPLER and texture.format in ('srgb8_alpha8', 'rgb9_e5', 'depth'): return False
    return glsl in _glsl_types(texture._glsl)


def _compares_as(glsl: str, value: Any) -> bool:
    """Whether each texture compares depths if the sampler does, as GL gives anything if not."""
    textures = value if isinstance(value, (tuple, list)) else (value,)
    if 'Shadow' in glsl: return all(map(_compares, textures))
    # moderngl's depth textures compare unless told not to, so a plain sampler takes them
    return not any(isinstance(t, TlangTexture) and t._compares for t in textures)


def _compares(texture: Any) -> bool:
    if isinstance(texture, TlangTexture): return texture._compares
    if not isinstance(texture, TEXTURE_TYPES): return False
    if texture.depth is True: return texture.compare_func != '?'  # moderngl's name for none

    # moderngl can't tell that an external texture has depths, but GL can
    mode = (ctypes.c_int * 1)()
    gl_raw.call(GL.glGetTextureParameteriv, texture.glo, GL.GL_TEXTURE_COMPARE_MODE, mode)
    return mode[0] == GL.GL_COMPARE_REF_TO_TEXTURE


@cache
def _glsl_types(texture: str) -> frozenset[str]:
    prefix, dims = (texture[0], texture[1:]) if texture[0] in 'iu' else ('', texture)
    return frozenset({f'{prefix}sampler{dims}', f'{prefix}image{dims}', f'sampler{dims}Shadow'})


def use_texture(value: Any, units: int | tuple[int, ...]) -> None:
    """Binds a sampler's texture to its unit, or a sampler array's to theirs."""
    if isinstance(units, tuple):
        for texture, unit in zip(value, units, strict=True): texture.use(unit)
    else: value.use(units)


def read_and_written(value: Any) -> tuple[Any, Any]:
    """The texture a kernel reads of one bound for both, and the image it writes."""
    if isinstance(value, Double): return value.last, value.now
    return value[0] if isinstance(value, tuple) else value, value


def _fits(kind: str, value: Any) -> bool:
    head = value[0] if isinstance(value, tuple) and value else value
    if kind in (BUFFER, COUNTER, UNIFORM_BLOCK): return _is_buffer(head)
    if kind == SAMPLER: return isinstance(value, TEXTURE_TYPES)
    if kind in (IMAGE, TARGET):
        parts = value if isinstance(value, Double) else (head,)
        return all(isinstance(part, TEXTURE_TYPES) for part in parts)
    if isinstance(value, (tuple, list)): return not any(_is_gl_object(v) for v in value)
    return not _is_gl_object(value)


def _describe(value: Any) -> str:
    if isinstance(value, TlangTexture): return f'a {value!r}'
    cls, package = type(value), type(value).__module__.split('.')[0]
    name = cls.__qualname__ if package == 'builtins' else f'{package}.{cls.__qualname__}'
    if not isinstance(value, tuple) or not value: return name
    shown = ', '.join(_describe(v) for v in value[:5])
    return f"{name} ({shown}{', ...' if len(value) > 5 else ''})"


def mismatch_error(
    owner: str, artifact: str, name: str, decl: Declaration, value: Any,
) -> TlangBindingError:
    """The error for a value that doesn't fit what `name` is declared as."""
    if isinstance(value, Double):
        return TlangBindingError(
            f"{owner} '{artifact}' doesn't both read and write '{name}': give it the Double's "
            f".now or .last", SourceLocation(module=artifact))
    if decl[0] == SAMPLER and not _compares_as(decl[1], value):
        advice = "give it a Texture(size, 'depth', compare='less_equal')" if 'Shadow' in decl[1] \
            else 'only a shadow sampler takes one made with compare='
        return TlangBindingError(
            f"{owner} '{artifact}': bind() got {_describe(value)} for '{name}', a {decl[1]}: "
            f"{advice}", SourceLocation(module=artifact))
    article = 'an' if decl[0] in (IMAGE, COUNTER) else 'a'
    return TlangBindingError(
        f"{owner} '{artifact}': bind() got {_describe(value)} for '{name}', which this "
        f"artifact declares as {article} {describe(decl)}. A bind dict shared between artifacts "
        f"needs one meaning per name -- rename one of the declarations.",
        SourceLocation(module=artifact),
    )


def describe(decl: Declaration) -> str:
    """The declaration in words, such as 'uniform (vec2)'."""
    return f'{decl[0]} ({decl[1]})'


def meaning(decl: Declaration) -> Declaration:
    """The same for declarations that one value fits."""
    kind, glsl = decl
    if kind not in (SAMPLER, IMAGE, TARGET): return decl
    return 'texture', glsl.replace('sampler', '').replace('image', '')


__all__ = [
    'BUFFER', 'SAMPLER', 'IMAGE', 'TARGET', 'COUNTER', 'UNIFORM', 'UNIFORM_BLOCK', 'Declaration',
    'TEXTURE_TYPES', 'declarations', 'describe', 'fits', 'fits_declared', 'glsl_type', 'is_array',
    'meaning', 'mismatch_error', 'only_element', 'read_and_written', 'use_texture',
]
