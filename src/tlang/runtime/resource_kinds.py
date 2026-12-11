# -------------------------------------------------------------
# @file          resource_kinds.py
# @description   The kinds of resource a program declares, and which values fit each.
# @license       MIT
# -------------------------------------------------------------

from collections.abc import Mapping
from typing import Any

from moderngl import (
    Buffer, ComputeShader, Framebuffer, Program, Query, Renderbuffer, Sampler, Scope, Texture,
    Texture3D, TextureArray, TextureCube, Uniform, UniformBlock, VertexArray,
)
from OpenGL import GL

from tlang.errors import SourceLocation, TlangBindingError
from tlang.runtime.buffer_pool import TempHandle

BUFFER = 'buffer block'
SAMPLER = 'sampler'
IMAGE = 'image'
COUNTER = 'atomic counter'
UNIFORM_BLOCK = 'uniform block'
UNIFORM = 'uniform'

Declaration = tuple[str, str]  # its kind and GLSL type, as ('uniform', 'vec2')

TEXTURE_TYPES = (Texture, Texture3D, TextureArray, TextureCube)
_GL_OBJECT_TYPES = (
    Buffer, TempHandle, *TEXTURE_TYPES, Framebuffer, Renderbuffer, Sampler, VertexArray, Program,
    ComputeShader, Query, Scope,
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


def glsl_type(uniform: Uniform) -> str:
    """The uniform's type as GLSL writes it, such as 'float[4]'."""
    name = _GLSL_TYPE.get(uniform.gl_type, f'GL type 0x{uniform.gl_type:04x}')
    return f'{name}[{uniform.array_length}]' if uniform.array_length > 1 else name


def declarations(
    mglo: Any, bindings: Mapping[str, Any], texture_units: Mapping[str, Any],
    image_units: Mapping[str, int], counters: Mapping[str, Any],
) -> dict[str, Declaration]:
    """What a linked program declares and uses, by name."""
    out: dict[str, Declaration] = {name: (BUFFER, 'buffer') for name in bindings}
    for name in counters: out.setdefault(name, (COUNTER, 'atomic_uint'))
    for name in mglo:
        if name in out: continue
        member = mglo[name]
        if isinstance(member, UniformBlock): out[name] = UNIFORM_BLOCK, 'uniform'
        if not isinstance(member, Uniform): continue
        kind = SAMPLER if name in texture_units else IMAGE if name in image_units else UNIFORM
        out[name] = (kind, glsl_type(member))
    return out


def _is_buffer(value: Any) -> bool:
    return isinstance(value, (Buffer, TempHandle)) or hasattr(type(value), 'bind_to_storage_buffer')


def _is_gl_object(value: Any) -> bool:
    return isinstance(value, _GL_OBJECT_TYPES) or _is_buffer(value)


# for values whose fit depends on their type alone
_fit_by_type: dict[tuple[str, type], bool] = {}


def fits(kind: str, value: Any) -> bool:
    """Whether `value` can be bound to that kind of resource."""
    verdict = _fit_by_type.get((kind, type(value)))
    if verdict is not None: return verdict
    verdict = _fits(kind, value)
    if not isinstance(value, (tuple, list)): _fit_by_type[kind, type(value)] = verdict
    return verdict


def fits_declared(decl: Declaration, value: Any) -> bool:
    """`fits()`, or for a sampler array, whether `value` has a texture for each element."""
    kind, glsl = decl
    if kind != SAMPLER or not glsl.endswith(']'): return fits(kind, value)
    if not isinstance(value, (tuple, list)): return False
    length = int(glsl[glsl.index('[') + 1:-1])
    return len(value) == length and all(isinstance(v, TEXTURE_TYPES) for v in value)


def use_texture(value: Any, units: int | tuple[int, ...]) -> None:
    """Binds a sampler's texture to its unit, or a sampler array's to theirs."""
    if isinstance(units, tuple):
        for texture, unit in zip(value, units, strict=True): texture.use(unit)
    else: value.use(units)


def _fits(kind: str, value: Any) -> bool:
    head = value[0] if isinstance(value, tuple) and value else value
    if kind in (BUFFER, COUNTER, UNIFORM_BLOCK): return _is_buffer(head)
    if kind == SAMPLER: return isinstance(value, TEXTURE_TYPES)
    if kind == IMAGE: return isinstance(head, TEXTURE_TYPES)
    if isinstance(value, (tuple, list)): return not any(_is_gl_object(v) for v in value)
    return not _is_gl_object(value)


def _describe(value: Any) -> str:
    cls, package = type(value), type(value).__module__.split('.')[0]
    name = cls.__qualname__ if package == 'builtins' else f'{package}.{cls.__qualname__}'
    if not isinstance(value, tuple) or not value: return name
    shown = ', '.join(_describe(v) for v in value[:5])
    return f"{name} ({shown}{', ...' if len(value) > 5 else ''})"


def mismatch_error(
    owner: str, artifact: str, name: str, decl: Declaration, value: Any, origin: str = '',
) -> TlangBindingError:
    """The error for a value that doesn't fit what `name` is declared as."""
    article = 'an' if decl[0] in (IMAGE, COUNTER) else 'a'
    return TlangBindingError(
        f"{owner} '{artifact}': bind() got {_describe(value)}{origin} for '{name}', which this "
        f"artifact declares as {article} {describe(decl)}. A bind dict shared between artifacts "
        f"needs one meaning per name -- rename one of the declarations.",
        SourceLocation(module=artifact),
    )


def describe(decl: Declaration) -> str:
    """The declaration in words, such as 'uniform (vec2)'."""
    return f'{decl[0]} ({decl[1]})'


def route(target: Any, name: str, kind: str, value: Any) -> None:
    """Binds `value` to `target` with the method for its kind."""
    if kind == SAMPLER: target.bind_texture(name, value)
    elif kind == UNIFORM: target.set_uniform(name, value)
    else:
        bind = {IMAGE: target.bind_image, COUNTER: target.bind_counter,
                UNIFORM_BLOCK: target.bind_ubo}[kind]
        if isinstance(value, tuple): bind(name, *value)
        else: bind(name, value)


__all__ = [
    'BUFFER', 'SAMPLER', 'IMAGE', 'COUNTER', 'UNIFORM', 'UNIFORM_BLOCK', 'Declaration',
    'TEXTURE_TYPES', 'declarations', 'describe', 'fits', 'fits_declared', 'glsl_type',
    'mismatch_error', 'route', 'use_texture',
]
