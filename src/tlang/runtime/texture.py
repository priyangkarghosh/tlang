# -------------------------------------------------------------
# @file          texture.py
# @description   Texture: one by GLSL's name for its format, filled without waiting for the GPU.
# @license       MIT
# -------------------------------------------------------------

import ctypes
import difflib
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from numbers import Integral, Real
from typing import Any, NamedTuple

import moderngl as mgl
import numpy as np
from OpenGL import GL
from OpenGL.error import GLError

from tlang.draw_state import DrawState
from tlang.errors import TlangError
from tlang.runtime import gl_raw
from tlang.runtime.arena import own
from tlang.runtime.binding_shadow import IMAGES, NAMES, TEXTURES, Released, is_released
from tlang.runtime.draw_targets import drawing, forget_target, resolve_state, target_of
from tlang.runtime.graph_ops import gl_function
from tlang.runtime.late_copies import LateCopies
from tlang.runtime.pinned_buffer import create_pinned_buffer, is_busy
from tlang.runtime.texture_views import Level, alias, forget_name, size_at

UPLOADS = 3  # how many of a texture's the GPU may be behind

Size = tuple[int, int] | tuple[int, int, int]
_Box = tuple[int, int, int, int, int, int]  # x, y and z or layer, then as many of each

_LAYOUTS = {1: GL.GL_RED, 2: GL.GL_RG, 3: GL.GL_RGB, 4: GL.GL_RGBA}
_INTEGER_LAYOUTS = {1: GL.GL_RED_INTEGER, 2: GL.GL_RG_INTEGER, 4: GL.GL_RGBA_INTEGER}
_COMPARES = {'less': '<', 'less_equal': '<=', 'greater': '>', 'greater_equal': '>='}
_KINDS = {
    'f1': GL.GL_UNSIGNED_BYTE, 'nu2': GL.GL_UNSIGNED_SHORT, 'ni1': GL.GL_BYTE, 'ni2': GL.GL_SHORT,
    'f2': GL.GL_HALF_FLOAT, 'f4': GL.GL_FLOAT, 'i1': GL.GL_BYTE, 'u1': GL.GL_UNSIGNED_BYTE,
    'i2': GL.GL_SHORT, 'u2': GL.GL_UNSIGNED_SHORT, 'i4': GL.GL_INT, 'u4': GL.GL_UNSIGNED_INT,
}


class _Format(NamedTuple):
    components: int
    dtype: str  # moderngl's name for a component's type
    internal: int | None = None  # GL's name for it, where moderngl has none

    @property
    def is_integer(self) -> bool:
        return self.dtype[0] in 'iu'

    @property
    def pixels(self) -> tuple[int, int]:
        """The layout and type of the pixels Python gives and gets."""
        layouts = _INTEGER_LAYOUTS if self.is_integer else _LAYOUTS
        layout = GL.GL_DEPTH_COMPONENT if self is FORMATS['depth'] else layouts[self.components]
        return layout, _KINDS[self.dtype]


def _formats() -> dict[str, _Format]:
    types = {'8': 'f1', '8_snorm': 'ni1', '16': 'nu2', '16_snorm': 'ni2', '16f': 'f2', '32f': 'f4',
             '8i': 'i1', '8ui': 'u1', '16i': 'i2', '16ui': 'u2', '32i': 'i4', '32ui': 'u4'}
    named = {f'{channels}{bits}': _Format(len(channels), dtype)
             for channels in ('r', 'rg', 'rgba') for bits, dtype in types.items()}
    return named | {
        'srgb8_alpha8': _Format(4, 'f1', GL.GL_SRGB8_ALPHA8),
        'r11f_g11f_b10f': _Format(3, 'f2', GL.GL_R11F_G11F_B10F),
        'rgb10_a2': _Format(4, 'f1', GL.GL_RGB10_A2),
        'rgb9_e5': _Format(3, 'f2', GL.GL_RGB9_E5),
        'depth': _Format(1, 'f4'),
    }


FORMATS = _formats()


class Texture:
    """A 2D texture, or a 3D one if `size` has three numbers. It starts as zeros.

    `layers` makes it an array of 2D ones, and `levels` is how many mip levels it has. Past its
    edge is its edge, or itself again if it's `repeat`.

    Example:
        light = Texture((width, height), 'rgba16f', linear=True)
        shaders.blur.across.dispatch_for(width, height, _light=light)
    """

    def __init__(
        self, size: Size, format: str = 'rgba8', *, layers: int = 0, levels: int = 1,
        linear: bool = False, repeat: bool = False, swizzle: str = 'RGBA',
        compare: str | None = None,
    ) -> None:
        """`format` is GLSL's name for it, or 'srgb8_alpha8', 'rgb9_e5' or 'depth'.

        `compare` makes a 'depth' one for a `sampler2DShadow`, which gives 1 where the depth asked
        about is 'less', 'less_equal', 'greater' or 'greater_equal' than the texture's.
        """
        if compare is not None and (format != 'depth' or compare not in (*_COMPARES,)):
            raise TlangError(f"compare={compare!r} of a '{format}' texture: only a 'depth' one "
                             f"compares, by {', '.join(map(repr, _COMPARES))}")
        self._init(size, format, layers, levels, linear, repeat, swizzle, None)
        if compare is None: return
        self._compares = True
        self._gl.compare_func = _COMPARES[compare]

    def view(self, format: str, *, linear: bool = False, repeat: bool = False) -> 'Texture':
        """A compatible 2D colour view of all levels. Releasing this texture releases its views."""
        if self._layers or len(self._size) != 2 or self._format == 'depth' or format == 'depth':
            raise TlangError('views need plain 2D colour textures')
        if is_released(self): raise TlangError(f'{self} was released')
        view = Texture.__new__(Texture)
        view._init(self.size, format, 0, self._levels, linear, repeat, 'RGBA', self)
        alias(self, view)
        self._views.add(view)
        return view

    def _init(self, size: Size, format: str, layers: int, levels: int, linear: bool,
              repeat: bool, swizzle: str, source: 'Texture | None') -> None:
        if (found := FORMATS.get(format)) is None:
            near = difflib.get_close_matches(str(format).lower(), FORMATS, n=1)
            hint = f"Did you mean '{near[0]}'?" if near else f"There are {', '.join(FORMATS)}"
            raise TlangError(f"no texture format '{format}'. {hint}")
        _check_sizes(size, layers, levels)
        if (found.internal or format == 'depth') and (layers or len(size) == 3):
            raise TlangError(f"only a plain 2D texture can be '{format}'")
        if levels > 1 and found.is_integer and (layers or len(size) == 3):
            raise TlangError(f"a texture of integers, as '{format}' is, has just one level")
        # moderngl crashes on some that are wrong
        if not re.fullmatch('[RGBA01]{1,4}', str(swizzle), re.IGNORECASE):
            raise TlangError(f"swizzle={swizzle!r} isn't four of 'RGBA01', as in 'BGRA'")
        self._size, self._format, self._layers = tuple(size), format, layers
        self._bytes = found.components * int(found.dtype[-1])  # per pixel
        self._image_format = found.internal or 0
        self._levels, self._compares = levels, False
        # as GLSL calls it, after 'sampler' or 'image'
        dims = '2DArray' if layers else f'{len(size)}D'
        self._glsl = found.dtype[0] + dims if found.is_integer else dims
        self._uploads, self._copies = _Uploads(), LateCopies()
        self._views: set[Texture] = set()
        self._source = source
        self._immutable = not layers and len(size) == 2 and format != 'depth'
        # GL draws to no rgb9_e5, and a framebuffer clears integers and further levels another way
        self._clears_as_target = self._immutable and levels == 1 and format != 'rgb9_e5' \
            and not found.is_integer
        if source and self._bits() != source._bits():
            raise TlangError(f"'{source.format}' and '{format}' have incompatible view formats")
        if self._immutable and found.is_integer and linear:
            raise TlangError(f"'{format}' needs nearest filtering. Use linear=False")
        try: self._fill(found, linear, repeat, swizzle)
        except (GLError, mgl.Error) as e:
            if hasattr(self, '_gl'): self.release()
            raise TlangError(f"the driver can't make {self}") from e
        own(self)

    def _bits(self) -> int:
        # uncompressed colour formats share a view class by texel size
        return 32 if self._image_format else 8 * self._bytes

    def _fill(self, found: _Format, linear: bool, repeat: bool, swizzle: str) -> None:
        size, levels = self._size, self._levels
        if self._immutable:
            internal = found.internal or getattr(GL, f'GL_{self._format.upper()}')
            self._gl = _colour(size, found, internal, levels, self._source)
        else:
            self._gl = _make(size, found, self._layers, self._format == 'depth')
            if levels > 1: self._gl.build_mipmaps(max_level=levels - 1)
        near, far = (mgl.LINEAR, mgl.LINEAR_MIPMAP_LINEAR) if linear else \
            (mgl.NEAREST, mgl.NEAREST_MIPMAP_NEAREST)
        self._gl.filter = (far if levels > 1 else near), near
        for axis in 'xyz'[:len(size)]: setattr(self._gl, f'repeat_{axis}', repeat)
        if swizzle != 'RGBA': self._gl.swizzle = swizzle
        if self._source is None: self._clear_image(())

    @property
    def gl(self) -> Any:
        """The moderngl texture."""
        return self._gl

    @property
    def mglo(self) -> Any: return self._gl.mglo

    @property
    def glo(self) -> int: return self._gl.glo

    @property
    def size(self) -> Size:
        """Its size, without its layers."""
        return self._size

    @property
    def format(self) -> str: return self._format

    @property
    def layers(self) -> int:
        """How many layers it has. 0 if it's not an array."""
        return self._layers

    def level(self, n: int) -> Level:
        """A mip level, to bind as an image or to draw to."""
        self._check_level(n)
        return Level(self, True, True, n)

    def build_levels(self) -> None:
        """Fills the further mip levels from the first, which nothing else does."""
        if FORMATS[self._format].is_integer:
            raise TlangError(f"the levels of {self} can't be built, as GL doesn't average "
                             f"integers: write each with a kernel or upload(level=...)")
        gl_raw.call(GL.glGenerateTextureMipmap, self.glo)

    def _check_level(self, n: Any) -> None:
        if n in range(self._levels): return
        raise TlangError(f'{self} has no level {n}: its levels go from 0 to {self._levels - 1}')

    def _box(self, at: tuple[int, int], size: tuple[int, int] | None, layer: int | None,
             level: int, doing: str) -> _Box:
        """The pixels meant, or an error that starts with `doing`."""
        self._check_level(level)
        (x, y), (width, height, *depth) = at, size_at(self._size, level)
        if depth:
            if not (any(at) or size or layer): return 0, 0, 0, width, height, *depth
        else:
            w, h = size or (width, height)
            if 0 <= x <= x + w <= width and 0 <= y <= y + h <= height \
                    and (layer is None or layer in range(self._layers or 1)):
                first, layers = (0, self._layers or 1) if layer is None else (layer, 1)
                return int(x), int(y), int(first), int(w), int(h), layers
        raise TlangError(f'{self} {doing} at={at}, size={size}, layer={layer}'
                         + (f', level={level}' if level else '')
                         + (': a 3D texture is uploaded whole, and read whole' if depth else ''))

    def upload(self, pixels: Any, *, at: tuple[int, int] = (0, 0),
               size: tuple[int, int] | None = None, layer: int = 0, level: int = 0) -> None:
        """Writes pixels at `at`, `size` of them. Waits for the GPU if it's frames behind."""
        box = x, y, _, w, h, _ = self._upload_box(at=at, size=size, layer=layer, level=level)
        self._check_pixels(pixels, box)

        # calls GL directly, as asking for its errors waits for the driver's thread
        bind = gl_function('glBindBuffer')
        with self._uploads.holding(self._gl.ctx, pixels) as held:
            bind(GL.GL_PIXEL_UNPACK_BUFFER, held)
            gl_function('glPixelStorei')(GL.GL_UNPACK_ALIGNMENT, 1)
            if self._layers or len(self._size) == 3:
                write, place = gl_function('glTextureSubImage3D'), box
            else: write, place = gl_function('glTextureSubImage2D'), (x, y, w, h)
            write(self.glo, level, *place, *FORMATS[self._format].pixels, None)
            bind(GL.GL_PIXEL_UNPACK_BUFFER, 0)

    def _check_pixels(self, pixels: Any, box: _Box) -> None:
        w, h, takes = box[3], box[4], self._bytes_of(box)
        if (given := memoryview(pixels).nbytes) != takes:
            of = f' of {pixels.dtype}' if isinstance(pixels, np.ndarray) else ''
            raise TlangError(f'{w}x{h} pixels of {self} are {takes} bytes, not {given}{of}')
        kind = FORMATS[self._format].dtype.lstrip('n')
        if isinstance(pixels, np.ndarray) and pixels.dtype.kind in 'iuf' and kind[1] != '1' \
                and pixels.dtype.kind != kind[0]:
            raise TlangError(f"{self} can't take pixels of {pixels.dtype}")

    def _upload_box(self, *, at: tuple[int, int] = (0, 0), size: tuple[int, int] | None = None,
                    layer: int = 0, level: int = 0) -> _Box:
        return self._box(at, size, layer, level, "can't take pixels")

    def read(self, *, at: tuple[int, int] = (0, 0), size: tuple[int, int] | None = None,
             layer: int | None = None, level: int = 0) -> bytes:
        """Its pixels, once the GPU has finished with it: `size` of them at `at`, or all.

        They are of one `layer`, or of every one.
        """
        box = self._box(at, size, layer, level, "can't give the pixels")
        out = (ctypes.c_ubyte * self._bytes_of(box))()
        gl_function('glPixelStorei')(GL.GL_PACK_ALIGNMENT, 1)
        gl_raw.call(GL.glGetTextureSubImage, self.glo, level, *box,
                    *FORMATS[self._format].pixels, len(out), out)
        return bytes(out)

    def read_late(self, *, at: tuple[int, int] = (0, 0), size: tuple[int, int] | None = None,
                  layer: int | None = None, level: int = 0) -> bytes | None:
        """What `read()` gave 2 calls ago, or None on the first 2. Doesn't wait for the GPU.

        Call it once a frame for each part. It keeps the copies of the last 32 parts read.
        """
        box = self._box(at, size, layer, level, "can't give the pixels")
        takes, glo = self._bytes_of(box), self.glo

        def copy(into: int) -> None:
            bind = gl_function('glBindBuffer')
            bind(GL.GL_PIXEL_PACK_BUFFER, into)
            gl_function('glPixelStorei')(GL.GL_PACK_ALIGNMENT, 1)
            gl_function('glGetTextureSubImage')(
                glo, level, *box, *FORMATS[self._format].pixels, takes, None)
            bind(GL.GL_PIXEL_PACK_BUFFER, 0)

        return self._copies.take(self._gl.ctx, (box, level), takes, copy)

    def _bytes_of(self, box: _Box) -> int:
        return box[3] * box[4] * box[5] * self._bytes

    def copy_to(self, texture: 'Texture', *, corner: tuple[int, int] = (0, 0),
                size: tuple[int, int] | None = None, at: tuple[int, int] = (0, 0),
                layer: int = 0, level: int = 0, from_layer: int = 0, from_level: int = 0) -> None:
        """Copies `size` pixels at `corner` of this to `at` of `texture`.

        `layer` and `level` are those of `texture`, `from_layer` and `from_level` this one's.
        """
        args = self._copy_args(texture, corner=corner, size=size, at=at, layer=layer, level=level,
                               from_layer=from_layer, from_level=from_level)
        gl_function('glCopyImageSubData')(*args)

    def _copy_args(
        self, texture: 'Texture', *, corner: tuple[int, int] = (0, 0),
        size: tuple[int, int] | None = None, at: tuple[int, int] = (0, 0),
        layer: int = 0, level: int = 0, from_layer: int = 0, from_level: int = 0,
    ) -> tuple[int, ...]:
        # GL would only set an error, which costs a wait to ask for
        self._check_level(from_level)
        size = size or size_at(self._size[:2], from_level)
        if not (isinstance(texture, Texture) and self._copies_as(texture)
                and self._holds(corner, size, from_layer, from_level)
                and texture._holds(at, size, layer, level)):
            raise TlangError(
                f"can't copy {'x'.join(map(str, size))} pixels of {self} at {corner} to {texture} "
                f"at {at}: both must be 2D, of one format, and have those layers and levels, "
                f"large enough")
        return (self.glo, _target_of(self), from_level, *corner, from_layer,
                texture.glo, _target_of(texture), level, *at, layer, *size, 1)

    def _copies_as(self, texture: 'Texture') -> bool:
        # GL copies between colours whose pixels take as many bytes
        if len(self._size) != 2 or len(texture._size) != 2: return False
        if self._format == texture._format: return True
        return 'depth' not in (self._format, texture._format) and self._bytes == texture._bytes

    def _holds(self, at: tuple[int, int], size: tuple[int, int], layer: int, level: int) -> bool:
        if level not in range(self._levels) or layer not in range(self._layers or 1): return False
        held = size_at(self._size, level)
        return all(0 <= a < a + n <= most for a, n, most in zip(at, size, held, strict=True))

    def clear(self, value: float | Sequence[float] = 0) -> None:
        """Sets every channel to `value`, or each to its own of several."""
        values = self._clear_values(value)
        if any(values) or not self._clears_as_target: return self._clear_image(values)
        # takes a tenth of the CPU time of glClearTexImage, but may round other values its own way
        ctx, plain = self._gl.ctx, resolve_state(DrawState())
        with drawing(ctx) as state: state.set(target_of(self, ctx, plain, ''), plain, (0.0,) * 4)

    def _clear_values(self, value: float | Sequence[float]) -> tuple[float, ...]:
        form = FORMATS[self._format]
        several = isinstance(value, (tuple, list, np.ndarray))
        values = tuple(value) if several else (value,) * form.components
        wanted = Integral if form.is_integer else Real
        if len(values) != form.components or not all(isinstance(v, wanted) for v in values):
            number = 'a whole number' if form.is_integer else 'a number'
            raise TlangError(f'{self} is cleared to {number}, or to {form.components} in a tuple, '
                             f'one per channel, not to {value!r}')
        return values

    def _clear_image(self, values: tuple[float, ...]) -> None:
        if self._format == 'depth':
            layout, kind, array = GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, ctypes.c_float
        elif self._format.endswith('ui'):
            layout, kind, array = GL.GL_RGBA_INTEGER, GL.GL_UNSIGNED_INT, ctypes.c_uint
        elif self._format.endswith('i'):
            layout, kind, array = GL.GL_RGBA_INTEGER, GL.GL_INT, ctypes.c_int
        else: layout, kind, array = GL.GL_RGBA, GL.GL_FLOAT, ctypes.c_float
        texel = (array * 4)(*values)
        for level in range(self._levels):
            gl_raw.call(GL.glClearTexImage, self.glo, level, layout, kind, texel)

    def release(self) -> None:
        if is_released(self): return
        for view in tuple(self._views): view.release()
        if self._source is not None:
            forget_name(self.glo)
            self._source._views.discard(self)
            self._source = None
        forget_target(self)
        self._uploads.release()
        self._copies.release()
        if self._immutable: GL.glDeleteTextures([self.glo])
        self._gl.release()
        self._gl = Released(str(self))
        for table in (TEXTURES, IMAGES, NAMES): table.bump()

    # what binds one calls these
    def use(self, unit: int) -> None: self._gl.use(unit)

    def bind_to_image(self, unit: int, read: bool = True, write: bool = True, level: int = 0,
                      format: int = 0) -> None:
        self._gl.bind_to_image(unit, read, write, level, format or self._image_format)

    def __repr__(self) -> str:
        of = f' of {self._layers}' if self._layers else ''
        return f"<Texture {self._format} {'x'.join(map(str, self._size))}{of}>"


def _target_of(texture: Any) -> int:
    return GL.GL_TEXTURE_2D_ARRAY if texture.layers else GL.GL_TEXTURE_2D


def _check_sizes(size: Any, layers: int, levels: int) -> None:
    whole = isinstance(size, (tuple, list)) and all(isinstance(n, (int, np.integer)) for n in size)
    if not whole or len(size) not in (2, 3) or min(size) < 1:
        raise TlangError(f"a texture's size is two or three whole numbers, not {size!r}")
    if layers < 0: raise TlangError(f"a texture can't have {layers} layers")
    most = int(max(size)).bit_length()
    if not 1 <= levels <= most:
        raise TlangError(f'a texture of size {tuple(size)} has 1 to {most} levels, not {levels}')


def _colour(size: Size, fmt: _Format, internal: int, levels: int, source: Texture | None) -> Any:
    # glTextureView requires immutable storage and an unused name for the view
    name = GL.GLuint()
    target = GL.GL_TEXTURE_2D
    try:
        if source is None:
            GL.glCreateTextures(target, 1, name)
            forget_name(name.value)
            GL.glTextureStorage2D(name.value, levels, internal, *size)
        else:
            GL.glGenTextures(1, name)
            GL.glTextureView(name.value, target, source.glo, internal, 0, levels, 0, 1)
        GL.glTextureParameteri(name.value, GL.GL_TEXTURE_MAX_LEVEL, levels - 1)
        ctx = mgl.get_context()
        return ctx.external_texture(name.value, size, fmt.components, 0, fmt.dtype)
    except (GLError, mgl.Error):
        GL.glDeleteTextures([name.value])
        raise


def _make(size: Size, format: _Format, layers: int, depth: bool) -> Any:
    ctx, (components, dtype, _) = mgl.get_context(), format
    if depth:
        texture = ctx.depth_texture(size)
        texture.compare_func = ''  # sampled as it is, not compared
        return texture
    if layers: return ctx.texture_array((*size, layers), components, dtype=dtype)
    return ctx.texture3d(size, components, dtype=dtype)


class _Uploads:
    """Buffers that uploads to a texture take turns in, so that none waits for the last."""

    def __init__(self) -> None:
        self._held: list[Any] = []  # pinned buffers, the oldest first

    @contextmanager
    def holding(self, ctx: mgl.Context, pixels: Any) -> Iterator[int]:
        """The GL name of a buffer with `pixels` in it."""
        data = np.ascontiguousarray(pixels if isinstance(pixels, np.ndarray)
                                    else np.frombuffer(pixels, np.uint8))
        pinned = self._turn(ctx, data.nbytes)
        pinned.write(data)
        yield pinned.glo
        pinned.fence()

    def _turn(self, ctx: mgl.Context, size: int) -> Any:
        # the oldest, unless the GPU is still to read it and there can be more
        due = None
        if self._held and (len(self._held) == UPLOADS or not is_busy(self._held[0])):
            due = self._held.pop(0)
            if due.size < size:
                due.release()
                due = None
        if due is None: due = create_pinned_buffer(ctx, size, read=False)
        self._held.append(due)
        return due

    def release(self) -> None:
        for pinned in self._held: pinned.release()
        self._held = []


__all__ = ['FORMATS', 'Texture']
