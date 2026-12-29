# -------------------------------------------------------------
# @file          draw_targets.py
# @description   What a pipeline draws to, textures or the screen, and how.
# @license       MIT
# -------------------------------------------------------------

import ctypes
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, NamedTuple

from _moderngl import InvalidObject
import moderngl as mgl
from OpenGL import GL
from OpenGL.error import GLError

from tlang.draw_state import DrawState
from tlang.errors import SourceLocation, TlangBindingError, TlangError
from tlang.runtime import gl_raw
from tlang.runtime.binding_shadow import is_released
from tlang.runtime.graph_ops import gl_function
from tlang.runtime.texture_views import Level

Colour = tuple[float, ...]
Rect = tuple[int, int, int, int]

SHAPES = {
    'triangles': mgl.TRIANGLES, 'triangle_strip': mgl.TRIANGLE_STRIP,
    'triangle_fan': mgl.TRIANGLE_FAN, 'lines': mgl.LINES, 'line_strip': mgl.LINE_STRIP,
    'points': mgl.POINTS,
}
_BLENDS = {
    'over': (mgl.ONE, mgl.ONE_MINUS_SRC_ALPHA), 'add': (mgl.ONE, mgl.ONE),
    'alpha': (mgl.SRC_ALPHA, mgl.ONE_MINUS_SRC_ALPHA),
}
_DEPTHS = {'less': '<', 'less_equal': '<=', 'greater': '>', 'greater_equal': '>='}
# how to clear a texture by the kind of its components
_CLEARS = {
    'f': ('glClearNamedFramebufferfv', ctypes.c_float, float),
    'i': ('glClearNamedFramebufferiv', ctypes.c_int, int),
    'u': ('glClearNamedFramebufferuiv', ctypes.c_uint, int),
}


@dataclass(frozen=True, slots=True)
class ResolvedDrawState:
    """Pre-resolved GL settings for a `DrawState`."""
    mode: int
    blend: tuple[int, int] | None
    depth: str | None
    farthest: float
    disable_mask: int
    enable_mask: int


@cache
def resolve_state(state: DrawState) -> ResolvedDrawState:
    blend = _BLENDS.get(state.blend)
    depth = _DEPTHS.get(state.depth)
    disable_mask = (0 if blend else mgl.BLEND) | (0 if depth else mgl.DEPTH_TEST)
    enable_mask = (mgl.BLEND if blend else 0) | (mgl.DEPTH_TEST if depth else 0)
    farthest = 0.0 if state.depth.startswith('greater') else 1.0
    return ResolvedDrawState(
        SHAPES[state.shape], blend, depth, farthest, disable_mask, enable_mask,
    )


class Screen:
    """The window, as `tlang.screen`.

    Example:
        tlang.screen.size = glfw.get_framebuffer_size(window)  # when the window is resized
    """

    @property
    def size(self) -> tuple[int, int]:
        """What draws cover, in pixels. Set it when the window is resized, as GL doesn't say."""
        *_, width, height = _window(mgl.get_context()).viewport
        return width, height

    @size.setter
    def size(self, size: tuple[int, int]) -> None:
        width, height = size
        _window(mgl.get_context()).viewport = 0, 0, width, height

    def __repr__(self) -> str: return '<the screen>'


screen = Screen()


def _window(ctx: mgl.Context) -> mgl.Framebuffer:
    if ctx.screen is None: raise TlangError("there's no window, so no screen to draw to")
    return ctx.screen


def checked_rect(name: str, rect: Any) -> Rect:
    """An (x, y, width, height) in whole numbers."""
    try: x, y, width, height = map(int, rect)
    except (TypeError, ValueError): width = height = -1
    if width >= 0 and height >= 0: return x, y, width, height
    raise TlangError(f'{name} is (x, y, width, height), not {rect!r}')


class Target(NamedTuple):
    """What a pipeline draws to."""
    fb: mgl.Framebuffer
    srgb: bool = False
    has_depth: bool | None = None  # None until GL is asked
    kinds: tuple[str, ...] = ()  # of each texture's components, if some are integers


# by the textures drawn to
_framebuffers: dict[tuple[Any, ...], Target] = {}
# fast path for a single Texture target, avoiding a 1-tuple allocation per draw
_single_fb: dict[Any, Target] = {}
# whether a framebuffer that tlang didn't make has a depth buffer
_depths: weakref.WeakKeyDictionary[mgl.Framebuffer, bool] = weakref.WeakKeyDictionary()


def _is_one(to: Any) -> bool:
    return not isinstance(to, (tuple, list)) or isinstance(to, Level)


def _texture_of(target: Any) -> Any:
    return target.texture if isinstance(target, Level) else target


def attached_by(to: Any) -> tuple[Any, ...]:
    """The textures and levels, or the screen, that `to` is."""
    return (to,) if _is_one(to) else tuple(to)


def targets_of(to: Any) -> tuple[Any, ...]:
    """The textures, or the screen, that `to` is or has a level of."""
    return tuple(map(_texture_of, attached_by(to)))


def forget_target(texture: Any) -> None:
    """Drops what draws to a texture, as it is about to be released."""
    for target in [t for t in _single_fb if _texture_of(t) is texture]: del _single_fb[target]
    for targets in [t for t in _framebuffers if texture in map(_texture_of, t)]:
        _framebuffers.pop(targets).fb.release()


def target_of(to: Any, ctx: mgl.Context, state: ResolvedDrawState, program: str) -> Target:
    """What `to` is, for a program that draws with `state`."""
    if not _is_one(to): target = _target(tuple(to))
    elif (found := _single_fb.get(to)) is not None: target = found
    elif isinstance(to, mgl.Framebuffer): target = Target(to)
    elif to is screen: target = Target(_window(ctx))
    else: target = _single_fb[to] = _target((to,))

    if state.depth is None or target.has_depth: return target
    if target.has_depth is None and _has_depth(target.fb): return target
    how = 'ask for a depth buffer when you make the window' if to is screen else \
        "add a depth texture, as in to=[colour, Texture(size, 'depth')]"
    raise TlangBindingError(
        f"Pipeline '{program}' has a depth test, and what it draws to has no depth: {how}",
        SourceLocation(module=program))


def _has_depth(fb: mgl.Framebuffer) -> bool:
    """Whether a framebuffer has a depth buffer. GL is asked once."""
    if (known := _depths.get(fb)) is not None: return known
    place = GL.GL_DEPTH_ATTACHMENT if fb.glo else GL.GL_DEPTH
    out = (ctypes.c_int * 1)()

    def ask(what: int) -> int:
        gl_raw.call(GL.glGetNamedFramebufferAttachmentParameteriv, fb.glo, place, what, out)
        return out[0]

    try: found = bool(ask(GL.GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE)
                      and ask(GL.GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE))
    except GLError: found = True  # it can't be told
    _depths[fb] = found
    return found


def _target(targets: tuple[Any, ...]) -> Target:
    if (found := _framebuffers.get(targets)) is not None: return found
    fb = _make(targets)
    formats = [_texture_of(t).format for t in targets]
    kinds = tuple('u' if f.endswith('ui') else 'i' if f.endswith('i') else 'f'
                  for f in formats if f != 'depth')
    target = _framebuffers[targets] = Target(
        fb, any(f.startswith('srgb') for f in formats), 'depth' in formats,
        kinds if {*kinds} - {'f'} else ())
    return target


def clear_target(target: Target, clear: bool | Colour, depth: float) -> None:
    """Fills all that is drawn to with a colour, or with zeros if `clear` is True."""
    colour = () if clear is True else clear
    if not target.kinds:
        target.fb.clear(color=colour, depth=depth)
        return

    # glClear is undefined for integers
    rgba = (*colour, 0, 0, 0, 0)[:4]
    for i, kind in enumerate(target.kinds):
        name, component, number = _CLEARS[kind]
        gl_function(name)(target.fb.glo, GL.GL_COLOR, i, (component * 4)(*map(number, rgba)))
    if target.has_depth:
        gl_function(_CLEARS['f'][0])(target.fb.glo, GL.GL_DEPTH, 0, (ctypes.c_float * 1)(depth))


def _make(targets: Sequence[Any]) -> mgl.Framebuffer:
    ctx = mgl.get_context()
    for target in map(_texture_of, targets):
        if not hasattr(target, 'layers') or not hasattr(target, 'format'):
            raise TlangError(f'a pipeline draws to Textures or the screen, not {target!r}')
        if is_released(target): raise TlangError(f'{target} was released')
    colours = [t for t in targets if _texture_of(t).format != 'depth']
    depths = [t for t in targets if _texture_of(t).format == 'depth']
    if len(depths) > 1:
        raise TlangError(f'a draw has one depth texture, and to= has {len(depths)}')

    # moderngl attaches no arrays or further levels: a plain texture stands in until it's made
    stand_ins: dict[int, tuple[Any, Any]] = {}  # by attachment, with what it stands in for

    def attachable(attachment: int, target: Any) -> Any:
        if not isinstance(target, Level) and not target.layers: return getattr(target, 'gl', target)
        size = target.size[:2]
        is_depth = attachment == GL.GL_DEPTH_ATTACHMENT
        stand_in = ctx.depth_texture(size) if is_depth else ctx.texture(size, 4)
        stand_ins[attachment] = stand_in, target
        return stand_in

    made = ctx.framebuffer(
        [attachable(GL.GL_COLOR_ATTACHMENT0 + i, t) for i, t in enumerate(colours)],
        attachable(GL.GL_DEPTH_ATTACHMENT, depths[0]) if depths else None)
    for attachment, (stand_in, target) in stand_ins.items():
        glo, level = _texture_of(target).glo, target.level if isinstance(target, Level) else 0
        gl_raw.call(GL.glNamedFramebufferTexture, made.glo, attachment, glo, level)
        stand_in.release()
    return made


def framebuffers_without_fbo(ctx: mgl.Context) -> tuple[mgl.Framebuffer, Any]:
    """What to set `ctx.fbo` to when it has none or a released one, and moderngl's one in use."""
    bound = gl_raw.get_integer(GL.GL_DRAW_FRAMEBUFFER_BINDING)
    default, held = ctx.detect_framebuffer(0), ctx.mglo.fbo
    # one of tlang's may have the name of the one that was released
    is_ours = any(t.fb.glo == bound and t.fb.ctx is ctx for t in _framebuffers.values())
    if not bound or is_ours: return default, default.mglo

    # a Scope's own is held here, but so is one that was released, which GL can't bind
    default.mglo.use()
    held.use()
    gl_raw.drain_errors()
    is_live = gl_raw.get_integer(GL.GL_DRAW_FRAMEBUFFER_BINDING) == bound
    return default, held if is_live else default.mglo


def rasterize_into(
    ctx: mgl.Context, to: Any, resolved: ResolvedDrawState, clear: bool | Colour,
    viewport: Rect | None, scissor: Rect | None, vao_mglo: Any, vertices: int, instances: int,
    program: str,
) -> None:
    """Sets target and draw state, renders `vao_mglo`, and restores previous FBO and GL defaults."""
    target = target_of(to, ctx, resolved, program)
    fb, srgb = target.fb, target.srgb
    before = ctx.fbo
    # else this one would stay in use, and moderngl would use it once it's released
    if gone := before is None or before.mglo.__class__ is InvalidObject:
        before, used = framebuffers_without_fbo(ctx)
    else: used = ctx.mglo.fbo  # a Scope uses one without setting ctx.fbo
    fb_mglo = fb.mglo
    same_fb = not gone and used is fb_mglo
    blend, depth = resolved.blend, resolved.depth
    whole = None if viewport is None else fb_mglo.viewport
    try:
        if not same_fb:
            ctx.fbo = fb
            fb_mglo.use()
        if viewport is not None: fb_mglo.viewport = viewport
        if fb_mglo.scissor is not None: fb_mglo.scissor = None
        if clear is not False: clear_target(target, clear, resolved.farthest)
        if scissor is not None: fb_mglo.scissor = scissor
        # GL's own aren't kept, as reading them makes the driver finish its work
        if resolved.disable_mask: ctx.disable(resolved.disable_mask)
        if resolved.enable_mask: ctx.enable(resolved.enable_mask)
        if blend: ctx.blend_func, ctx.blend_equation = blend, mgl.FUNC_ADD
        if depth: ctx.depth_func = depth
        if srgb: ctx.enable_direct(GL.GL_FRAMEBUFFER_SRGB)
        vao_mglo.render(resolved.mode, vertices, 0, instances)
    finally:
        if resolved.enable_mask: ctx.disable(resolved.enable_mask)
        if blend: ctx.blend_func = mgl.DEFAULT_BLENDING
        if depth: ctx.depth_func = '<'
        if srgb: ctx.disable_direct(GL.GL_FRAMEBUFFER_SRGB)
        if scissor is not None: fb_mglo.scissor = None
        if viewport is not None: fb_mglo.viewport = whole
        if not same_fb:
            ctx.fbo = before
            used.use()


class _Drawing:
    """Sets what is drawn to and how. Then uses what was drawn to before, and GL's defaults."""
    __slots__ = ('_ctx', '_target', '_before', '_used', '_same_fb', '_resolved', '_viewport',
                 '_whole', '_scissor', '_clear')

    def __init__(self, to: Any, state: DrawState, clear: bool | Colour, scissor: Rect | None,
                 ctx: mgl.Context | None = None, viewport: Rect | None = None,
                 program: str = '') -> None:
        self._ctx = ctx or mgl.get_context()
        self._resolved = resolve_state(state)
        self._target = target_of(to, self._ctx, self._resolved, program)
        self._clear = clear
        self._scissor = scissor
        self._viewport = viewport
        self._whole = None if viewport is None else self._target.fb.mglo.viewport
        self._before: Any = None
        self._used: Any = None
        self._same_fb = False

    def __enter__(self) -> None:
        ctx, fb, resolved = self._ctx, self._target.fb, self._resolved
        before = ctx.fbo
        # else this one would stay in use, and moderngl would use it once it's released
        if gone := before is None or before.mglo.__class__ is InvalidObject:
            before, used = framebuffers_without_fbo(ctx)
        else: used = ctx.mglo.fbo  # a Scope uses one without setting ctx.fbo
        self._before, self._used = before, used
        fb_mglo = fb.mglo
        self._same_fb = not gone and self._used is fb_mglo
        try:
            if not self._same_fb:
                ctx.fbo = fb
                fb_mglo.use()
            if self._viewport is not None: fb_mglo.viewport = self._viewport
            if fb_mglo.scissor is not None: fb_mglo.scissor = None
            if self._clear is not False:
                clear_target(self._target, self._clear, resolved.farthest)
            if self._scissor is not None: fb_mglo.scissor = self._scissor
            # GL's own aren't kept, as reading them makes the driver finish its work
            if resolved.disable_mask: ctx.disable(resolved.disable_mask)
            if resolved.enable_mask: ctx.enable(resolved.enable_mask)
            if resolved.blend: ctx.blend_func, ctx.blend_equation = resolved.blend, mgl.FUNC_ADD
            if resolved.depth: ctx.depth_func = resolved.depth
            if self._target.srgb: ctx.enable_direct(GL.GL_FRAMEBUFFER_SRGB)
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_: Any) -> None:
        ctx, resolved = self._ctx, self._resolved
        if resolved.enable_mask: ctx.disable(resolved.enable_mask)
        if resolved.blend: ctx.blend_func = mgl.DEFAULT_BLENDING
        if resolved.depth: ctx.depth_func = '<'
        if self._target.srgb: ctx.disable_direct(GL.GL_FRAMEBUFFER_SRGB)
        if self._scissor is not None: self._target.fb.mglo.scissor = None
        if self._viewport is not None: self._target.fb.mglo.viewport = self._whole
        if not self._same_fb:
            ctx.fbo = self._before
            self._used.use()


def drawing(to: Any, state: DrawState, clear: bool | Colour, scissor: Rect | None,
            ctx: mgl.Context | None = None, viewport: Rect | None = None,
            program: str = '') -> _Drawing:
    """Sets what is drawn to and how. Then uses what was drawn to before, and GL's defaults."""
    return _Drawing(to, state, clear, scissor, ctx, viewport, program)
