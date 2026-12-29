# -------------------------------------------------------------
# @file          draw_targets.py
# @description   What a pipeline draws to, textures or the screen, and how.
# @license       MIT
# -------------------------------------------------------------

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

from _moderngl import InvalidObject
import moderngl as mgl
from OpenGL import GL

from tlang.draw_state import DrawState
from tlang.errors import TlangError
from tlang.runtime import gl_raw
from tlang.runtime.binding_shadow import is_released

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


# by the textures drawn to: (framebuffer, is_srgb)
_framebuffers: dict[tuple[Any, ...], tuple[mgl.Framebuffer, bool]] = {}
# fast path for a single Texture target, avoiding a 1-tuple allocation per draw
_single_fb: dict[Any, tuple[mgl.Framebuffer, bool]] = {}


def targets_of(to: Any) -> tuple[Any, ...]:
    """The textures, or the screen, that `to` is."""
    return tuple(to) if isinstance(to, (tuple, list)) else (to,)


def forget_target(texture: Any) -> None:
    """Drops what draws to a texture, as it is about to be released."""
    _single_fb.pop(texture, None)
    for targets in [t for t in _framebuffers if texture in t]:
        _framebuffers.pop(targets)[0].release()


def _framebuffer(to: Any) -> mgl.Framebuffer:
    return _framebuffer_and_srgb(to, mgl.get_context())[0]


def _framebuffer_and_srgb(to: Any, ctx: mgl.Context) -> tuple[mgl.Framebuffer, bool]:
    if not isinstance(to, (tuple, list)):
        if (entry := _single_fb.get(to)) is not None: return entry
        if isinstance(to, mgl.Framebuffer): return to, False
        if to is screen:
            return _window(ctx), False
        targets = (to,)
        entry = _framebuffers.get(targets)
        if entry is None:
            srgb = getattr(to, 'format', '').startswith('srgb')
            entry = _framebuffers[targets] = _make(targets), srgb
        _single_fb[to] = entry
        return entry
    targets = tuple(to)
    entry = _framebuffers.get(targets)
    if entry is None:
        srgb = any(getattr(t, 'format', '').startswith('srgb') for t in targets)
        entry = _framebuffers[targets] = _make(targets), srgb
    return entry


def _make(targets: Sequence[Any]) -> mgl.Framebuffer:
    ctx = mgl.get_context()
    for target in targets:
        if not hasattr(target, 'layers') or not hasattr(target, 'format'):
            raise TlangError(f'a pipeline draws to Textures or the screen, not {target!r}')
        if is_released(target): raise TlangError(f'{target} was released')
    colours = [t for t in targets if t.format != 'depth']
    depths = [t for t in targets if t.format == 'depth']

    # moderngl attaches no arrays, so a plain texture stands in for each until it's made
    stand_ins = {i: ctx.texture(t.size, 4) for i, t in enumerate(colours) if t.layers}
    made = ctx.framebuffer([stand_ins.get(i, t.gl if hasattr(t, 'gl') else t)
                            for i, t in enumerate(colours)], depths[0].gl if depths else None)
    for i, stand_in in stand_ins.items():
        gl_raw.call(GL.glNamedFramebufferTexture, made.glo, GL.GL_COLOR_ATTACHMENT0 + i,
                    colours[i].glo, 0)
        stand_in.release()
    return made


def rasterize_into(
    ctx: mgl.Context, to: Any, resolved: ResolvedDrawState, clear: bool | Colour,
    viewport: Rect | None, scissor: Rect | None, vao_mglo: Any, vertices: int, instances: int,
) -> None:
    """Sets target and draw state, renders `vao_mglo`, and restores previous FBO and GL defaults."""
    fb, srgb = _framebuffer_and_srgb(to, ctx)
    before = ctx.fbo
    # else this one would stay in use, and moderngl would use it once it's released
    if gone := before is None or before.mglo.__class__ is InvalidObject:
        before = ctx.detect_framebuffer(0)
    used = before.mglo if gone else ctx.mglo.fbo  # a Scope uses one without setting ctx.fbo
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
        if clear is not False:
            fb.clear(color=() if clear is True else clear, depth=resolved.farthest)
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
    __slots__ = ('_ctx', '_fb', '_before', '_used', '_same_fb', '_resolved', '_srgb',
                 '_viewport', '_whole', '_scissor', '_clear')

    def __init__(self, to: Any, state: DrawState, clear: bool | Colour, scissor: Rect | None,
                 ctx: mgl.Context | None = None, viewport: Rect | None = None) -> None:
        self._ctx = ctx or mgl.get_context()
        self._fb, self._srgb = _framebuffer_and_srgb(to, self._ctx)
        self._resolved = resolve_state(state)
        self._clear = clear
        self._scissor = scissor
        self._viewport = viewport
        self._whole = None if viewport is None else self._fb.mglo.viewport
        self._before: Any = None
        self._used: Any = None
        self._same_fb = False

    def __enter__(self) -> None:
        ctx, fb, resolved = self._ctx, self._fb, self._resolved
        before = ctx.fbo
        # else this one would stay in use, and moderngl would use it once it's released
        if gone := before is None or before.mglo.__class__ is InvalidObject:
            before = ctx.detect_framebuffer(0)
        self._before = before
        self._used = before.mglo if gone else ctx.mglo.fbo  # a Scope uses one without setting ctx.fbo
        fb_mglo = fb.mglo
        self._same_fb = not gone and self._used is fb_mglo
        try:
            if not self._same_fb:
                ctx.fbo = fb
                fb_mglo.use()
            if self._viewport is not None: fb_mglo.viewport = self._viewport
            if fb_mglo.scissor is not None: fb_mglo.scissor = None
            if self._clear is not False:
                fb.clear(color=() if self._clear is True else self._clear, depth=resolved.farthest)
            if self._scissor is not None: fb_mglo.scissor = self._scissor
            # GL's own aren't kept, as reading them makes the driver finish its work
            if resolved.disable_mask: ctx.disable(resolved.disable_mask)
            if resolved.enable_mask: ctx.enable(resolved.enable_mask)
            if resolved.blend: ctx.blend_func, ctx.blend_equation = resolved.blend, mgl.FUNC_ADD
            if resolved.depth: ctx.depth_func = resolved.depth
            if self._srgb: ctx.enable_direct(GL.GL_FRAMEBUFFER_SRGB)
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_: Any) -> None:
        ctx, resolved = self._ctx, self._resolved
        if resolved.enable_mask: ctx.disable(resolved.enable_mask)
        if resolved.blend: ctx.blend_func = mgl.DEFAULT_BLENDING
        if resolved.depth: ctx.depth_func = '<'
        if self._srgb: ctx.disable_direct(GL.GL_FRAMEBUFFER_SRGB)
        if self._scissor is not None: self._fb.mglo.scissor = None
        if self._viewport is not None: self._fb.mglo.viewport = self._whole
        if not self._same_fb:
            ctx.fbo = self._before
            self._used.use()


def drawing(to: Any, state: DrawState, clear: bool | Colour, scissor: Rect | None,
            ctx: mgl.Context | None = None, viewport: Rect | None = None) -> _Drawing:
    """Sets what is drawn to and how. Then uses what was drawn to before, and GL's defaults."""
    return _Drawing(to, state, clear, scissor, ctx, viewport)
