# -------------------------------------------------------------
# @file          draw_targets.py
# @description   What a pipeline draws to, textures or the screen, and how.
# @license       MIT
# -------------------------------------------------------------

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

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


class Screen:
    """The window, as `tlang.screen`."""

    @property
    def size(self) -> tuple[int, int]:
        return mgl.get_context().screen.size

    def __repr__(self) -> str: return '<the screen>'


screen = Screen()

# by the textures drawn to
_framebuffers: dict[tuple[Any, ...], mgl.Framebuffer] = {}


def targets_of(to: Any) -> tuple[Any, ...]:
    """The textures, or the screen, that `to` is."""
    return tuple(to) if isinstance(to, (tuple, list)) else (to,)


def forget_target(texture: Any) -> None:
    """Drops what draws to a texture, as it is about to be released."""
    for targets in [t for t in _framebuffers if texture in t]: _framebuffers.pop(targets).release()


def _framebuffer(to: Any) -> mgl.Framebuffer:
    if isinstance(to, mgl.Framebuffer): return to
    if to is screen:
        if (window := mgl.get_context().screen) is None:
            raise TlangError("there's no window, so no screen to draw to")
        return window
    targets = targets_of(to)
    if targets not in _framebuffers: _framebuffers[targets] = _make(targets)
    return _framebuffers[targets]


def _make(targets: Sequence[Any]) -> mgl.Framebuffer:
    ctx = mgl.get_context()
    for target in targets:
        if not hasattr(target, 'layers') or not hasattr(target, 'format'):
            raise TlangError(f'a pipeline draws to Textures or the screen, not {target!r}')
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


@contextmanager
def drawing(to: Any, state: DrawState, clear: bool | Colour, area: Rect | None) -> Iterator[None]:
    """Sets what is drawn to and how. Then uses what was drawn to before, and GL's defaults."""
    ctx, framebuffer = mgl.get_context(), _framebuffer(to)
    before = ctx.fbo
    # else this one would stay in use, and moderngl would use it once it's released
    if gone := before is None or is_released(before): before = ctx.detect_framebuffer(0)
    used = before.mglo if gone else ctx.mglo.fbo  # a Scope uses one without setting ctx.fbo
    blend, depth = _BLENDS.get(state.blend), _DEPTHS.get(state.depth)
    srgb = any(getattr(t, 'format', '').startswith('srgb') for t in targets_of(to))
    try:
        framebuffer.use()
        framebuffer.scissor = None
        if clear is not False:
            farthest = 0.0 if state.depth.startswith('greater') else 1.0
            framebuffer.clear(color=() if clear is True else clear, depth=farthest)
        if area is not None: framebuffer.scissor = area
        # GL's own aren't kept, as reading them makes the driver finish its work
        ctx.disable(mgl.BLEND | mgl.DEPTH_TEST)
        if blend:
            ctx.enable(mgl.BLEND)
            ctx.blend_func, ctx.blend_equation = blend, mgl.FUNC_ADD
        if depth:
            ctx.enable(mgl.DEPTH_TEST)
            ctx.depth_func = depth
        if srgb: ctx.enable_direct(GL.GL_FRAMEBUFFER_SRGB)
        yield
    finally:
        ctx.disable(mgl.BLEND | mgl.DEPTH_TEST)
        if blend: ctx.blend_func = mgl.DEFAULT_BLENDING
        if depth: ctx.depth_func = '<'
        if srgb: ctx.disable_direct(GL.GL_FRAMEBUFFER_SRGB)
        framebuffer.scissor = None
        ctx.fbo = before
        used.use()
