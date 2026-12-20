# -------------------------------------------------------------
# @file          draw_targets.py
# @description   What a pipeline draws to, textures or the screen, and how.
# @license       MIT
# -------------------------------------------------------------

from collections.abc import Sequence
from typing import Any

from _moderngl import InvalidObject
import moderngl as mgl
from OpenGL import GL

from tlang.draw_state import DrawState
from tlang.errors import TlangError
from tlang.runtime import gl_raw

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
            if (window := ctx.screen) is None:
                raise TlangError("there's no window, so no screen to draw to")
            return window, False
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


class _Drawing:
    """Sets what is drawn to and how. Then uses what was drawn to before, and GL's defaults."""
    __slots__ = ('_ctx', '_fb', '_before', '_used', '_blend', '_depth', '_srgb', '_area', '_clear',
                 '_state')

    def __init__(self, to: Any, state: DrawState, clear: bool | Colour, area: Rect | None,
                 ctx: mgl.Context | None = None) -> None:
        self._ctx = ctx or mgl.get_context()
        self._fb, self._srgb = _framebuffer_and_srgb(to, self._ctx)
        self._state = state
        self._clear = clear
        self._area = area
        self._blend = _BLENDS.get(state.blend)
        self._depth = _DEPTHS.get(state.depth)
        self._before: Any = None
        self._used: Any = None

    def __enter__(self) -> None:
        ctx, fb = self._ctx, self._fb
        before = ctx.fbo
        # else this one would stay in use, and moderngl would use it once it's released
        if gone := before is None or before.mglo.__class__ is InvalidObject:
            before = ctx.detect_framebuffer(0)
        self._before = before
        self._used = before.mglo if gone else ctx.mglo.fbo  # a Scope uses one without setting ctx.fbo
        try:
            fb.use()
            fb.scissor = None
            if self._clear is not False:
                farthest = 0.0 if self._state.depth.startswith('greater') else 1.0
                fb.clear(color=() if self._clear is True else self._clear, depth=farthest)
            if self._area is not None: fb.scissor = self._area
            # GL's own aren't kept, as reading them makes the driver finish its work
            ctx.disable(mgl.BLEND | mgl.DEPTH_TEST)
            if self._blend:
                ctx.enable(mgl.BLEND)
                ctx.blend_func, ctx.blend_equation = self._blend, mgl.FUNC_ADD
            if self._depth:
                ctx.enable(mgl.DEPTH_TEST)
                ctx.depth_func = self._depth
            if self._srgb: ctx.enable_direct(GL.GL_FRAMEBUFFER_SRGB)
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_: Any) -> None:
        ctx = self._ctx
        if self._blend or self._depth: ctx.disable(mgl.BLEND | mgl.DEPTH_TEST)
        if self._blend: ctx.blend_func = mgl.DEFAULT_BLENDING
        if self._depth: ctx.depth_func = '<'
        if self._srgb: ctx.disable_direct(GL.GL_FRAMEBUFFER_SRGB)
        if self._area is not None: self._fb.scissor = None
        ctx.fbo = self._before
        self._used.use()


def drawing(to: Any, state: DrawState, clear: bool | Colour, area: Rect | None,
            ctx: mgl.Context | None = None) -> _Drawing:
    """Sets what is drawn to and how. Then uses what was drawn to before, and GL's defaults."""
    return _Drawing(to, state, clear, area, ctx)
