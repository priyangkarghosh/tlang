# -------------------------------------------------------------
# @file          pipeline.py
# @author        Priyangkar Ghosh
# @created       2026-09-07
# @description   Pipeline: the linked stages of a [program(...)].
# @license       MIT
# -------------------------------------------------------------

import ctypes
from typing import Any, Mapping

from moderngl import Buffer, VertexArray
from OpenGL import GL

from tlang.draw_state import DrawState
from tlang.runtime import gl_raw
from tlang.runtime.artifact import Artifact
from tlang.runtime.draw_targets import (
    SHAPES, Colour, Rect, ResolvedDrawState, drawing, rasterize_into, resolve_state,
)


class Pipeline(Artifact):
    """The linked stages of a `[program(...)]`. Get one from the `ShaderManager`, by name.

    Example:
        shaders.present.rasterize(3, to=tlang.screen, _image=texture, exposure=1.5)
    """
    __slots__ = ('_stages', '_state', '_resolved_for', '_resolved', '_empty')

    _KIND = 'Pipeline'
    _RAN = 'rendered'
    _RUNNING = 'rendering'

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._stages: Mapping[str, str] = {}
        self._state = DrawState()
        self._resolved_for: DrawState | None = None
        self._resolved: ResolvedDrawState | None = None
        self._empty: VertexArray | None = None  # a vertex array of no buffers

    @property
    def stages(self) -> Mapping[str, str]:
        """The function of each stage, as `[program(...)]` names them."""
        return self._stages

    def _draw_state(self) -> ResolvedDrawState:
        if self._resolved_for is not self._state:
            self._resolved = resolve_state(self._state)
            self._resolved_for = self._state
        return self._resolved  # type: ignore[return-value]

    def rasterize(
        self, vertices: int, /, *, to: Any, instances: int = 1, clear: bool | Colour = False,
        area: Rect | None = None, **bindings: Any,
    ) -> None:
        """Binds `bindings`, then draws this many vertices, which the shader makes.

        `to` is a `Texture`, several, or `tlang.screen`. `clear` empties it first, or fills it with
        a colour. `area` is the (x, y, width, height) drawn to, all of it by default.
        """
        vao = self._prepared(bindings)
        rasterize_into(self._ctx, to, self._draw_state(), clear, area, vao.mglo, vertices, instances)

    def rasterize_indirect(
        self, buffer: Any, offset: int = 0, /, *, to: Any, clear: bool | Colour = False,
        area: Rect | None = None, **bindings: Any,
    ) -> None:
        """Like `rasterize()`, with the counts at `offset` bytes in `buffer`.

        They are four uints: vertices, instances, first vertex and first instance.
        """
        self._check_counts(buffer, offset, 4)
        vao = self._prepared(bindings)
        with drawing(to, self._state, clear, area, self._ctx):
            # moderngl draws with index counts
            gl_raw.clear_stale_errors('draw')
            GL.glUseProgram(self.glo)
            GL.glBindVertexArray(vao.glo)
            GL.glBindBuffer(GL.GL_DRAW_INDIRECT_BUFFER, buffer.glo)
            GL.glDrawArraysIndirect(SHAPES[self._state.shape], ctypes.c_void_p(offset))

    def _prepared(self, bindings: dict[str, Any]) -> VertexArray:
        self._prepare(bindings)
        if self._empty is None: self._empty = self._ctx.vertex_array(self._mglo, [])
        return self._empty

    def render(
        self, vao: VertexArray, mode: int | None = None, vertices: int = -1, first: int = 0,
        instances: int = -1, **bindings: Any,
    ) -> None:
        """Binds `bindings`, then runs `vao.render()`."""
        self._prepare(bindings)
        vao.render(mode, vertices, first, instances)

    def render_indirect(
        self, vao: VertexArray, buffer: Buffer, mode: int | None = None, count: int = -1,
        first: int = 0, **bindings: Any,
    ) -> None:
        """Binds `bindings`, then runs `vao.render_indirect()`."""
        self._prepare(bindings)
        vao.render_indirect(buffer, mode, count, first)

    def transform(
        self, vao: VertexArray, buffer: Buffer, mode: int | None = None, vertices: int = -1,
        first: int = 0, instances: int = -1, buffer_offset: int = 0, **bindings: Any,
    ) -> None:
        """Binds `bindings`, then runs `vao.transform()`."""
        self._prepare(bindings)
        vao.transform(buffer, mode, vertices, first, instances, buffer_offset)
