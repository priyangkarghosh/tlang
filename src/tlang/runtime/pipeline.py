# -------------------------------------------------------------
# @file          pipeline.py
# @author        Priyangkar Ghosh
# @created       2026-09-07
# @description   Pipeline: the linked stages of a [program(...)].
# @license       MIT
# -------------------------------------------------------------

import ctypes
import warnings
from contextlib import AbstractContextManager
from typing import Any, Mapping

from moderngl import (
    ATOMIC_COUNTER_BARRIER_BIT, COMMAND_BARRIER_BIT, SHADER_STORAGE_BARRIER_BIT, Buffer, StorageBlock,
    VertexArray,
)
from OpenGL import GL

from tlang.draw_state import DrawState
from tlang.runtime import gl_raw
from tlang.runtime.arena import own
from tlang.runtime.artifact import Artifact
from tlang.runtime.binding_shadow import is_released
from tlang.runtime.draw_targets import (
    SHAPES, Colour, Rect, ResolvedDrawState, checked_rect, drawing, rasterize_into, resolve_state,
)
from tlang.runtime.kernel import IMAGE_WRITE_BARRIER_BITS

COMMAND_UINTS = 5  # of an indirect draw, as moderngl steps through them


def _with_given(bindings: dict[str, Any], **options: Any) -> dict[str, Any]:
    """`bindings` with the options given, which without a target are names as any other."""
    return bindings | {name: value for name, value in options.items() if value is not None}


class Pipeline(Artifact):
    """The linked stages of a `[program(...)]`. Get one from the `ShaderManager`, by name.

    Example:
        shaders.present.rasterize(3, to=tlang.screen, _image=texture, exposure=1.5)
    """
    __slots__ = ('_stages', '_state', '_resolved_for', '_resolved', '_empty', '_writes')

    _KIND = 'Pipeline'
    _RAN = 'rendered'
    _RUNNING = 'rendering'

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._stages: Mapping[str, str] = {}
        self._state = DrawState()
        self._resolved_for: DrawState | None = None
        self._resolved: ResolvedDrawState | None = None
        self._empty = self._ctx.vertex_array(self._mglo, [])  # a vertex array of no buffers
        own(self._empty)
        self._writes: int | None = None  # the barrier for what its stages write, or 0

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
        viewport: Rect | None = None, scissor: Rect | None = None, area: Rect | None = None,
        barrier: bool | int = True, **bindings: Any,
    ) -> None:
        """Binds `bindings`, then draws this many vertices, which the shader makes.

        `to` is a `Texture`, several, or `tlang.screen`. `clear` empties it first, or fills it with
        a colour. `viewport` is the (x, y, width, height) that the picture is fitted into, and
        `scissor` the one it is cropped to. `area` is the old name of `scissor`. `barrier` is False
        for no barrier after a draw that writes a buffer or an image, or a barrier's bits.
        """
        if not (viewport is scissor is area is None):
            viewport, scissor = self._rects(bindings, viewport, scissor, area)
        vao = self._prepared(bindings)
        rasterize_into(self._ctx, to, self._draw_state(), clear, viewport, scissor, vao.mglo,
                       vertices, instances, self._name)
        if barrier: self._end(barrier)

    def rasterize_indirect(
        self, buffer: Any, offset: int = 0, /, *, to: Any, clear: bool | Colour = False,
        viewport: Rect | None = None, scissor: Rect | None = None, area: Rect | None = None,
        barrier: bool | int = True, **bindings: Any,
    ) -> None:
        """Like `rasterize()`, with the counts at `offset` bytes in `buffer`.

        They are four uints: vertices, instances, first vertex and first instance. A barrier before
        it has it read those that a shader wrote, unless `barrier` is False.
        """
        self._check_counts(buffer, offset, 4)
        if not (viewport is scissor is area is None):
            viewport, scissor = self._rects(bindings, viewport, scissor, area)
        vao = self._prepared(bindings)
        if barrier: self._ctx.memory_barrier(COMMAND_BARRIER_BIT)
        with drawing(to, self._state, clear, scissor, self._ctx, viewport, self._name):
            # moderngl draws with index counts
            gl_raw.clear_stale_errors('draw')
            GL.glUseProgram(self.glo)
            GL.glBindVertexArray(vao.glo)
            GL.glBindBuffer(GL.GL_DRAW_INDIRECT_BUFFER, buffer.glo)
            GL.glDrawArraysIndirect(SHAPES[self._state.shape], ctypes.c_void_p(offset))
        if barrier: self._end(barrier)

    def _end(self, barrier: bool | int) -> None:
        bits = self._write_bits() if barrier is True else barrier
        if bits: self._ctx.memory_barrier(bits)

    def _write_bits(self) -> int:
        """The barrier for what its stages write, which is found once."""
        if self._writes is None:
            bits = ATOMIC_COUNTER_BARRIER_BIT if self._atomic_counters else 0
            if self._written_images: bits |= IMAGE_WRITE_BARRIER_BITS
            if self._writes_a_buffer(): bits |= SHADER_STORAGE_BARRIER_BIT
            self._writes = bits
        return self._writes

    def _writes_a_buffer(self) -> bool:
        blocks = [b.name for b in map(self._mglo.__getitem__, self._mglo)
                  if isinstance(b, StorageBlock)]
        # a block that the scan didn't find may be written
        if all(name in self._written_blocks and not any(self._written_blocks[name].values())
               for name in blocks): return False

        # the members written may be ones that the driver stripped
        from tlang.runtime.graph_passes import usage_of
        used = usage_of(self).blocks.values()
        return any(is_written for ranges in used for *_, is_written in ranges)

    def _rects(
        self, bindings: dict[str, Any], viewport: Rect | None, scissor: Rect | None,
        area: Rect | None = None,
    ) -> tuple[Rect | None, Rect | None]:
        """The viewport and scissor. One that the shader declares as a name goes in `bindings`."""
        declared = self.resource_declarations
        if viewport is not None and 'viewport' in declared:
            bindings['viewport'], viewport = viewport, None
        if scissor is not None and 'scissor' in declared:
            bindings['scissor'], scissor = scissor, None

        if area is not None:
            if scissor is not None:
                raise self._error('takes scissor= or area=, its old name, and not both')
            warnings.warn("a draw's area= is called scissor=", DeprecationWarning, stacklevel=3)
            scissor = area
        return (None if viewport is None else checked_rect('viewport=', viewport),
                None if scissor is None else checked_rect('scissor=', scissor))

    def _prepared(self, bindings: dict[str, Any]) -> VertexArray:
        self._prepare(bindings)
        return self._empty

    def render(
        self, vao: VertexArray, mode: int | None = None, vertices: int = -1, first: int = 0,
        instances: int = -1, *, to: Any = None, clear: bool | Colour | None = None,
        viewport: Rect | None = None, scissor: Rect | None = None, barrier: bool | int = True,
        **bindings: Any,
    ) -> None:
        """Binds `bindings`, then runs `vao.render()`.

        With `to` it draws there as `rasterize()` does, with the program's shape, blending and depth
        test, and takes its `clear`, `viewport` and `scissor`. Without, GL's own state applies.
        """
        if to is None:
            if not (clear is viewport is scissor is None):
                bindings = _with_given(bindings, clear=clear, viewport=viewport, scissor=scissor)
            self._prepare(bindings)
            vao.render(mode, vertices, first, instances)
            if barrier: self._end(barrier)
            return

        self._check_vertex_array(vao)
        with self._drawing_vertices(bindings, to, clear, viewport, scissor):
            vao.mglo.render(self._mode(mode), vertices, first, instances)
        if barrier: self._end(barrier)

    def render_indirect(
        self, vao: VertexArray, buffer: Buffer, mode: int | None = None, count: int = -1,
        first: int = 0, *, to: Any = None, clear: bool | Colour | None = None,
        viewport: Rect | None = None, scissor: Rect | None = None, barrier: bool | int = True,
        **bindings: Any,
    ) -> None:
        """Like `render()`, with `vao.render_indirect()`."""
        if to is None:
            if not (clear is viewport is scissor is None):
                bindings = _with_given(bindings, clear=clear, viewport=viewport, scissor=scissor)
            self._prepare(bindings)
            if barrier: self._ctx.memory_barrier(COMMAND_BARRIER_BIT)
            vao.render_indirect(buffer, mode, count, first)
            if barrier: self._end(barrier)
            return

        self._check_vertex_array(vao)
        self._check_commands(buffer, count, first)
        if barrier: self._ctx.memory_barrier(COMMAND_BARRIER_BIT)
        with self._drawing_vertices(bindings, to, clear, viewport, scissor):
            vao.mglo.render_indirect(buffer.mglo, self._mode(mode), count, first)
        if barrier: self._end(barrier)

    def _drawing_vertices(
        self, bindings: dict[str, Any], to: Any, clear: bool | Colour | None,
        viewport: Rect | None, scissor: Rect | None,
    ) -> AbstractContextManager[None]:
        viewport, scissor = self._rects(bindings, viewport, scissor)
        self._prepare(bindings)
        clear = False if clear is None else clear
        return drawing(to, self._state, clear, scissor, self._ctx, viewport, self._name)

    def _mode(self, mode: int | None) -> int:
        return SHAPES[self._state.shape] if mode is None else mode

    def _check_vertex_array(self, vao: Any) -> None:
        if not isinstance(vao, VertexArray):
            raise self._error(f'renders a vertex array, not {vao!r:.60}')
        if is_released(vao): raise self._error('was given a vertex array that was released')
        if vao.program is self._mglo: return
        raise self._error("was given another program's vertex array: make it of this pipeline's "
                          "`mglo`, as in ctx.vertex_array(pipeline.mglo, ...)")

    def _check_commands(self, buffer: Any, count: int, first: int) -> None:
        if not hasattr(buffer, 'mglo'):
            raise self._error(f'takes a Buffer of commands, not {buffer!r:.60}')
        self._check_counts(buffer, 4 * COMMAND_UINTS * first, COMMAND_UINTS * max(count, 1))

    def transform(
        self, vao: VertexArray, buffer: Buffer, mode: int | None = None, vertices: int = -1,
        first: int = 0, instances: int = -1, buffer_offset: int = 0, *,
        barrier: bool | int = True, **bindings: Any,
    ) -> None:
        """Binds `bindings`, then runs `vao.transform()`, which draws nothing."""
        self._prepare(bindings)
        vao.transform(buffer, mode, vertices, first, instances, buffer_offset)
        if barrier: self._end(barrier)
