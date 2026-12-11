# -------------------------------------------------------------
# @file          buffer.py
# @description   Buffer: GPU memory that can grow, and be read without waiting for the GPU.
# @license       MIT
# -------------------------------------------------------------

from typing import Any

import moderngl as mgl
from OpenGL import GL

from tlang.runtime import gl_raw
from tlang.runtime.binding_shadow import COUNTERS, UNIFORM_BLOCKS, forget_buffer
from tlang.runtime.pinned_buffer import create_pinned_buffer

FRAMES_LATE = 2  # how far behind the CPU the GPU may be


class Buffer:
    """GPU memory, of so many bytes or holding `contents`.

    Example:
        particles = Buffer(shaders.layout('particles').size(n))
        shaders.physics.step.dispatch_for(n, particles=particles)
    """

    def __init__(self, contents: Any) -> None:
        ctx = mgl.get_context()
        if isinstance(contents, int):
            self._gl = ctx.buffer(reserve=contents)
            self.clear()
        else: self._gl = ctx.buffer(contents)
        self._copies = _LateCopies()

    @property
    def gl(self) -> mgl.Buffer:
        """The moderngl buffer, which is another after `fit()`."""
        return self._gl

    @property
    def mglo(self) -> Any: return self._gl.mglo

    @property
    def glo(self) -> int: return self._gl.glo

    @property
    def size(self) -> int: return self._gl.size

    def fit(self, size: int) -> bool:
        """Grows it to hold `size` bytes, and whether it had to. What it held is lost."""
        if size <= self.size: return False
        forget_buffer(self)
        for table in (COUNTERS, UNIFORM_BLOCKS): table.bump()
        self._gl.release()
        self._gl = mgl.get_context().buffer(reserve=1 << (size - 1).bit_length())
        self.clear()
        return True

    def write(self, data: Any, offset: int = 0) -> None:
        self._written().write(data, offset)

    def read(self, size: int = -1, offset: int = 0) -> bytes:
        """Its bytes, once the GPU has finished with it."""
        return self._written().read(size, offset)

    def read_late(self, size: int = -1, offset: int = 0) -> bytes | None:
        """Its bytes from 2 calls ago, or None on the first 2. Doesn't wait for the GPU.

        Call it once a frame, with the same `size`.
        """
        return self._copies.take(self._written(), self.size - offset if size < 0 else size, offset)

    def clear(self) -> None:
        """Fills it with zeros."""
        gl_raw.call(GL.glClearNamedBufferData, self._written().glo, GL.GL_R8UI, GL.GL_RED_INTEGER,
                    GL.GL_UNSIGNED_BYTE, None)

    def release(self) -> None:
        forget_buffer(self)
        self._copies.release()
        self._gl.release()

    def _written(self) -> mgl.Buffer:
        # with what shaders wrote in it
        self._gl.ctx.memory_barrier(mgl.BUFFER_UPDATE_BARRIER_BIT)
        return self._gl

    # what binds one calls these
    def bind_to_storage_buffer(self, binding: int, offset: int = 0, size: int = -1) -> None:
        self._gl.bind_to_storage_buffer(binding, offset=offset, size=size)

    def bind_to_uniform_block(self, binding: int, offset: int = 0, size: int = -1) -> None:
        self._gl.bind_to_uniform_block(binding, offset=offset, size=size)

    def __repr__(self) -> str: return f'<Buffer of {self.size} bytes>'


class _LateCopies:
    """Copies of a buffer, each read once the GPU has surely made it."""

    def __init__(self) -> None:
        self._copies: list[Any] = []  # the oldest first

    def take(self, buffer: mgl.Buffer, size: int, offset: int) -> bytes | None:
        """Copies these bytes, and returns those copied `FRAMES_LATE` calls ago."""
        if self._copies and self._copies[0].size != size: self.release()
        full = len(self._copies) > FRAMES_LATE
        copy = self._copies.pop(0) if full else create_pinned_buffer(buffer.ctx, size)
        self._copies.append(copy)

        gl_raw.call(GL.glCopyNamedBufferSubData, buffer.glo, copy.glo, offset, 0, size)
        copy.fence()
        return self._copies[0].read() if len(self._copies) > FRAMES_LATE else None

    def release(self) -> None:
        for copy in self._copies: copy.release()
        self._copies = []


__all__ = ['Buffer']
