# -------------------------------------------------------------
# @file          buffer.py
# @description   Buffer: GPU memory that can grow, and be read without waiting for the GPU.
# @license       MIT
# -------------------------------------------------------------

from typing import Any

import moderngl as mgl
import numpy as np
from OpenGL import GL

from tlang.errors import TlangError
from tlang.runtime import gl_raw
from tlang.runtime.arena import own
from tlang.runtime.binding_shadow import (
    COUNTERS, UNIFORM_BLOCKS, Released, forget_buffer, is_released,
)
from tlang.runtime.graph_ops import gl_function
from tlang.runtime.pinned_buffer import create_pinned_buffer

FRAMES_LATE = 2  # how far behind the CPU the GPU may be
MOST_BYTES = 2 ** 31 - 1  # that moderngl gives a buffer


class Buffer:
    """GPU memory, of so many bytes or holding `contents`.

    Example:
        particles = Buffer(shaders.layout('particles').size(n))
        shaders.physics.step.dispatch_for(n, particles=particles)
    """

    def __init__(self, contents: Any) -> None:
        ctx = mgl.get_context()
        if isinstance(contents, (int, np.integer)):
            self._gl = ctx.buffer(reserve=_checked(contents))
            self.clear()
        else:
            if isinstance(contents, np.ndarray): contents = np.ascontiguousarray(contents)
            _checked(memoryview(contents).nbytes)
            self._gl = ctx.buffer(contents)
        self._copies = _LateCopies()
        own(self)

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
        self._resize(size, keep=False)
        return True

    def _resize(self, size: int, *, keep: bool) -> None:
        # to a power of two, zeros past what it keeps
        size = min(1 << (_checked(size) - 1).bit_length(), MOST_BYTES)
        old = self._gl
        self._forget()
        self._gl = old.ctx.buffer(reserve=size)
        self.clear()
        if keep: gl_raw.call(GL.glCopyNamedBufferSubData, old.glo, self._gl.glo, 0, 0, old.size)
        old.release()

    def _forget(self) -> None:
        # whatever it's bound to binds it again
        forget_buffer(self)
        for table in (COUNTERS, UNIFORM_BLOCKS): table.bump()

    def write(self, data: Any, offset: int = 0) -> None:
        if isinstance(data, np.ndarray): data = np.ascontiguousarray(data)
        self._within(memoryview(data).nbytes, offset)
        self._written().write(data, offset)

    def read(self, size: int = -1, offset: int = 0) -> bytes:
        """Its bytes, once the GPU has finished with it."""
        size = self._within(size, offset)
        return self._written().read(size, offset) if size else b''

    def read_late(self, size: int = -1, offset: int = 0) -> bytes | None:
        """Its bytes from 2 calls ago, or None on the first 2. Doesn't wait for the GPU.

        Call it once a frame, with the same `size`.
        """
        return self._copies.take(self._written(), self._within(size, offset), offset)

    def _within(self, size: int, offset: int) -> int:
        # `size`, or the rest of it
        taken = self.size - offset if size < 0 else size
        if offset < 0 or taken < 0 or offset + taken > self.size:
            raise TlangError(f'{self} has no {taken} bytes at {offset}')
        return taken

    def clear(self) -> None:
        """Fills it with zeros."""
        # on the GPU, unlike moderngl's. wide texels are the fastest, and must fill it exactly
        if self.size % 16 == 0: texel = GL.GL_RGBA32UI, GL.GL_RGBA_INTEGER, GL.GL_UNSIGNED_INT
        else: texel = GL.GL_R8UI, GL.GL_RED_INTEGER, GL.GL_UNSIGNED_BYTE
        gl_raw.call(GL.glClearNamedBufferData, self._written().glo, *texel, None)

    def release(self) -> None:
        if is_released(self): return
        self._forget()
        self._copies.release()
        self._gl.release()
        self._gl = Released(f'the {type(self).__name__}')

    def _written(self) -> mgl.Buffer:
        # with what shaders wrote in it
        self._gl.ctx.memory_barrier(mgl.BUFFER_UPDATE_BARRIER_BIT)
        return self._gl

    # what binds one calls these
    def bind_to_storage_buffer(self, binding: int, offset: int = 0, size: int = -1) -> None:
        self._gl.bind_to_storage_buffer(binding, offset=offset, size=size)

    def bind_to_uniform_block(self, binding: int, offset: int = 0, size: int = -1) -> None:
        self._gl.bind_to_uniform_block(binding, offset=offset, size=size)

    def __repr__(self) -> str:
        return '<Buffer, released>' if is_released(self) else f'<Buffer of {self.size} bytes>'


def _checked(size: Any) -> int:
    if not 1 <= size <= MOST_BYTES:
        raise TlangError(f'a Buffer is 1 to {MOST_BYTES} bytes, not {size}')
    return int(size)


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

        gl_function('glCopyNamedBufferSubData')(buffer.glo, copy.glo, offset, 0, size)
        copy.fence()
        return self._copies[0].read() if len(self._copies) > FRAMES_LATE else None

    def release(self) -> None:
        for copy in self._copies: copy.release()
        self._copies = []


__all__ = ['Buffer']
