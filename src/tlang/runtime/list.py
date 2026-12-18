# -------------------------------------------------------------
# @file          list.py
# @description   List: the buffer of a `[list]`, which grows to hold the count its shaders wrote.
# @license       MIT
# -------------------------------------------------------------

from typing import Any

import moderngl as mgl
from OpenGL import GL

from tlang.errors import TlangError
from tlang.runtime import gl_raw
from tlang.runtime.buffer import Buffer
from tlang.runtime.buffer_layout import BufferLayout
from tlang.runtime.pinned_buffer import create_pinned_buffer

COUNT_BYTES = 4  # the uint count a [list] starts with
MOST_PENDING = 4  # copies of the count that the GPU may not have made yet


class List(Buffer):
    """The buffer of a `[list]`, with room for `room` items at first.

    A `Graph` that holds it grows it when it launches, to hold the newest count that the GPU has
    finished writing. What it held is then lost, so shaders write it each frame.

    Example:
        lights = List(shaders.layout('lights'), 256)
        graph.bind(lights=lights)
    """

    def __init__(self, layout: BufferLayout, room: int) -> None:
        if not _is_list(layout):
            raise TlangError(f"'{layout.name}' is not a [list], so a List can't hold it")
        super().__init__(layout.size(room))
        self._layout = layout
        self._counts = _LateCounts()

    @property
    def capacity(self) -> int:
        """How many items it has room for."""
        start = self._layout.size(0)
        return (self.size - start) // (self._layout.size(1) - start)

    def grow(self) -> bool:
        """Grows it to the newest count the GPU has finished writing, and whether it had to.

        Doesn't wait for the GPU. A `Graph` calls it at each launch, so call it yourself only
        where a kernel dispatches with the list outside a graph.
        """
        count = self._counts.take(self._written())
        return count is not None and self.fit(self._layout.size(count))

    def release(self) -> None:
        self._counts.release()
        super().release()

    def __repr__(self) -> str:
        return super().__repr__().replace('<Buffer', f"<List '{self._layout.name}'", 1)


def _is_list(layout: BufferLayout) -> bool:
    # a uint count, then items: what a [list] declares
    try: return layout.offset('count') == 0 and layout.offset(layout.name) == layout.size(0)
    except (KeyError, TypeError): return False


class _LateCounts:
    """Copies of a list's count, each read once the GPU has made it."""

    def __init__(self) -> None:
        self._pending: list[Any] = []  # the oldest first
        self._free: list[Any] = []

    def take(self, buffer: mgl.Buffer) -> int | None:
        """Copies the count, and returns the newest copy the GPU has made since the last call."""
        count = None
        while self._pending and self._pending[0]._done():
            copy = self._pending.pop(0)
            count = int.from_bytes(copy.read(COUNT_BYTES, sync=False), 'little')
            self._free.append(copy)

        # a GPU this far behind is not given more to copy
        if len(self._pending) < MOST_PENDING:
            copy = self._free.pop() if self._free else create_pinned_buffer(buffer.ctx, COUNT_BYTES)
            gl_raw.call(GL.glCopyNamedBufferSubData, buffer.glo, copy.glo, 0, 0, COUNT_BYTES)
            copy.fence()
            self._pending.append(copy)
        return count

    def release(self) -> None:
        for copy in self._pending + self._free: copy.release()
        self._pending, self._free = [], []


__all__ = ['List']
