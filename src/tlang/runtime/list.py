# -------------------------------------------------------------
# @file          list.py
# @description   List: the buffer of a `[list]`, which grows to hold the count its shaders wrote.
# @license       MIT
# -------------------------------------------------------------

import struct
from functools import cache
from typing import Any

import moderngl as mgl
from OpenGL import GL

from tlang.errors import TlangError
from tlang.runtime.binding_shadow import BUFFERS, shadow_for
from tlang.runtime.buffer import MOST_BYTES, Buffer
from tlang.runtime.buffer_layout import BufferLayout
from tlang.runtime.graph_ops import gl_function
from tlang.runtime.pinned_buffer import create_pinned_buffer
from tlang.shader_utils import LIST_COUNT

COUNT_BYTES = 4  # the uint count a [list] starts with
MOST_PENDING = 4  # copies of the count that the GPU may not have made yet
UPDATE_BARRIER = int(GL.GL_BUFFER_UPDATE_BARRIER_BIT)
_COMMANDS_COMPLETE = int(GL.GL_SYNC_GPU_COMMANDS_COMPLETE)
_EXPIRED, _FAILED = int(GL.GL_TIMEOUT_EXPIRED), int(GL.GL_WAIT_FAILED)
_ALL_BARRIERS = int(GL.GL_ALL_BARRIER_BITS)
_CLAMP = '''#version 430
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Counted { uint count; };
uniform uint room;
void main() { count = min(count, room); }
'''


def _is_list(layout: BufferLayout) -> bool:
    # a uint count, then items: what a [list] declares
    try: return layout.offset(LIST_COUNT) == 0 and layout.offset(layout.name) == layout.size(0)
    except (KeyError, TypeError): return False


@cache
def _clamp(ctx: mgl.Context) -> mgl.ComputeShader:
    # lowers a count to the items a list had room for
    return ctx.compute_shader(_CLAMP)


class _SharedFence:
    """One GL fence shared by every list a Graph launch copied together."""
    __slots__ = ('sync', 'ready', 'refs', 'polled_at')

    def __init__(self, sync: Any, refs: int) -> None:
        self.sync = sync
        self.ready = False
        self.refs = refs
        self.polled_at = -1


class _Counts:
    """Copies of a list's count, each read once the GPU has made it.

    Calls GL directly, as a graph's launch does.
    """

    def __init__(self, ctx) -> None:
        self._copies = create_pinned_buffer(ctx, COUNT_BYTES * MOST_PENDING, write=False)
        self._pending: list[tuple[int, Any]] = []  # slots and their fences, the oldest first
        self._free = list(range(MOST_PENDING))
        self._copy_fn = gl_function('glCopyNamedBufferSubData')
        self._fence_fn = gl_function('glFenceSync')
        self._wait_fn = gl_function('glClientWaitSync')
        self._delete_fn = gl_function('glDeleteSync')
        self._mv = self._copies.mapping if self._copies.is_pinned else None

    def copy(self, buffer: int) -> None:
        """Copies the count in `buffer`, unless the GPU is too far behind with the others."""
        if (slot := self.copy_only(buffer)) is not None:
            self._pending.append((slot, self._fence_fn(_COMMANDS_COMPLETE, 0)))

    def copy_only(self, buffer: int) -> int | None:
        """Copies the count into a free slot without issuing a fence, returning the slot."""
        if not self._free: return None
        slot = self._free.pop()
        self._copy_fn(buffer, self._copies.glo, 0, slot * COUNT_BYTES, COUNT_BYTES)
        return slot

    def attach(self, slot: int, fence: _SharedFence) -> None:
        self._pending.append((slot, fence))

    def largest(self, poll_id: int = -1) -> int | None:
        """The largest of the copies that the GPU has made since the last call, or None."""
        largest = None
        while self._pending:
            slot, fence = self._pending[0]
            if isinstance(fence, _SharedFence):
                if not fence.ready:
                    if poll_id >= 0 and fence.polled_at == poll_id: break
                    status = self._wait_fn(fence.sync, 0, 0)
                    if status == _FAILED:
                        raise TlangError("glClientWaitSync failed on a [list]'s count")
                    if status == _EXPIRED:
                        fence.polled_at = poll_id
                        break
                    fence.ready = True
                    self._delete_fn(fence.sync)
                    fence.sync = None
                fence.refs -= 1
            else:
                status = self._wait_fn(fence, 0, 0)
                if status == _FAILED: raise TlangError("glClientWaitSync failed on a [list]'s count")
                if status == _EXPIRED: break
                self._delete_fn(fence)

            self._pending.pop(0)
            self._free.append(slot)
            at = slot * COUNT_BYTES
            if self._mv is not None: count = struct.unpack_from('<I', self._mv, at)[0]
            else: count = int.from_bytes(self._copies.read(COUNT_BYTES, at, sync=False), 'little')
            largest = count if largest is None else max(largest, count)
        return largest

    def release(self) -> None:
        for _, fence in self._pending:
            if isinstance(fence, _SharedFence):
                fence.refs -= 1
                if fence.refs == 0 and fence.sync is not None:
                    self._delete_fn(fence.sync)
                    fence.sync = None
            else: self._delete_fn(fence)
        self._pending, self._free = [], []
        self._mv = None
        self._copies.release()


class List(Buffer):
    """The buffer of a `[list]`, with room for `capacity` items at first.

    A `Graph` that launches with it grows it, to hold the largest count that the GPU has finished
    writing since, and keeps what it held.

    Example:
        lights = List(shaders.layout('lights'), capacity=256)
        graph.bind(lights=lights)
    """

    def __init__(self, layout: BufferLayout, *, capacity: int) -> None:
        if not _is_list(layout):
            raise TlangError(f"'{layout.name}' is not a [list], so a List can't hold it")
        super().__init__(layout.size(capacity))
        self._layout = layout
        self._counts = _Counts(self._gl.ctx)

    @property
    def capacity(self) -> int:
        """How many items it has room for."""
        start = self._layout.size(0)
        return (self.size - start) // (self._layout.size(1) - start)

    def grow(self) -> bool:
        """Grows it to the count of an earlier call, and whether it had to. Never waits for the GPU.

        A `Graph` does this itself. Call it only for a list that kernels use outside a graph, once
        a frame after them.
        """
        gl_function('glMemoryBarrier')(UPDATE_BARRIER)
        self._copy_count()
        return self._grow()

    def _copy_count(self) -> None:
        # after a barrier for what shaders wrote
        self._counts.copy(self.glo)

    def _grow(self, poll_id: int = -1) -> bool:
        count = self._counts.largest(poll_id)
        if count is None or count <= self.capacity: return False

        name = self._layout.name
        if (size := self._layout.size(count)) > MOST_BYTES:
            raise TlangError(f"[list] '{name}' counted {count} items, more than a buffer holds. "
                             f"Reset {name}.count each frame, before the first pass adds to it")
        room = self.capacity
        gl_function('glMemoryBarrier')(_ALL_BARRIERS)
        self._resize(size, keep=True)
        # what was read as items stays so, until a shader sets the count again: the items past
        # the old room are zeros
        clamp = _clamp(self._gl.ctx)
        clamp['room'].value = room
        self._gl.bind_to_storage_buffer(0)
        clamp.run(1)
        shadow_for(self._gl.ctx).slots.pop(0, None)  # a kernel that had 0 binds it again
        BUFFERS.bump()
        gl_function('glMemoryBarrier')(_ALL_BARRIERS)
        return True

    def release(self) -> None:
        if hasattr(self, '_counts'): self._counts.release()
        super().release()

    def __repr__(self) -> str:
        return super().__repr__().replace('<Buffer', f"<List '{self._layout.name}'", 1)


__all__ = ['List']
