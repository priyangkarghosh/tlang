# -------------------------------------------------------------
# @file          late_copies.py
# @description   LateCopies: what a resource held some calls ago, read without waiting for the GPU.
# @license       MIT
# -------------------------------------------------------------

from collections.abc import Callable, Hashable
from typing import Any

import moderngl as mgl

from tlang.runtime.pinned_buffer import create_pinned_buffer

FRAMES_LATE = 2  # how far behind the CPU the GPU may be
MOST_PARTS = 32  # that a frame may read of one resource, as an unused one's copies are let go


class LateCopies:
    """Copies of parts of a resource, each read once the GPU has surely made it."""

    def __init__(self) -> None:
        # a part's copies, the oldest first. the part read longest ago is first
        self._parts: dict[Hashable, list[Any]] = {}

    def take(self, ctx: mgl.Context, part: Hashable, size: int,
             copy: Callable[[int], None]) -> bytes | None:
        """The part's bytes from `FRAMES_LATE` calls ago.

        `copy` has GL copy its `size` bytes into the buffer of the name it's given.
        """
        copies = self._parts.pop(part, [])
        full = len(copies) > FRAMES_LATE
        into = copies.pop(0) if full else create_pinned_buffer(ctx, size)
        copies.append(into)
        self._parts[part] = copies
        if len(self._parts) > MOST_PARTS: self._drop(next(iter(self._parts)))

        copy(into.glo)
        into.fence()
        return copies[0].read() if len(copies) > FRAMES_LATE else None

    def _drop(self, part: Hashable) -> None:
        for copy in self._parts.pop(part): copy.release()

    def release(self) -> None:
        for part in tuple(self._parts): self._drop(part)


__all__ = ['FRAMES_LATE', 'MOST_PARTS', 'LateCopies']
