# -------------------------------------------------------------
# @file          double.py
# @description   Double: two of a texture or buffer, which take turns.
# @license       MIT
# -------------------------------------------------------------

from collections.abc import Callable, Iterator


class Double[T]:
    """Two of a texture or buffer: the newest, and the one before it.

    Example:
        light = Double(lambda: ctx.texture(size, 4, dtype='f2'))

        light.swap()
        blur.dispatch_for(w, h, _in=light.last, _out=light.now)

    Bound as it is, a kernel that reads and writes one texture reads `last` and writes `now`.
    """
    __slots__ = ('now', 'last')

    def __init__(self, make: Callable[[], T]) -> None:
        """Calls `make` for each."""
        self.now, self.last = make(), make()

    def swap(self) -> None:
        self.now, self.last = self.last, self.now

    def __iter__(self) -> Iterator[T]:
        yield self.now
        yield self.last


__all__ = ['Double']
