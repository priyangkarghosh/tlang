# -------------------------------------------------------------
# @file          arena.py
# @description   Arena: owns what is made inside it, to release it together.
# @license       MIT
# -------------------------------------------------------------

from typing import Any, Self

# those entered, the innermost last
_entered: list['Arena'] = []


class Arena:
    """Owns the textures, buffers and shaders made inside its `with`, and releases them together.

    An arena made inside another belongs to that one. An error inside releases what was made.

    Example:
        arena = Arena()
        with arena: light = Texture((width, height), 'rgba16f')

        arena.release()  # and it may be entered again
    """
    __slots__ = ('_owned',)

    def __init__(self) -> None:
        self._owned: list[Any] = []
        own(self)

    def __enter__(self) -> Self:
        _entered.append(self)
        return self

    def __exit__(self, error: type[BaseException] | None, *_: Any) -> None:
        _entered.pop()
        if error is not None: self.release()

    def release(self) -> None:
        """Releases what it owns, the newest first."""
        owned, self._owned = self._owned, []
        for made in reversed(owned): made.release()


def own(made: Any) -> None:
    """Gives something with a `release()` to the arena it was made in, if any."""
    if _entered: _entered[-1]._owned.append(made)


__all__ = ['Arena']
