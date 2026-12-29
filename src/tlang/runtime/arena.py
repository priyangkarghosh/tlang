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

    def __exit__(self, _: Any, error: BaseException | None, __: Any) -> None:
        _entered.pop()
        if error is None: return
        try: self.release()
        except Exception as e: error.add_note(f'releasing what was made inside failed too: {e!r}')

    def release(self) -> None:
        """Releases what it owns, the newest first, and then raises what went wrong."""
        owned, self._owned = self._owned, []
        failed: list[Exception] = []
        for made in reversed(owned):
            try: made.release()
            except Exception as e: failed.append(e)

        if len(failed) == 1: raise failed[0]
        if failed: raise ExceptionGroup("an arena couldn't release all that it owns", failed)


def own(made: Any) -> None:
    """Gives something with a `release()` to the arena it was made in, if any."""
    if _entered: _entered[-1]._owned.append(made)


__all__ = ['Arena']
