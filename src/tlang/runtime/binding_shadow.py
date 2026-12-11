# -------------------------------------------------------------
# @file          binding_shadow.py
# @description   What tlang knows of GL's binding tables, which every program shares.
# @license       MIT
# -------------------------------------------------------------

from typing import Any

from _moderngl import InvalidObject

from tlang.errors import TlangError


class BindingTable:
    """One of GL's binding tables. Whatever writes to it calls `bump()`."""
    __slots__ = ('generation',)

    def __init__(self) -> None:
        self.generation = 0

    def bump(self) -> int:
        self.generation += 1
        return self.generation


# a table that hasn't moved since a program bound its resources still holds them
BUFFERS = BindingTable()
TEXTURES = BindingTable()
IMAGES = BindingTable()
COUNTERS = BindingTable()
UNIFORM_BLOCKS = BindingTable()
TABLES = BUFFERS, TEXTURES, IMAGES, COUNTERS, UNIFORM_BLOCKS


class BindingShadow:
    """What one context's shader-storage table holds. Stale once `gen` is behind `BUFFERS`."""
    __slots__ = ('slots', 'gen')

    def __init__(self) -> None:
        # binding index -> (raw buffer, offset, size)
        self.slots: dict[int, tuple[Any, int, int]] = {}
        self.gen: int = -1


_shadows: dict[int, BindingShadow] = {}

# moves when a TempHandle is freed, so kernels that hold some check them again
death_epoch = [0]


def shadow_for(ctx: Any) -> BindingShadow:
    shadow = _shadows.get(id(ctx))
    if shadow is None: shadow = _shadows[id(ctx)] = BindingShadow()
    return shadow


def forget_buffer(raw: Any) -> None:
    """Forgets a buffer that tlang is about to release."""
    dropped = False
    for shadow in _shadows.values():
        stale = [i for i, entry in shadow.slots.items() if entry[0] is raw]
        for i in stale: del shadow.slots[i]
        dropped = dropped or bool(stale)
    if dropped: BUFFERS.bump()


class Released:
    """Takes the place of what was released, so using it says so."""
    mglo = InvalidObject()

    def __init__(self, what: str) -> None:
        self._what = what

    def release(self) -> None: pass

    def __getattr__(self, name: str) -> Any:
        raise TlangError(f'{self._what} was released')


def is_released(raw: Any) -> bool:
    """Whether `raw` was released outside tlang."""
    if hasattr(raw, 'mglo'): return raw.mglo.__class__ is InvalidObject
    return getattr(raw, '_released', False)


def forget_all(ctx: Any = None) -> None:
    for key, shadow in _shadows.items():
        if ctx is None or key == id(ctx): shadow.slots.clear()
