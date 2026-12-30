# -------------------------------------------------------------
# @file          binding_shadow.py
# @description   What tlang knows of GL's binding tables, which every program shares.
# @license       MIT
# -------------------------------------------------------------

from typing import Any, NoReturn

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

# moves when a texture, buffer or program is released, or a buffer gets another name or size
NAMES = BindingTable()


class BindingShadow:
    """What one context's binding tables hold. Stale once a table's gen moves ahead."""
    __slots__ = ('slots', 'gen', 'textures', 'tex_gen', 'images', 'img_gen')

    def __init__(self) -> None:
        # binding index -> (buffer, offset, size)
        self.slots: dict[int, tuple[Any, int, int]] = {}
        self.gen: int = -1
        # texture unit -> texture
        self.textures: dict[int, Any] = {}
        self.tex_gen: int = -1
        # image unit -> (texture, read, write, level, format)
        self.images: dict[int, tuple[Any, bool, bool, int, int]] = {}
        self.img_gen: int = -1


_shadows: dict[int, BindingShadow] = {}


def shadow_for(ctx: Any) -> BindingShadow:
    shadow = _shadows.get(id(ctx))
    if shadow is None: shadow = _shadows[id(ctx)] = BindingShadow()
    return shadow


def forget_buffer(buffer: Any) -> None:
    """Forgets a buffer that tlang is about to release."""
    NAMES.bump()
    dropped = False
    for shadow in _shadows.values():
        stale = [i for i, entry in shadow.slots.items() if entry[0] is buffer]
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

    def __iter__(self) -> NoReturn:
        raise TlangError(f'{self._what} was released')


_NO_MGLO = object()


def is_released(raw: Any) -> bool:
    """Whether `raw` was released outside tlang."""
    mglo = getattr(raw, 'mglo', _NO_MGLO)
    if mglo is not _NO_MGLO: return mglo.__class__ is InvalidObject
    return getattr(raw, '_released', False)


def forget_all(ctx: Any = None) -> None:
    """Has every program bind its resources again, as something else was bound."""
    for key, shadow in _shadows.items():
        if ctx is None or key == id(ctx):
            shadow.slots.clear()
            shadow.textures.clear()
            shadow.images.clear()
    for table in TABLES: table.bump()
