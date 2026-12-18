# -------------------------------------------------------------
# @file          struct_packer.py
# @description   StructPacker: writes an item of an `[extern] struct` into a buffer from its members
#                by name, with a function made once that calls a `struct.Struct`.
# @license       MIT
# -------------------------------------------------------------

import struct
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from tlang.compiler.std430 import Scalars
from tlang.errors import TlangError

_CODES = {np.dtype('f4'): 'f', np.dtype('f8'): 'd', np.dtype('i4'): 'i', np.dtype('u4'): 'I'}
# what a value that doesn't fit its member raises inside the call
_MISFITS = (struct.error, TypeError, ValueError, KeyError, IndexError, OverflowError)


def _format(values: Sequence[Scalars], size: int) -> str:
    """The `struct` format of the scalars in order, with 'x' for the padding."""
    runs: list[list] = []  # each a count and a code
    end = 0
    for at, scalar in (slot for value in values for slot in value.slots):
        if at > end: runs.append([at - end, 'x'])
        code = _CODES[scalar]
        if runs and runs[-1][1] == code: runs[-1][0] += 1
        else: runs.append([1, code])
        end = at + scalar.itemsize

    if size > end: runs.append([size - end, 'x'])
    return '<' + ''.join(f'{count}{code}' if count > 1 else code for count, code in runs)


def _free(name: str, taken: set[str]) -> str:
    """`name`, with underscores after it until it's not taken, which it then is."""
    while name in taken: name += '_'
    taken.add(name)
    return name


def _written(path: tuple[str | int, ...]) -> str:
    """A value's path as GLSL writes it, as in `many[1].b`."""
    return path[0] + ''.join(f'[{key}]' if isinstance(key, int) else f'.{key}' for key in path[1:])


def _kind(value: Scalars) -> str:
    return value.type_name + ''.join(f'[{size}]' for size in value.shape)


def _sequence(value: Scalars) -> bool:
    """Whether the value is given as a sequence of its scalars: all but a lone scalar are."""
    return bool(value.shape) or len(value.slots) > 1


class StructPacker:
    """Writes an item of an `[extern] struct` into a buffer, as std430 lays it out.

    `pack_into(buffer, offset, **members)` takes each member by name, in any order. A vector,
    matrix or array of them is a sequence of its scalars, a matrix's column by column. A struct is
    a mapping of its members, and an array of structs a sequence of them.

    Example:
        packer = shaders.packer('Cell')
        packer.pack_into(data, i * packer.size, interior=-1, start=0, held=Held.MEDIUM)
    """

    pack_into: Callable[..., None]
    size: int  # the bytes an item takes, padding and all

    def __init__(self, name: str, values: Sequence[Scalars], size: int) -> None:
        self.size = size
        self._name, self._values = name, tuple(values)
        self._pack = struct.Struct(_format(values, size))
        self.pack_into = self._compile()

    def _compile(self) -> Callable[..., None]:
        """A function of the members, by keyword alone, that calls the `Struct` with its scalars."""
        members = list(dict.fromkeys(value.path[0] for value in self._values))
        taken = set(members)
        buffer, offset, pack, explain, misfits = (
            _free(name, taken) for name in ('buffer', 'offset', 'pack', 'explain', 'misfits'))

        # a sequence is unpacked into locals, which checks its length and passes no tuple
        unpacks, arguments = [], []
        for value in self._values:
            reach = value.path[0] + ''.join(f'[{key!r}]' for key in value.path[1:])
            if not _sequence(value):
                arguments.append(reach)
                continue
            scalars = [_free(f's{len(arguments) + i}', taken) for i in range(len(value.slots))]
            unpacks.append(f'        {", ".join(scalars)}, = {reach}\n')
            arguments += scalars

        given = ', '.join(f'{member!r}: {member}' for member in members)
        source = (f'def pack_into({buffer}, {offset}, /, *, {", ".join(members)}):\n'
                  f'    try:\n'
                  f'{"".join(unpacks)}'
                  f'        {pack}({buffer}, {offset}, {", ".join(arguments)})\n'
                  f'    except {misfits}:\n'
                  f'        {explain}({{{given}}})\n'
                  f'        raise\n')

        scope = {pack: self._pack.pack_into, explain: self._explain, misfits: _MISFITS}
        exec(source, scope)
        function = scope['pack_into']
        function.__qualname__ = f'{self._name}.pack_into'
        return function

    def _explain(self, members: Mapping[str, Any]) -> None:
        """Raises with the member that doesn't fit. Returns if each does."""
        for value in self._values:
            given = members[value.path[0]]
            for depth, key in enumerate(value.path[1:], 1):
                try: given = given[key]
                except (KeyError, IndexError, TypeError):
                    has = f'item {key}' if isinstance(key, int) else f"member '{key}'"
                    raise TlangError(f"{self._name}.pack_into: '{_written(value.path[:depth])}' "
                                     f"has no {has}") from None

            where = f"{self._name}.pack_into: '{_written(value.path)}' ({_kind(value)})"
            many = _sequence(value)
            if many:
                try: given = tuple(given)
                except TypeError:
                    raise TlangError(f'{where} takes a sequence of {len(value.slots)} scalars, '
                                     f'not {given!r}') from None
                if len(given) != len(value.slots):
                    raise TlangError(f'{where} takes {len(value.slots)} scalars, not {len(given)}')

            codes = ''.join(_CODES[scalar] for _, scalar in value.slots)
            try: struct.pack('<' + codes, *(given if many else (given,)))
            except (struct.error, OverflowError) as e:
                raise TlangError(f'{where}: {e}') from None

    def __repr__(self) -> str:
        return f'StructPacker({self._name!r}, {self.size} bytes)'


__all__ = ['StructPacker']
