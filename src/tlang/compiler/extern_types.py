# -------------------------------------------------------------
# @file          extern_types.py
# @description   `[extern] enum` and `[extern] struct`: what Python reads of them, as an `IntEnum`,
#                and a numpy dtype and a packer.
# @license       MIT
# -------------------------------------------------------------

import keyword
from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum
from functools import cache

import numpy as np
import regex as re

from tlang.compiler.enums import EnumDecl
from tlang.compiler.extern_structs import module_structs
from tlang.compiler.glsl_scan import mask
from tlang.compiler.rewrite import depth
from tlang.compiler.std430 import StructMember, has_dtype, struct_dtype, struct_scalars
from tlang.compiler.struct_packer import StructPacker
from tlang.errors import SourceLocation, TlangAttributeError, TlangError
from tlang.frontend.function_manager import TopLevelDecl
from tlang.frontend.interface_registry import ExternConst, InterfaceKind, parse_struct_at

Members = tuple[StructMember, ...]

_ARRAY = re.compile(r'\[([^\]]*)\]')
_INTEGER = re.compile(r'(?:0[xX]([0-9a-fA-F]+)|(0[0-7]*)|([1-9][0-9]*))[uU]?')
_CONST = re.compile(r'\bconst\s+u?int\s+([A-Za-z_]\w*)\s*=\s*([^;,]*?)\s*;')


@dataclass(frozen=True)
class ExternEnum:
    """An `[extern] enum`: each value's name and number."""
    name: str
    underlying: str  # 'int' or 'uint'
    values: tuple[tuple[str, int], ...]
    module: str
    line: int


@dataclass(frozen=True)
class ExternStruct:
    """An `[extern] struct`: its members, and those of the structs among them."""
    name: str
    members: Members
    nested: tuple[tuple[str, Members], ...]  # by the struct's name
    module: str
    line: int


def definition(decl: ExternEnum | ExternStruct | ExternConst) -> tuple:
    """What two declarations of one name must share to be the same."""
    if isinstance(decl, ExternEnum): return decl.underlying, decl.values
    if isinstance(decl, ExternStruct): return decl.members, decl.nested
    return decl.type_name, decl.value


def _integer(text: str) -> int | None:
    if not (literal := _INTEGER.fullmatch(text.strip())): return None
    hexadecimal, octal, decimal = literal.groups()
    return int(hexadecimal, 16) if hexadecimal else int(octal, 8) if octal else int(decimal)


def extern_enums(
    enums: Iterable[EnumDecl], marked: Iterable[TopLevelDecl],
) -> dict[str, ExternEnum]:
    """The enums after an `[extern]`. Raises if Python can't tell the number of a value."""
    wanted = {decl.name for decl in marked if decl.kind == 'enum'}
    found: dict[str, ExternEnum] = {}
    for enum in enums:
        if enum.name not in wanted: continue
        for value, number in zip(enum.values, enum.numbers):
            if number is not None: continue
            raise TlangAttributeError(
                f"[extern] enum '{enum.name}': Python can't tell the number of "
                f"'{enum.name}.{value}'. Make it a number, or an earlier value of its own",
                enum.location)
        values = tuple(zip(enum.values, enum.numbers))
        found[enum.name] = ExternEnum(enum.name, enum.underlying, values, enum.module, enum.line)
    return found


class _Structs:
    """Reads the structs of a module's text, with its includes', for std430 to lay out."""

    def __init__(self, text: str, module: str) -> None:
        self._text, self._module = text, module
        self._starts = {name: struct.offset for name, struct in module_structs(text).items()}

        # the module-scope int constants that are numbers, which may size an array
        masked = mask(text)
        found = ((m.group(1), _integer(m.group(2))) for m in _CONST.finditer(masked)
                 if not depth(masked, m.start()))
        self._constants = {name: number for name, number in found if number is not None}

    def read(self, decl: TopLevelDecl) -> ExternStruct:
        location = SourceLocation(self._module, decl.line)
        found: dict[str, Members] = {}
        self._struct(decl.name, decl.name, found, location)
        nested = tuple(sorted(item for item in found.items() if item[0] != decl.name))
        return ExternStruct(decl.name, found[decl.name], nested, self._module, decl.line)

    def _struct(
        self, name: str, extern: str, found: dict[str, Members], location: SourceLocation,
    ) -> None:
        """Reads `name` into `found`, with the structs among its members."""
        if name in found: return
        start = self._starts[name]
        try: parsed, _ = parse_struct_at(self._text, start, self._module, InterfaceKind.EXTERN)
        except TlangError as e:
            raise type(e)(f"[extern] struct '{extern}': {e.message}", location) from None

        members: list[StructMember] = []
        for member in parsed.members:
            type_name = member.type_name
            written = f"[extern] struct '{extern}': '{type_name} {member.name}{member.array}'"
            sizes = _ARRAY.findall(member.array)
            shape = tuple(self._size(size, written, location) for size in sizes)
            if type_name in self._starts: self._struct(type_name, extern, found, location)
            elif not has_dtype(type_name):
                raise TlangAttributeError(f"{written}: numpy has no type for a '{type_name}'",
                                          location)
            members.append(StructMember(type_name, member.name, shape))
        found[name] = tuple(members)

    def _size(self, text: str, written: str, location: SourceLocation) -> int:
        size = _integer(text)
        if size is None: size = self._constants.get(text.strip())
        if size is None:
            raise TlangAttributeError(
                f"{written}: Python can't tell the size [{text.strip()}]. Make it a number, a "
                f"{{{{ }}}} value or a const int that is a number", location)
        return size


def extern_structs(
    text: str, marked: Iterable[TopLevelDecl], module: str,
) -> dict[str, ExternStruct]:
    """The structs after an `[extern]`, from the text of their module and its includes."""
    wanted = [decl for decl in marked if decl.kind == 'struct']
    if not wanted: return {}
    structs = _Structs(text, module)
    return {decl.name: structs.read(decl) for decl in wanted}


@cache
def _int_enum(name: str, values: tuple[tuple[str, int], ...]) -> type[IntEnum]:
    return IntEnum(name, values)


def int_enum(decl: ExternEnum) -> type[IntEnum]:
    """The enum as Python's. Declarations that are the same give one class."""
    return _int_enum(decl.name, decl.values)


@cache
def extern_dtype(decl: ExternStruct) -> np.dtype:
    """The struct's numpy dtype, as std430 lays out an item of an array in a buffer."""
    return struct_dtype(decl.name, {decl.name: decl.members, **dict(decl.nested)})


@cache
def extern_packer(decl: ExternStruct) -> StructPacker:
    """The struct's packer, which writes an item as `extern_dtype` lays it out."""
    for member in decl.members:
        if not keyword.iskeyword(member.name): continue
        raise TlangAttributeError(f"[extern] struct '{decl.name}': a packer takes '{member.name}' "
                                  f"by name, which Python can't, as it's a keyword. Rename it",
                                  SourceLocation(decl.module, decl.line))
    values = struct_scalars(decl.name, {decl.name: decl.members, **dict(decl.nested)})
    return StructPacker(decl.name, values, extern_dtype(decl).itemsize)
