# -------------------------------------------------------------
# @file          enums.py
# @description   `enum Name { A, B = 4 };`: each value becomes a GLSL constant, `Name.A` names it,
#                and `Name` as a type is its underlying type, `int` or `uint`.
# @license       MIT
# -------------------------------------------------------------

import difflib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

import regex as re

from tlang.compiler.extern_structs import module_structs
from tlang.compiler.glsl_scan import DEFINE, mask, redeclared, splice
from tlang.compiler.rewrite import (
    Lines, Locate, depth, driver_code, listed, lower_function, lower_lines,
)
from tlang.errors import SourceLocation, TlangAttributeError, TlangSyntaxError
from tlang.frontend.function_manager import FunctionDef, FunctionList
from tlang.frontend.interface_registry import InterfaceKind, InterfaceTable
from tlang.shader_source_line import ShaderSourceLine
from tlang.shader_utils import (
    GLSL_FUNCTIONS, mask_comments_and_strings, match_brace, split_top_level,
)

Edit = tuple[int, int, str]
# a value's name, the text after its '=', where it starts, and where it ends with its comma
Item = tuple[str, str | None, int, int]

_RANGES = {'int': range(-2**31, 2**31), 'uint': range(2**32)}

_KEYWORD = re.compile(r'\benum\b')
_SCOPED = re.compile(r'enum\s+(class|struct)\b')
_HEADER = re.compile(r'enum\s+([A-Za-z_]\w*)\s*(?::\s*(\w*)\s*)?\{')
_TAIL = re.compile(r'\s*;')
_DIRECTIVE = re.compile(r'^[ \t]*#[ \t]*\w*', re.MULTILINE)
_VALUE = re.compile(r'\s*([A-Za-z_]\w*)\s*(?:=(.*))?', re.DOTALL)
_INTEGER = re.compile(r'([-+]?)\s*(?:0[xX]([0-9a-fA-F]+)|(0[0-7]*)|([1-9][0-9]*))[uU]?')
# a name, and the name after its dot. One that is itself after a dot is a member
_REFERENCE = re.compile(r'(?<!\.\s*)\b([A-Za-z_]\w*)(?:\s*\.\s*([A-Za-z_]\w*))?')
_MEMBER = re.compile(r'\s*\.\s*([A-Za-z_]\w*)')
_IF = re.compile(r'^[ \t]*#[ \t]*(?:el)?if\b[^\n]*', re.MULTILINE)
# what follows a named argument's name, or a variable's
_ASSIGNED = re.compile(r'\s*=(?!=)')

# what GLSL names itself, whose every use the rewrite would change
_GLSL_TYPE = re.compile(
    r'void|bool|u?int|float|double|atomic_uint|[biud]?vec[234]|d?mat[234](?:x[234])?'
    r'|[iu]?(?:sampler|image|texture)(?:[123]D|Cube|2DRect|Buffer)(?:MS)?(?:Array)?(?:Shadow)?'
    r'|u?int(?:8|16|32|64)_t|float(?:16|32|64)_t|[iu](?:8|16|32|64)vec[234]|f(?:16|32|64)vec[234]'
)
_GLSL_KEYWORDS = frozenset('''
    attribute const uniform varying buffer shared coherent volatile restrict readonly writeonly
    layout centroid flat smooth noperspective patch sample invariant precise subroutine in out inout
    lowp mediump highp precision break continue do for while switch case default if else discard
    return struct true false enum
'''.split())
_FUNCTIONS = GLSL_FUNCTIONS | {'main', 'printf'}


@dataclass(frozen=True)
class EnumDecl:
    """An enum of a module: its values in order, and the GLSL type they are."""
    name: str
    underlying: str  # 'int' or 'uint'
    values: tuple[str, ...]
    module: str
    line: int
    numbers: tuple[int | None, ...] = ()  # each value's, where Python can tell it

    @property
    def location(self) -> SourceLocation:
        return SourceLocation(self.module, self.line)

    def constant(self, value: str) -> str:
        """The GLSL constant of a value."""
        return f'tlang_{self.name}_{value}'


def _reserved(name: str) -> str | None:
    """What of GLSL's `name` is, if it is GLSL's."""
    if name in _GLSL_KEYWORDS: return 'a keyword'
    if _GLSL_TYPE.fullmatch(name): return 'a type'
    if name in _FUNCTIONS: return 'a function'
    if name.startswith('gl_'): return 'a variable'
    return None


def _unknown_value(enum: EnumDecl, value: str, location: SourceLocation) -> TlangAttributeError:
    named = f"'{enum.name}.{value}': enum '{enum.name}'"
    if not enum.values: return TlangAttributeError(f'{named} has no values', location)
    close = difflib.get_close_matches(value, enum.values, n=1)
    hint = f" Did you mean '{enum.name}.{close[0]}'?" if close else ''
    return TlangAttributeError(
        f"{named} has no value '{value}'. Its values are {listed(enum.values)}.{hint}", location)


class _Declaration:
    """Reads one enum's declaration, and writes its values as constants."""

    def __init__(self, lines: Lines, masked: str, code: str, start: int) -> None:
        """`masked` has no comments, strings and directives, and `code` no comments and strings."""
        self._lines, self._masked, self._code = lines, masked, code
        self._start, self._location = start, lines.location(start)

    def read(self) -> tuple[EnumDecl, list[Edit], int]:
        """The enum, the edits that make it constants, and where its declaration ends."""
        masked, at = self._masked, self._start
        if depth(masked, at):
            raise self._error('an enum is declared at module scope, outside every struct and block')
        if scoped := _SCOPED.match(masked, at):
            raise self._error(f"write 'enum Name {{ ... }};', without '{scoped.group(1)}': an "
                              f"enum's values are always named through it, as in 'Name.VALUE'")
        if not (header := _HEADER.match(masked, at)):
            found = ' '.join(masked[at:].split('\n')[0].split())
            raise self._error(f"expected 'enum Name {{ A, B }};' or 'enum Name : uint {{ A, B }};',"
                              f" found '{found}'")

        name, underlying = header.group(1), header.group(2)
        if underlying is not None and underlying not in _RANGES:
            raise self._error(f"enum '{name}' : {underlying or '...'}: an enum's type is int, the "
                              f"default, or uint")
        if what := _reserved(name):
            raise self._error(f"enum '{name}': GLSL has {what} of that name, so rename the enum")
        if '__' in f'tlang_{name}_':
            raise self._error(f"enum '{name}': its constants are named tlang_{name}_VALUE, and "
                              f"GLSL keeps names with '__', so an enum's name can't start or end "
                              f"with '_'")

        open_brace = header.end() - 1
        if (close := match_brace(masked, open_brace)) is None:
            raise self._error(f"enum '{name}': its '{{' never closes")
        if not (tail := _TAIL.match(masked, close + 1)):
            end = self._lines.location(close)
            raise TlangSyntaxError(f"enum '{name}': expected ';' after its '}}'", end)
        if directive := _DIRECTIVE.search(self._code, open_brace + 1, close):
            raise self._error(f"enum '{name}': '{directive.group().strip()}' can't be inside it")

        items = self._items(name, open_brace + 1, close)
        values, where = tuple(item[0] for item in items), self._location
        enum = EnumDecl(name, underlying or 'int', values, where.module or '', where.line or 0)
        constants, numbers = self._values(enum, items)
        edits = [(at, open_brace + 1, ''), *constants, (close, tail.end(), '')]
        return replace(enum, numbers=numbers), edits, tail.end()

    def _error(self, message: str) -> TlangSyntaxError:
        return TlangSyntaxError(message, self._location)

    def _items(self, enum: str, body_start: int, close: int) -> list[Item]:
        parts = split_top_level(self._masked[body_start:close], ',')
        if len(parts) > 1 and not parts[-1].strip(): parts.pop()  # a trailing comma
        if len(parts) == 1 and not parts[0].strip(): return []

        items: list[Item] = []
        seen: dict[str, SourceLocation] = {}
        pos = body_start
        for part in parts:
            begins, pos = pos, pos + len(part) + 1
            value = _VALUE.fullmatch(part)
            if value is None or value.group(2) is not None and not value.group(2).strip():
                at = self._lines.location(begins + len(part) - len(part.lstrip()))
                raise TlangSyntaxError(f"enum '{enum}': expected a value, as 'A' or 'A = 4', found "
                                       f"'{' '.join(part.split())}'", at)

            name, start = value.group(1), begins + value.start(1)
            at = self._lines.location(start)
            if (first := seen.setdefault(name, at)) is not at:
                twice = f"enum '{enum}' has '{name}' twice: at {first} and at {at}"
                raise TlangAttributeError(twice, at)
            if '__' in f'tlang_{enum}_{name}':
                raise TlangSyntaxError(f"enum '{enum}': its constant for '{name}' is "
                                       f"tlang_{enum}_{name}, and GLSL keeps names with '__', so a "
                                       f"value's name can't start with '_'", at)
            # with its comma, if it has one
            stops = begins + len(part)
            items.append((name, value.group(2), start, stops + 1 if stops < close else
                          begins + len(part.rstrip())))
        return items

    def _values(
        self, enum: EnumDecl, items: list[Item],
    ) -> tuple[list[Edit], tuple[int | None, ...]]:
        """The edits that make each value a constant, and the number of each that can be told."""
        suffix = 'u' if enum.underlying == 'uint' else ''
        known: dict[str, int | None] = {}  # each value's number, where it can be told
        edits: list[Edit] = []
        previous = None
        for name, given, start, end in items:
            location = self._lines.location(start)
            if given is not None:
                number, glsl = _evaluate(enum, ' '.join(given.split()), known, location)
            elif previous is None:
                number, glsl = 0, ''
            else:
                number = None if known[previous] is None else known[previous] + 1
                glsl = f'{enum.constant(previous)} + 1{suffix}'

            if number is not None:
                if number not in _RANGES[enum.underlying]:
                    raise TlangAttributeError(f"enum '{enum.name}': '{name}' is {number}, which "
                                              f"{enum.underlying} can't hold", location)
                glsl = f'{number}{suffix}'
            known[name], previous = number, name
            edits.append((start, end, f'const {enum.underlying} {enum.constant(name)} = {glsl};'))
        return edits, tuple(known.values())


def _evaluate(
    enum: EnumDecl, text: str, known: Mapping[str, int | None], location: SourceLocation,
) -> tuple[int | None, str]:
    """A value given after '=': its number, if it can be told, and its GLSL."""
    if literal := _INTEGER.fullmatch(text):
        sign, hexadecimal, octal, decimal = literal.groups()
        number = int(hexadecimal, 16) if hexadecimal else int(octal, 8) if octal else int(decimal)
        return -number if sign == '-' else number, text

    # the enum's own values, alone or through its name. The driver works out the rest
    def own(m: re.Match) -> str:
        first, second = m.groups()
        if second is None: return enum.constant(first) if first in known else m.group()
        if first != enum.name: return m.group()
        if second in known: return enum.constant(second)
        if second in enum.values:
            early = f"'{enum.name}.{second}' is used before it is declared"
            raise TlangAttributeError(early, location)
        raise _unknown_value(enum, second, location)

    glsl = _REFERENCE.sub(own, text)
    if (single := _REFERENCE.fullmatch(text)) and glsl != text:
        return known[single.group(2) or single.group(1)], glsl
    return None, glsl


def declare_enums(lines: dict[int, ShaderSourceLine]) -> tuple[EnumDecl, ...]:
    """The enums of a module's text, whose declarations become the constants of their values."""
    text = Lines(lines)
    masked = mask(text.text)
    if not _KEYWORD.search(masked): return ()

    enums: list[EnumDecl] = []
    edits: list[Edit] = []
    code, end = mask_comments_and_strings(text.text), 0
    for m in _KEYWORD.finditer(masked):
        if m.start() < end: continue  # in the last one's values, which raise if it is one
        enum, found, end = _Declaration(text, masked, code, m.start()).read()
        enums.append(enum)
        edits += found

    text.write(splice(text.text, edits))
    return tuple(enums)


def declared_names(
    module: str, lines: dict[int, ShaderSourceLine], funcs: FunctionList,
    interfaces: InterfaceTable,
) -> dict[str, tuple[str, SourceLocation]]:
    """What else a module declares, by name: what it is, and where."""
    names: dict[str, tuple[str, SourceLocation]] = {}
    text = Lines(lines)
    for found in (text, *(Lines(f.line_body) for f in funcs.items)):
        for m in DEFINE.finditer(mask_comments_and_strings(found.text)):
            names.setdefault(m.group(1), ('macro', found.location(m.start())))

    for func in funcs.items:
        names.setdefault(func.name, ('function', SourceLocation(func.module, func.line_start)))
    for name, struct in module_structs(text.text).items():
        names.setdefault(name, ('struct', text.location(struct.offset)))
    for decl in interfaces:
        if decl.kind is not InterfaceKind.EXTERN:
            names.setdefault(decl.name, (f'[{decl.kind.value}] declaration', decl.location))
    for decl in funcs.decls:
        what = 'const' if decl.kind == 'const' else f'{decl.kind} block'
        names.setdefault(decl.name, (what, SourceLocation(module, decl.line)))
    return names


class EnumScope:
    """The enums that a module sees, which it writes as GLSL."""

    def __init__(self, enums: Iterable[EnumDecl]) -> None:
        """Raises if two have one name, or two values one constant."""
        self._enums: dict[str, EnumDecl] = {}
        constants: dict[str, tuple[EnumDecl, str]] = {}
        for enum in enums:
            if (other := self._enums.setdefault(enum.name, enum)) is not enum:
                where = f'at {other.location} and at {enum.location}'
                twice = f"enum '{enum.name}' is declared twice: {where}"
                raise TlangAttributeError(twice, enum.location)
            for value in enum.values:
                first, its = constants.setdefault(enum.constant(value), (enum, value))
                if first is enum: continue
                both = f"'{first.name}.{its}' and '{enum.name}.{value}' are both"
                raise TlangAttributeError(f'{both} {enum.constant(value)} in GLSL, so rename one',
                                          enum.location)

        names = '|'.join(map(re.escape, sorted(self._enums)))
        self._use = re.compile(rf'(?<!\.\s*)\b({names})\b') if names else None

    def __len__(self) -> int:
        return len(self._enums)

    def type_of(self, name: str) -> str:
        """`name`, or the type it is if it is an enum."""
        return enum.underlying if (enum := self._enums.get(name)) else name

    def check_names(self, names: Mapping[str, tuple[str, SourceLocation]]) -> None:
        """Raises if an enum has the name of something else that the module sees."""
        for enum in self._enums.values():
            if (other := names.get(enum.name)) is None: continue
            what, location = other
            shared = f"enum '{enum.name}' has the name of a {what} at {location}"
            raise TlangAttributeError(f'{shared}, so rename one', enum.location)

    def lower_lines(self, lines: dict[int, ShaderSourceLine]) -> None:
        """Writes a module's text with its enums as GLSL."""
        if self._enums: lower_lines(lines, self.lower)

    def lower_function(self, func: FunctionDef) -> None:
        """Writes a function, and what goes above it, with its enums as GLSL."""
        body = Lines(func.line_body)
        if 'enum' in body.text and (declared := _KEYWORD.search(mask(body.text))):
            raise TlangSyntaxError(f"an enum is declared at module scope, not in a function such "
                                   f"as '{func.name}'", body.location(declared.start()))
        if self._enums: lower_function(func, self.lower)

    def lower(self, text: str, locate: Locate) -> str:
        """`text` with each `Name.VALUE` its constant, and each other use of `Name` its type."""
        if self._use is None or not self._use.search(text): return text
        comments = mask_comments_and_strings(text)
        for line in _IF.finditer(comments):
            for used in self._use.finditer(comments, line.start(), line.end()):
                if not (value := _MEMBER.match(comments, used.end())): continue
                named = f'{used.group(1)}.{value.group(1)}'
                raise TlangAttributeError(f"an #if can't see '{named}', as an enum's values aren't "
                                          f"macros. Use an if statement.", locate(used.start()))

        code, _ = driver_code(text)
        declarators = {at for _, at in redeclared(code, self._enums)}
        edits: list[Edit] = []
        for m in self._use.finditer(code):
            enum = self._enums[m.group(1)]
            if value := _MEMBER.match(code, m.end()):
                if value.group(1) not in enum.values:
                    raise _unknown_value(enum, value.group(1), locate(m.start()))
                edits.append((m.start(), value.end(), enum.constant(value.group(1))))
            # not a member, a named argument or a variable with an enum's name
            elif m.start() not in declarators and not _ASSIGNED.match(code, m.end()):
                edits.append((*m.span(), enum.underlying))
        return splice(text, edits)
