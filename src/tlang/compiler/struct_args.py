# -------------------------------------------------------------
# @file          struct_args.py
# @description   A struct's constructor with named arguments, `S(a, c=2)`, and its members'
#                defaults, `struct S { int a; int b = 0; int c; };`. Each call becomes GLSL's,
#                `S(a, 0, 2)`.
# @license       MIT
# -------------------------------------------------------------

import difflib
from collections.abc import Iterable
from dataclasses import dataclass, replace

import regex as re

from tlang.compiler.glsl_scan import (
    DEFINE, FIELD_QUALIFIER_WORDS, mask, match_bracket, splice, statements,
)
from tlang.compiler.rewrite import (
    Lines, Locate, Lower, depth, driver_code, listed, lower_function, lower_lines,
)
from tlang.errors import SourceLocation, TlangAttributeError, TlangSyntaxError
from tlang.frontend.function_manager import FunctionDef
from tlang.shader_source_line import ShaderSourceLine
from tlang.shader_utils import mask_comments_and_strings, match_brace, split_top_level

Edit = tuple[int, int, str]

_STRUCT = re.compile(r'\bstruct\s+([A-Za-z_]\w*)\s*\{')
_QUALIFIERS = '|'.join(sorted(FIELD_QUALIFIER_WORDS | {'precise'}))
# its qualifiers, its type and the type's array, up to the first name
_TYPE = re.compile(
    rf'\s*((?:(?:{_QUALIFIERS})\s+)*)([A-Za-z_]\w*)\s*((?:\[[^\]]*\]\s*)*)(?=[A-Za-z_])')
_DECLARATOR = re.compile(r'\s*([A-Za-z_]\w*)\s*((?:\[[^\]]*\]\s*)*)(?:(=)(.*))?', re.DOTALL)
_UNSIZED = re.compile(r'\[\s*\]')
_ASSIGNS = re.compile(r'(?<![=!<>+\-*/%&|^])=(?!=)')
_NAME = re.compile(r'(?<!\.\s*)\b[A-Za-z_]\w*')
# a gap: spaces, newlines and a macro's line breaks
_GAP = re.compile(r'(?:\s|\\\n)*')
_BREAKS = re.compile(r'\\?\n')
_MACRO_PARAMETERS = re.compile(r'\([^)]*\)')
_NAMED = re.compile(r'(?:\s|\\\n)*([A-Za-z_]\w*)\s*=(?!=)')
# the word or the mark before a call. A word only `return` and such may be
_PREVIOUS = re.compile(r'(?r)(\w+|\S)')
_BEFORE_EXPRESSION = frozenset({'return', 'case', 'else', 'do'})


@dataclass(frozen=True)
class Member:
    name: str
    default: str | None  # GLSL, written where a call leaves the member out
    module: str
    line: int

    @property
    def location(self) -> SourceLocation:
        return SourceLocation(self.module, self.line)


@dataclass(frozen=True)
class StructDecl:
    """A struct of a module, as its constructor sees it."""
    name: str
    members: tuple[Member, ...]
    module: str
    line: int
    unread: str = ''  # a member's declaration that tlang can't read, if there is one
    unsized: bool = False  # it ends in a runtime-sized array, so has no constructor

    @property
    def location(self) -> SourceLocation:
        return SourceLocation(self.module, self.line)

    @property
    def has_defaults(self) -> bool:
        return any(m.default is not None for m in self.members)

    def lowered(self, lower: Lower) -> 'StructDecl':
        """The struct with its defaults written through `lower`."""
        members = tuple(m if m.default is None else
                        replace(m, default=lower(m.default, lambda _, m=m: m.location))
                        for m in self.members)
        return self if members == self.members else replace(self, members=members)


class _Struct:
    """Reads one struct, and takes its defaults out of it."""

    def __init__(self, text: Lines, masked: str, clean: str, header: re.Match) -> None:
        self._text, self._masked, self._clean = text, masked, clean
        self._name, self._location = header.group(1), text.location(header.start())
        self._open = header.end() - 1

    def read(self) -> tuple[StructDecl, list[Edit]] | None:
        """The struct and the edits that take out its defaults. None if its '{' never closes."""
        if (close := match_brace(self._masked, self._open)) is None: return None
        members: list[Member] = []
        edits: list[Edit] = []
        unread, unsized, start = '', False, self._open + 1
        for statement in statements(self._masked[self._open + 1:close]):
            at, start = start, start + len(statement) + 1
            if not statement.strip(): continue
            read = self._statement(statement, at)
            if read is None:
                unread = unread or ' '.join(statement.split())
                continue
            found, cut, holds_unsized = read
            members += found
            edits += cut
            unsized |= holds_unsized

        location = self._location
        struct = StructDecl(self._name, tuple(members), location.module or '', location.line or 0,
                            unread, unsized)
        self._check(struct)
        return struct, edits

    def _statement(self, statement: str, at: int) -> tuple[list[Member], list[Edit], bool] | None:
        """The members of a statement, the edits that take out their defaults, and if one is unsized.

        None if it isn't `Type name;` or `Type name = default;`.
        """
        if (typed := _TYPE.match(statement)) is None: return self._unread(statement, at)

        members: list[Member] = []
        edits: list[Edit] = []
        unsized = bool(_UNSIZED.search(typed.group(3)))
        pos = at + typed.end()
        for part in split_top_level(statement[typed.end():], ','):
            begins, pos = pos, pos + len(part) + 1
            declarator = _DECLARATOR.fullmatch(part)
            if declarator is None: return self._unread(statement, at)
            unsized |= bool(_UNSIZED.search(declarator.group(2)))
            name = declarator.group(1)
            location = self._text.location(begins + declarator.start(1))
            default = None
            if declarator.group(3):
                written = self._clean[begins + declarator.start(4):begins + len(part)]
                if not (default := ' '.join(written.split())):
                    empty = f"struct '{self._name}': '{name} =' has no default"
                    raise TlangSyntaxError(empty, location)
                # the default goes, from the end of the name and its array
                cut = begins + len(part[:declarator.start(3)].rstrip())
                edits.append((cut, begins + len(part.rstrip()), ''))
            members.append(Member(name, default, location.module or '', location.line or 0))
        return members, edits, unsized

    def _unread(self, statement: str, at: int) -> None:
        if _ASSIGNS.search(statement):
            found = ' '.join(statement.split())
            raise TlangSyntaxError(f"struct '{self._name}': expected 'Type name;' or 'Type name = "
                                   f"default;', found '{found}'", self._text.location(at))
        return None

    def _check(self, struct: StructDecl) -> None:
        names = {m.name for m in struct.members}
        for member in struct.members:
            if member.default is None: continue
            if struct.unsized:
                raise TlangAttributeError(
                    f"struct '{struct.name}' ends in a runtime-sized array, so GLSL has no "
                    f"constructor of it, and '{member.name}' can't have a default", member.location)
            if struct.unread:
                raise TlangSyntaxError(
                    f"struct '{struct.name}': tlang can't read '{struct.unread}', so it can't tell "
                    f"which member a default is for", member.location)
            named = {w.group() for w in _NAME.finditer(member.default)} & names
            if named:
                other = sorted(named)[0]
                raise TlangAttributeError(
                    f"struct '{struct.name}': the default of '{member.name}' names the member "
                    f"'{other}', which it can't see: a default is written where the call is",
                    member.location)


def declare_structs(lines: dict[int, ShaderSourceLine]) -> tuple[StructDecl, ...]:
    """The structs of a module's text, whose members' defaults are taken out of it."""
    text = Lines(lines)
    masked = mask(text.text)
    if 'struct' not in masked: return ()

    clean = mask_comments_and_strings(text.text)
    structs: dict[str, StructDecl] = {}
    edits: list[Edit] = []
    for header in _STRUCT.finditer(masked):
        if depth(masked, header.start()): continue  # a block's, which GLSL doesn't allow
        if (read := _Struct(text, masked, clean, header).read()) is None: continue
        struct, found = read
        if (first := structs.get(struct.name)) and (first.has_defaults or struct.has_defaults):
            raise TlangAttributeError(
                f"struct '{struct.name}' is declared twice, at {first.location} and at "
                f"{struct.location}, so tlang can't tell which one's defaults a call takes",
                struct.location)
        structs[struct.name] = struct
        edits += found

    text.write(splice(text.text, edits))
    return tuple(structs.values())


def check_function_structs(func: FunctionDef) -> None:
    """Raises if a struct declared in a function has a default: only one at module scope may."""
    body = Lines(func.line_body)
    masked = mask(body.text)
    for header in _STRUCT.finditer(masked):
        if (close := match_brace(masked, header.end() - 1)) is None: continue
        if _ASSIGNS.search(masked, header.end(), close):
            raise TlangSyntaxError(
                f"struct '{header.group(1)}' is declared in '{func.name}', so its members can't "
                f"have defaults: declare it at module scope", body.location(header.start()))


class StructScope:
    """The structs that a module sees, whose constructors it writes as GLSL's."""

    def __init__(self, structs: Iterable[StructDecl]) -> None:
        self._structs = {s.name: s for s in structs}  # a module's own come last, and win
        names = '|'.join(map(re.escape, sorted(self._structs)))
        self._use = re.compile(rf'(?<!\.\s*)\b({names})\s*\(') if names else None
        self._defaults: dict[tuple[str, str], str] = {}

    def __len__(self) -> int:
        return len(self._structs)

    def lower_lines(self, lines: dict[int, ShaderSourceLine]) -> None:
        """Writes a module's text with its constructors as GLSL's."""
        if self._structs: lower_lines(lines, self.lower)

    def lower_function(self, func: FunctionDef) -> None:
        """Writes a function, and what goes above it, with its constructors as GLSL's."""
        if self._structs: lower_function(func, self.lower)

    def lower(self, text: str, locate: Locate) -> str:
        """`text` with each call of a struct that names a member or leaves one out as GLSL's."""
        if self._use is None or not self._use.search(text): return text
        code, clean = driver_code(text)
        return _Calls(self, self._use, text, code, clean, locate).rewrite(0, len(text), text)

    def struct(self, name: str) -> StructDecl:
        return self._structs[name]

    def default(self, struct: StructDecl, member: Member) -> str:
        """A member's default, with the calls in it written as GLSL's."""
        key = (struct.name, member.name)
        if key not in self._defaults:
            text = member.default or ''
            self._defaults[key] = self.lower(text, lambda _: member.location)
        return self._defaults[key]


class _Calls:
    """The constructor calls of one text."""

    def __init__(
        self, scope: StructScope, use: re.Pattern, text: str, code: str, clean: str, locate: Locate,
    ) -> None:
        """`code` is the text as the driver compiles it. `clean` has no comments or strings."""
        self._scope, self._use, self._code, self._clean = scope, use, code, clean
        self._locate = locate
        # where a macro's parameters end, which a call may follow
        self._macro_heads = {
            m.start(2) + head.end() - 1 for m in DEFINE.finditer(clean)
            if (head := _MACRO_PARAMETERS.match(m.group(2)))
        }

    def rewrite(self, start: int, end: int, source: str) -> str:
        """`source` from `start` to `end`, each call in it written as GLSL's where it needs to be.

        `source` is the text, or `clean` inside a call that is written again.
        """
        out, cursor, pos = [], start, start
        while (m := self._use.search(self._code, pos, end)):
            open_paren = m.end() - 1
            close = match_bracket(self._code, open_paren)
            if close is None or close >= end or not self._constructs(m.start()):
                pos = m.end()
                continue
            call = self._call(m.group(1), m.start(), open_paren, close, source)
            out += source[cursor:m.start()], call
            cursor = pos = close + 1
        out.append(source[cursor:end])
        return ''.join(out)

    def _constructs(self, at: int) -> bool:
        """Whether a struct's name at `at` starts an expression, not `layout(...) S(`."""
        if (previous := _PREVIOUS.search(self._code, 0, at)) is None: return True
        token = previous.group()
        if token[0].isalnum() or token[0] == '_': return token in _BEFORE_EXPRESSION
        if token == ')': return previous.start() in self._macro_heads
        return token != ']'

    def _arguments(self, open_paren: int, close: int) -> list[tuple[int, int]]:
        spans, pos = [], open_paren + 1
        for part in split_top_level(self._code[open_paren + 1:close], ','):
            spans.append((pos, pos + len(part)))
            pos += len(part) + 1
        return [] if len(spans) == 1 and not self._code[spans[0][0]:spans[0][1]].strip() else spans

    def _call(self, name: str, start: int, open_paren: int, close: int, source: str) -> str:
        struct = self._scope.struct(name)
        spans = self._arguments(open_paren, close)
        named = [_NAMED.match(self._code, a, b) for a, b in spans]
        short = struct.has_defaults and len(spans) != len(struct.members)
        if not any(named) and not short:
            return source[start:open_paren + 1] + self.rewrite(open_paren + 1, close, source) + ')'

        call = f'{name}(...)'
        if struct.unsized:
            raise TlangAttributeError(f"{call}: struct '{name}' ends in a runtime-sized array, so "
                                      f"GLSL has no constructor of it", self._locate(start))
        if struct.unread:
            raise TlangAttributeError(f"{call}: tlang can't read '{struct.unread}' in struct "
                                      f"'{name}', so it can't tell its members apart",
                                      self._locate(start))

        members = [m.name for m in struct.members]
        given: dict[str, str] = {}
        after_named = False
        for i, ((a, b), by_name) in enumerate(zip(spans, named)):
            lead = _GAP.match(self._clean, a, b).end()  # where its text starts
            if by_name:
                member, value_at, after_named = by_name.group(1), by_name.end(), True
                if member not in members:
                    raise self._unknown(struct, member, by_name.start(1))
            elif after_named:
                raise TlangAttributeError(f"{call}: a positional argument can't follow a named "
                                          f"one", self._locate(lead))
            elif i >= len(members):
                many = f"struct '{name}' has {len(members)} members, but {len(spans)} arguments"
                raise TlangAttributeError(f"{call}: {many} are given", self._locate(lead))
            else:
                member, value_at = members[i], lead
            if member in given:
                raise TlangAttributeError(f"{call}: '{member}' is given twice", self._locate(lead))

            # its line breaks stay, so the lines after it keep their numbers
            breaks = ''.join(_BREAKS.findall(self._clean, lead, value_at))
            value = self.rewrite(value_at, b, self._clean).lstrip(' \t')
            given[member] = f'{self._clean[a:lead]}{breaks}{value}'

        values = []
        for member in struct.members:
            if member.name in given: value = given[member.name]
            elif member.default is not None: value = self._scope.default(struct, member)
            else:
                missing = f"{call}: '{member.name}' isn't given, and has no default"
                raise TlangAttributeError(missing, self._locate(start))
            if not values: value = value.lstrip(' \t')
            elif not value[:1].isspace() and value[:1] != '\\': value = f' {value}'
            values.append(value)
        return f"{source[start:open_paren + 1]}{','.join(values)})"

    def _unknown(self, struct: StructDecl, member: str, at: int) -> TlangAttributeError:
        members = [m.name for m in struct.members]
        close = difflib.get_close_matches(member, members, n=1)
        hint = f" Did you mean '{close[0]}'?" if close else ''
        return TlangAttributeError(
            f"'{struct.name}({member}=...)': struct '{struct.name}' has no member '{member}'. Its "
            f"members are {listed(members)}.{hint}", self._locate(at))
