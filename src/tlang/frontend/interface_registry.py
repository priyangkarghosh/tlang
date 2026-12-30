# -------------------------------------------------------------
# @file          interface_registry.py
# @author        Priyangkar Ghosh
# @created       2026-09-08
# @description   Parses `[varyings]`, `[buffer]`, `[list]` and `[extern]` declarations and writes
#                their GLSL.
# @license       MIT
# -------------------------------------------------------------

from __future__ import annotations

import difflib
import math
import regex as re
from dataclasses import dataclass
from enum import Enum
from typing import Any

from tlang.frontend.attribute_registry import Diagnostics
from tlang.errors import SourceLocation, TlangAttributeError, TlangSyntaxError
from tlang.shader_stages import ShaderStage
from tlang.shader_utils import (
    LIST_COUNT, list_count, mask_comments_and_strings, match_brace, split_top_level, statement_end,
)


class InterfaceKind(str, Enum):
    VARYINGS = 'varyings'
    BUFFER = 'buffer'
    LIST = 'list'  # a buffer of a count and its items
    EXTERN = 'extern'  # a constant, not a block, but parsed as the rest are


BLOCK_KINDS = frozenset({InterfaceKind.BUFFER, InterfaceKind.LIST})


@dataclass(frozen=True, slots=True)
class InterfaceMember:
    type_name: str
    name: str
    array: str = ''  # as written: '[16]'
    qualifiers: tuple[str, ...] = ()
    line: int = 0
    default: str = ''  # the text after '=', which only [extern] has


@dataclass(frozen=True, slots=True)
class InterfaceDecl:
    name: str  # what Python binds it by
    kind: InterfaceKind
    members: tuple[InterfaceMember, ...]
    module: str
    line: int
    layout: str = ''  # 'std430', 'std140' or ''
    locations: bool = True  # whether varyings get a `layout(location=N)`
    emit_name: str = ''  # the block's name in the GLSL, if not `name`
    source_member: str = ''  # the member `[buffer] vec2 name[];` is named by

    @property
    def location(self) -> SourceLocation:
        return SourceLocation(self.module, self.line)

    @property
    def emitted_name(self) -> str:
        """The block's name in the GLSL."""
        return self.emit_name or self.name

    @property
    def signature(self) -> str:
        """The members as text, to compare two declarations by."""
        parts = []
        for m in self.members:
            raw = f"{' '.join(m.qualifiers)} {m.type_name} {m.name}{m.array}"
            parts.append(re.sub(r'\s+', ' ', raw).strip())
        return '; '.join(parts)


@dataclass(frozen=True, slots=True)
class UniformDecl:
    """A uniform outside a block, whether or not a kernel or program reads it."""
    name: str
    type_name: str  # as GLSL writes it, such as 'vec3' or 'float[4]'
    default: Any = None  # its value until it is bound. None if nothing reads it, or for a texture


EXTERN_TYPES = frozenset({'int', 'uint', 'float', 'bool'})


@dataclass
class ExternConst:
    """An `[extern]` constant. `resolve_externs` sets `value`, `literal` and `resolved`."""
    name: str
    type_name: str  # one of EXTERN_TYPES
    module: str
    line: int
    has_default: bool = False
    default_value: Any = None
    trailing: str = ''  # what follows the ';' on the attribute's line
    precompile: tuple[Any, ...] = ()  # the values to build a variant for
    resolved: bool = False
    value: Any = None
    literal: str = ''  # `value` in GLSL

    @property
    def location(self) -> SourceLocation:
        return SourceLocation(self.module, self.line)


def check_extern_value(type_name: str, value: Any) -> str | None:
    """What `value` should have been for a `type_name`, or None if it fits."""
    is_bool = isinstance(value, bool)
    if type_name == 'bool':
        return None if is_bool else f"a bool, got {type(value).__name__} ({value!r})"
    if is_bool:
        return f"{'an' if type_name == 'int' else 'a'} {type_name}, got bool ({value!r})"
    if type_name == 'int':
        return None if isinstance(value, int) else f"an int, got {type(value).__name__} ({value!r})"
    if type_name == 'uint':
        if isinstance(value, int) and value >= 0: return None
        if isinstance(value, int): return f"a non-negative int (uint), got {value!r}"
        return f"a non-negative int (uint), got {type(value).__name__} ({value!r})"
    if type_name == 'float':
        if isinstance(value, float) and not math.isfinite(value): return f"a finite float, got {value!r}"
        return None if isinstance(value, (int, float)) else f"a float (int also accepted), got {type(value).__name__} ({value!r})"
    raise AssertionError(f"unreachable: unknown [extern] type {type_name!r}")


def extern_literal(type_name: str, value: Any) -> str:
    """`value` in GLSL. A float's `repr` always reads as a float."""
    if type_name == 'bool': return 'true' if value else 'false'
    if type_name == 'uint': return f'{int(value)}u'
    if type_name == 'int': return str(int(value))
    if type_name == 'float': return repr(float(value))
    raise AssertionError(f"unreachable: unknown [extern] type {type_name!r}")


def parse_extern_default(type_name: str, raw: str) -> Any:
    """The value of a default written as `raw`. Raises ValueError if it isn't a `type_name`."""
    text = raw.strip()
    if type_name == 'bool':
        low = text.lower()
        if low == 'true': return True
        if low == 'false': return False
        raise ValueError(f"'{text}' is not a valid bool default (use true/false)")
    if type_name in ('int', 'uint'):
        try:
            n = int(text.rstrip('uU'), 8 if re.fullmatch(r'0[0-7]+[uU]?', text) else 0)
        except ValueError:
            raise ValueError(f"'{text}' is not a valid {type_name} default") from None
        if type_name == 'uint' and n < 0:
            raise ValueError(f"'{text}' is not a valid uint default (must be non-negative)")
        return n
    if type_name == 'float':
        try: value = float(text.rstrip('fF'))  # as in 0.5f
        except ValueError: value = math.nan
        if not math.isfinite(value): raise ValueError(f"'{text}' is not a valid float default")
        return value
    raise AssertionError(f"unreachable: unknown [extern] type {type_name!r}")


def parse_extern_precompile_list(type_name: str, raw: str) -> tuple[Any, ...]:
    """The values of `[extern(precompile=[...])]`. Raises as `parse_extern_default` does."""
    text = raw.strip()
    if text.startswith('[') and text.endswith(']'):
        text = text[1:-1]
    tokens = [t.strip() for t in text.split(',') if t.strip()]
    if not tokens:
        raise ValueError("'precompile=[...]' is empty -- list at least one value, or omit it")
    return tuple(parse_extern_default(type_name, t) for t in tokens)


_BARE_STRUCT_RE = re.compile(r'\bstruct\b')
_STRUCT_HEADER_RE = re.compile(r'\bstruct\s+(\w+)\s*\{')
_TAIL_RE = re.compile(r'\s*;')
_DECLARATOR_RE = re.compile(r'^\s*(\w+)\s*((?:\[[^\]]*\]\s*)*)(?:=\s*(.+))?$')

_QUALIFIER_WORDS = frozenset({
    'flat', 'noperspective', 'smooth', 'centroid', 'sample', 'patch',
    'highp', 'mediump', 'lowp', 'readonly', 'writeonly', 'coherent',
    'volatile', 'restrict', 'precise', 'invariant',
})

_MEMORY_QUALIFIER_WORDS = frozenset({'readonly', 'writeonly', 'coherent', 'volatile', 'restrict'})

_INTERPOLATION_QUALIFIER_WORDS = frozenset({'flat', 'noperspective', 'smooth', 'centroid', 'sample', 'patch'})


def _check_qualifier_kind(word: str, kind: InterfaceKind, member: InterfaceMember, module: str) -> None:
    """Raises if GLSL doesn't take the qualifier `word` on this kind of member."""
    if kind is InterfaceKind.EXTERN:
        return
    loc = SourceLocation(module, member.line)
    if word in _MEMORY_QUALIFIER_WORDS and kind not in BLOCK_KINDS:
        raise TlangAttributeError(
            f"[{kind.value}] member '{member.name}': memory qualifier '{word}' is only legal "
            f"on a [buffer] member -- GLSL rejects memory qualifiers on {kind.value}",
            loc,
        )
    if word in _INTERPOLATION_QUALIFIER_WORDS and kind in BLOCK_KINDS:
        raise TlangAttributeError(
            f"[{kind.value}] member '{member.name}': interpolation qualifier '{word}' is only legal "
            f"on a [varyings] member -- GLSL rejects interpolation qualifiers on a buffer block",
            loc,
        )


def _line_at(src: str, offset: int) -> int:
    return src.count('\n', 0, offset) + 1


def _parse_member_statement(
    masked_stmt: str, stmt_offset: int, src: str, module: str, struct_name: str, kind: InterfaceKind,
    *, allow_default: bool = False,
) -> list[InterfaceMember]:
    """The members a statement declares. `allow_default` takes the `= value` of `[extern]`."""
    consumed = 0
    qualifiers: list[str] = []
    while (qm := re.match(r'\s*(\w+)\s+', masked_stmt[consumed:])):
        word = qm.group(1)
        if word not in _QUALIFIER_WORDS: break
        qualifiers.append(word)
        consumed += qm.end()

    if not (type_m := re.match(r'\s*(\w+)\s*((?:\[[^\]]*\]\s*)*)', masked_stmt[consumed:])):
        line = _line_at(src, stmt_offset)
        raise TlangSyntaxError(
            f"struct '{struct_name}': malformed member declaration '{masked_stmt.strip()}'",
            SourceLocation(module, line),
        )
    type_name = type_m.group(1)
    consumed += type_m.end()

    decl_list = masked_stmt[consumed:]
    decl_list_offset = stmt_offset + consumed

    members: list[InterfaceMember] = []
    pos = 0
    for part in decl_list.split(','):
        part_offset = decl_list_offset + pos
        pos += len(part) + 1  # the comma

        dm = _DECLARATOR_RE.match(part)
        if dm and dm.group(3) and not allow_default and struct_name:
            raise TlangSyntaxError(
                f"struct '{struct_name}': '{' '.join(part.split())}': a [{kind.value}] struct's "
                f"members can't have defaults, as no constructor makes them",
                SourceLocation(module, _line_at(src, part_offset)),
            )
        if not dm or (dm.group(3) and not allow_default):
            line = _line_at(src, part_offset)
            raise TlangSyntaxError(
                f"struct '{struct_name}': malformed member declarator '{part.strip()}'",
                SourceLocation(module, line),
            )

        name_offset = part_offset + dm.start(1)
        member = InterfaceMember(
            type_name=type_name,
            name=src[name_offset:name_offset + len(dm.group(1))],
            array=dm.group(2).strip() + type_m.group(2).strip(),  # `T[2] x[3]` is `T x[3][2]`
            qualifiers=tuple(qualifiers),
            line=_line_at(src, name_offset),
            default=(dm.group(3) or '').strip(),
        )
        for word in member.qualifiers:
            _check_qualifier_kind(word, kind, member, module)
        members.append(member)
    return members


def parse_struct_at(
    src: str, start_offset: int, module: str, kind: InterfaceKind, **opts: Any,
) -> tuple[InterfaceDecl, int] | None:
    """The struct at `start_offset` and where it ends, or None if there is none."""
    mask = mask_comments_and_strings(src)

    if not (bare := _BARE_STRUCT_RE.search(mask, start_offset)):
        return None
    line = _line_at(src, bare.start())
    loc = SourceLocation(module, line)

    if not (header := _STRUCT_HEADER_RE.match(mask, bare.start())):
        raise TlangSyntaxError("expected 'struct Name { ... };' here", loc)
    name = header.group(1)
    open_brace = header.end() - 1

    if (close_brace := match_brace(mask, open_brace)) is None:
        raise TlangSyntaxError(f"struct '{name}': unterminated -- no matching '}}'", loc)

    if not (tail := _TAIL_RE.match(mask, close_brace + 1)):
        found = mask[close_brace + 1:close_brace + 21].strip().split()
        found_desc = found[0] if found else '<end of file>'
        raise TlangSyntaxError(
            f"struct '{name}': expected ';' immediately after the closing '}}' "
            f"(a flat interface struct takes no instance name), found '{found_desc}'",
            loc,
        )
    end_offset = tail.end()

    body = mask[open_brace + 1:close_brace]
    if directive := re.search(r'#\s*\w+', body):
        raise TlangSyntaxError(f"struct '{name}': '{directive.group()}' can't be inside it", loc)
    if last := body.rpartition(';')[2].strip():
        raise TlangSyntaxError(f"struct '{name}': expected ';' after '{last}'", loc)

    members: list[InterfaceMember] = []
    start = open_brace + 1
    for stmt in split_top_level(body, ';')[:-1]:
        if stmt.strip(): members += _parse_member_statement(stmt, start, src, module, name, kind)
        start += len(stmt) + 1

    if not members:
        raise TlangSyntaxError(f"struct '{name}' declares no members", loc)

    decl = InterfaceDecl(
        name=name, kind=kind, members=tuple(members), module=module, line=line,
        layout=opts.get('layout', ''), locations=opts.get('locations', True),
    )
    return decl, end_offset


def _synthesize_block_name(member_name: str) -> str:
    """A block name for a `[buffer]` member: GLSL fails on a block named as its member."""
    # drivers reject a name with two underscores together
    return f'tlang_blk{member_name}'


def parse_declarator_at(
    src: str, start_offset: int, module: str, kind: InterfaceKind,
    *, block_name: str | None = None, allow_default: bool = False, **opts: Any,
) -> tuple[InterfaceDecl, int] | None:
    """The `[buffer]`, `[list]` or `[extern]` member at `start_offset` and where it ends, or None.

    `block_name` is the name Python binds it by, instead of the member's.
    """
    mask = mask_comments_and_strings(src)
    if (end := statement_end(mask, start_offset)) is None:
        return None

    stmt = mask[start_offset:end]
    line = _line_at(src, start_offset)
    loc = SourceLocation(module, line)
    label = f'[{kind.value}]'
    if not stmt.strip():
        raise TlangAttributeError(
            f"{label}: shorthand declaration is empty -- expected a single "
            f"'Type name[...];' member before the ';'",
            loc,
        )

    try: members = _parse_member_statement(stmt, start_offset, src, module, '', kind, allow_default=allow_default)
    except TlangSyntaxError:
        expected = "'Type name[];'" if kind in BLOCK_KINDS else "'Type NAME;' or 'Type NAME = default;'"
        raise TlangSyntaxError(f"{label}: expected {expected}, not '{' '.join(stmt.split())}'", loc) from None
    if len(members) != 1:
        found = ', '.join(f'{m.type_name} {m.name}{m.array}' for m in members)
        if kind is InterfaceKind.BUFFER:
            raise TlangAttributeError(
                f"[buffer]: shorthand declares {len(members)} members ({found}) -- a buffer block "
                f"has exactly one name, so multiple declarators here are ambiguous; give each its "
                f"own block, or use the struct form: '[buffer(...)]\\nstruct Name {{ ... }};'",
                loc,
            )
        raise TlangAttributeError(
            f"{label}: declares {len(members)} members ({found}) -- exactly one name is allowed "
            f"here; declare each on its own '{label}' line",
            loc,
        )
    member = members[0]

    if kind is InterfaceKind.LIST and member.name == LIST_COUNT:
        raise TlangAttributeError(
            f"[list] {member.type_name} {member.name}[]: '{LIST_COUNT}' is a list's own count, so "
            f"name the list something else",
            loc,
        )
    if kind is InterfaceKind.LIST and ''.join(member.array.split()) != '[]':
        raise TlangAttributeError(
            f"[list] {member.type_name} {member.name}{member.array}: a list holds any number of "
            f"items, so write '{member.type_name} {member.name}[];'",
            loc,
        )

    handle = block_name if block_name is not None else member.name
    if not handle or not handle.isidentifier():
        if kind is InterfaceKind.BUFFER:
            raise TlangAttributeError(
                f"[buffer]: '{handle!r}' is not a valid handle for member '{member.name}' -- "
                f"give a valid identifier with [buffer(name='...')]",
                loc,
            )
        raise TlangAttributeError(f"{label}: '{handle!r}' is not a valid name for '{member.name}'", loc)

    decl = InterfaceDecl(
        name=handle, kind=kind, members=(member,), module=module, line=line,
        layout=opts.get('layout', ''), locations=opts.get('locations', True),
        source_member=member.name,
        emit_name=_synthesize_block_name(member.name) if kind in BLOCK_KINDS else '',
    )
    return decl, end + 1


_SINGLE_LOCATION_TYPES = frozenset({
    'bool', 'float', 'int', 'uint',
    'vec2', 'vec3', 'vec4', 'ivec2', 'ivec3', 'ivec4',
    'uvec2', 'uvec3', 'uvec4', 'bvec2', 'bvec3', 'bvec4',
    'double', 'dvec2',
})
_DOUBLE_LOCATION_TYPES = frozenset({'dvec3', 'dvec4'})
_MAT_RE = re.compile(r'^mat(\d)(?:x(\d))?$')
_DMAT_RE = re.compile(r'^dmat(\d)(?:x(\d))?$')
_SIZED_ARRAY_RE = re.compile(r'(?:\[(\d+)\])+')


def _base_span(type_name: str) -> int | None:
    if type_name in _SINGLE_LOCATION_TYPES: return 1
    if type_name in _DOUBLE_LOCATION_TYPES: return 2
    if (m := _MAT_RE.match(type_name)): return int(m.group(1))
    if (m := _DMAT_RE.match(type_name)):
        cols = int(m.group(1))
        rows = int(m.group(2)) if m.group(2) else cols
        return cols * (2 if rows > 2 else 1)
    return None


def location_span(type_name: str, array: str) -> int | None:
    """How many locations a member takes, or None if that can't be told."""
    if (base := _base_span(type_name)) is None: return None
    if not array: return base
    if not (m := _SIZED_ARRAY_RE.fullmatch(array)): return None
    return base * math.prod(map(int, m.captures(1)))


# where GLSL has a per-vertex interface be an array
_ARRAYED_IN = frozenset({ShaderStage.GEOM, ShaderStage.TESC, ShaderStage.TESE})
_ARRAYED_OUT = frozenset({ShaderStage.TESC})


def is_arrayed(stage: ShaderStage, direction: str) -> bool:
    if direction == 'in': return stage in _ARRAYED_IN
    if direction == 'out': return stage in _ARRAYED_OUT
    return False


def member_locations(decl: InterfaceDecl, base_location: int = 0) -> dict[str, int]:
    """The location `emit_glsl` gives each member, or none if one can't be told."""
    if not decl.locations: return {}
    out, loc = {}, base_location
    for m in decl.members:
        if (span := location_span(m.type_name, m.array)) is None: return {}
        out[m.name] = loc
        loc += span
    return out


def _emit_varyings(decl: InterfaceDecl, direction: str, base_location: int, arrayed: bool) -> list[str]:
    lines = []
    loc = base_location
    for m in decl.members:
        per_vertex = arrayed and 'patch' not in m.qualifiers
        if per_vertex and m.array:
            raise TlangAttributeError(
                f"interface '{decl.name}' member '{m.type_name} {m.name}{m.array}' already "
                f"declares an array; a per-vertex arrayed interface can't add another array "
                f"dimension here -- use [glsl(...)] for an array-of-arrays interface",
                SourceLocation(decl.module, m.line),
            )
        prefix = ''
        if decl.locations:
            if (span := location_span(m.type_name, m.array)) is None:
                raise TlangSyntaxError(
                    f"interface '{decl.name}' member '{m.type_name} {m.name}{m.array}' has no "
                    f"measurable location span; add [varyings(locations=false)] or give the "
                    f"array a literal size",
                    SourceLocation(decl.module, m.line),
                )
            prefix = f'layout(location = {loc}) '
            loc += span
        quals = ''.join(f'{q} ' for q in m.qualifiers)
        suffix = '[]' if per_vertex else ''
        lines.append(f'{prefix}{quals}{direction} {m.type_name} {m.name}{m.array}{suffix};')
    return lines


def _emit_block(decl: InterfaceDecl) -> list[str]:
    header = f'layout({decl.layout}) ' if decl.layout else ''
    lines = [f'{header}buffer {decl.emitted_name} {{']
    for m in decl.members:
        quals = ''.join(f'{q} ' for q in m.qualifiers)
        lines.append(f'    {quals}{m.type_name} {m.name}{m.array};')
    lines.append('};')
    return lines


def _emit_list(decl: InterfaceDecl) -> list[str]:
    # its count, which `name.count` becomes, then its items as declared
    (m,) = decl.members
    quals = ''.join(f'{q} ' for q in m.qualifiers)
    return [
        f'layout(std430) buffer {decl.emitted_name} {{',
        f'    {quals}uint {list_count(m.name)};',
        f'    {quals}{m.type_name} {m.name}[];',
        '};',
    ]


def emit_glsl(
    decl: InterfaceDecl, *, direction: str | None = None, base_location: int = 0,
    arrayed: bool = False,
) -> list[str]:
    """The declaration's GLSL. `direction` and `arrayed` are for varyings."""
    if decl.kind is InterfaceKind.VARYINGS:
        if direction not in ('in', 'out'):
            raise TlangAttributeError(
                f"emitting varyings interface '{decl.name}' requires direction='in' or 'out'",
                decl.location,
            )
        return _emit_varyings(decl, direction, base_location, arrayed)
    if decl.kind is InterfaceKind.LIST: return _emit_list(decl)
    return _emit_block(decl)


class InterfaceTable:
    """A module's interfaces by name."""

    def __init__(self) -> None:
        self._decls: dict[str, InterfaceDecl] = {}

    def add(self, decl: InterfaceDecl) -> None:
        if (existing := self._decls.get(decl.name)) is not None:
            def hint(d: InterfaceDecl) -> str:
                if not d.source_member: return ''
                return f" (the [{d.kind.value}] shorthand handle for member '{d.source_member}')"
            raise TlangAttributeError(
                f"interface '{decl.name}' is declared twice in this module "
                f"(first at {existing.location}{hint(existing)}, again at {decl.location}{hint(decl)})",
                decl.location,
            )
        self._decls[decl.name] = decl

    def replace(self, decl: InterfaceDecl) -> None:
        """Puts `decl` in place of the declaration of its name."""
        self._decls[decl.name] = decl

    def merged_with(self, other: 'InterfaceTable') -> 'InterfaceTable':
        """Both tables' interfaces. This one's come first."""
        merged = InterfaceTable()
        merged._decls.update(other._decls)
        merged._decls.update(self._decls)
        return merged

    def resolve(self, name: str, loc: SourceLocation | None, diagnostics: Diagnostics) -> InterfaceDecl | None:
        if (decl := self._decls.get(name)) is not None:
            return decl
        diagnostics.fail(f"no interface named '{name}' is declared or included.{self._suggest(name)}", loc)
        return None

    def _suggest(self, name: str) -> str:
        matches = difflib.get_close_matches(name, sorted(self._decls), n=1)
        return f" Did you mean '{matches[0]}'?" if matches else ''

    def __iter__(self):
        return iter(self._decls.values())

    def __len__(self) -> int:
        return len(self._decls)

    def __contains__(self, name: str) -> bool:
        return name in self._decls


__all__ = [
    'InterfaceKind', 'BLOCK_KINDS', 'InterfaceMember', 'InterfaceDecl',
    'parse_struct_at', 'parse_declarator_at', 'location_span', 'member_locations', 'is_arrayed',
    'emit_glsl', 'InterfaceTable',
    'ExternConst', 'EXTERN_TYPES', 'check_extern_value', 'extern_literal', 'parse_extern_default',
    'parse_extern_precompile_list',
]
