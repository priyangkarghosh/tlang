# -------------------------------------------------------------
# @file          interface_registry.py
# @author        Priyangkar Ghosh
# @created       2026-09-08
# @description   Parses `[varyings]`, `[uniforms]`, `[buffer]` and `[extern]` declarations and
#                writes their GLSL.
# @license       MIT
# -------------------------------------------------------------

from __future__ import annotations

import logging
logger = logging.getLogger(__name__)

import difflib
import math
import regex as re
from dataclasses import dataclass
from enum import Enum
from typing import Any

from tlang.frontend.attribute_registry import Diagnostics
from tlang.errors import SourceLocation, TlangAttributeError, TlangSyntaxError
from tlang.shader_stages import ShaderStage
from tlang.shader_utils import mask_comments_and_strings


class InterfaceKind(str, Enum):
    VARYINGS = 'varyings'
    UNIFORMS = 'uniforms'
    BUFFER = 'buffer'
    EXTERN = 'extern'  # a constant, not a block, but parsed as the rest are


@dataclass(frozen=True, slots=True)
class InterfaceMember:
    type_name: str
    name: str
    array: str = ''  # as written: '[16]'
    qualifiers: tuple[str, ...] = ()
    line: int = 0
    layout: str = ''  # the arguments of its own `layout(...)`, as an image's format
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
    block: bool = False  # whether uniforms are a block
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
            raw = f"{'layout(' + m.layout + ') ' if m.layout else ''}{' '.join(m.qualifiers)} {m.type_name} {m.name}{m.array}"
            parts.append(re.sub(r'\s+', ' ', raw).strip())
        return '; '.join(parts)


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
        if low in ('true', '1'): return True
        if low in ('false', '0'): return False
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
        try:
            return float(text.rstrip('fF'))  # as in 0.5f
        except ValueError:
            raise ValueError(f"'{text}' is not a valid float default") from None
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


_IMAGE_TYPE_RE = re.compile(r'^[iu]?image(1D|2D|3D|Cube|2DRect|Buffer|1DArray|2DArray|CubeArray|2DMS|2DMSArray)$')


def _is_image(type_name: str) -> bool:
    return bool(_IMAGE_TYPE_RE.match(type_name))


def _check_qualifier_kind(word: str, kind: InterfaceKind, member: InterfaceMember, module: str) -> None:
    """Raises if GLSL doesn't take the qualifier `word` on this kind of member."""
    if kind is InterfaceKind.EXTERN:
        return
    loc = SourceLocation(module, member.line)
    if word in _MEMORY_QUALIFIER_WORDS and kind is InterfaceKind.UNIFORMS and _is_image(member.type_name):
        return
    if word in _MEMORY_QUALIFIER_WORDS and kind is not InterfaceKind.BUFFER:
        raise TlangAttributeError(
            f"[{kind.value}] member '{member.name}': memory qualifier '{word}' is only legal "
            f"on a [buffer] member -- GLSL rejects memory qualifiers on {kind.value}",
            loc,
        )
    if word in _INTERPOLATION_QUALIFIER_WORDS and kind is InterfaceKind.BUFFER:
        raise TlangAttributeError(
            f"[buffer] member '{member.name}': interpolation qualifier '{word}' is only legal "
            f"on a [varyings] member -- GLSL rejects interpolation qualifiers on a buffer block",
            loc,
        )


def _match_brace(text: str, open_pos: int) -> int | None:
    """Where the brace at `open_pos` closes, or None."""
    depth = 0
    for i in range(open_pos, len(text)):
        if text[i] == '{': depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0: return i
    return None


def _split_top_level(body: str) -> list[tuple[int, int]]:
    """Where each statement of `body` starts and ends."""
    spans, depth, start = [], 0, 0
    for i, c in enumerate(body):
        if c == '{': depth += 1
        elif c == '}': depth -= 1
        elif c == ';' and depth == 0:
            spans.append((start, i))
            start = i + 1
    return spans


def _line_at(src: str, offset: int) -> int:
    return src.count('\n', 0, offset) + 1


def _parse_member_statement(
    masked_stmt: str, stmt_offset: int, src: str, module: str, struct_name: str, kind: InterfaceKind,
    *, allow_default: bool = False,
) -> list[InterfaceMember]:
    """The members a statement declares. `allow_default` takes the `= value` of `[extern]`."""
    consumed = 0
    layout = ''
    if (lm := re.match(r'\s*layout\s*\(([^)]*)\)', masked_stmt)):
        if kind is not InterfaceKind.UNIFORMS:
            raise TlangSyntaxError(
                f"struct '{struct_name}': a member's own 'layout(...)' is only taken on a [uniforms] member "
                f"(an image's format or a binding)",
                SourceLocation(module, _line_at(src, stmt_offset)),
            )
        layout = ' '.join(src[stmt_offset + lm.start(1):stmt_offset + lm.end(1)].split())
        consumed = lm.end()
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

        if not (dm := _DECLARATOR_RE.match(part)) or (dm.group(3) and not allow_default):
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
            layout=layout,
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

    if (close_brace := _match_brace(mask, open_brace)) is None:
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
    members: list[InterfaceMember] = []
    for start, end in _split_top_level(body):
        stmt = body[start:end]
        if not stmt.strip(): continue
        members.extend(_parse_member_statement(stmt, open_brace + 1 + start, src, module, name, kind))

    if not members:
        raise TlangSyntaxError(f"struct '{name}' declares no members", loc)

    decl = InterfaceDecl(
        name=name, kind=kind, members=tuple(members), module=module, line=line,
        layout=opts.get('layout', ''), locations=opts.get('locations', True),
        block=opts.get('block', False),
    )
    return decl, end_offset


def _synthesize_block_name(member_name: str) -> str:
    """A block name for a `[buffer]` member: GLSL fails on a block named as its member."""
    return f'{member_name}__blk'


def _find_top_level_semicolon(mask: str, start: int) -> int | None:
    depth = 0
    for i in range(start, len(mask)):
        if mask[i] == '{': depth += 1
        elif mask[i] == '}': depth -= 1
        elif mask[i] == ';' and depth == 0: return i
    return None


def parse_declarator_at(
    src: str, start_offset: int, module: str, kind: InterfaceKind,
    *, block_name: str | None = None, allow_default: bool = False, **opts: Any,
) -> tuple[InterfaceDecl, int] | None:
    """The `[buffer]` or `[extern]` member at `start_offset` and where it ends, or None.

    `block_name` is the name Python binds it by, instead of the member's.
    """
    mask = mask_comments_and_strings(src)
    if (end := _find_top_level_semicolon(mask, start_offset)) is None:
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

    members = _parse_member_statement(
        stmt, start_offset, src, module, '<buffer declarator>', kind, allow_default=allow_default,
    )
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
        block=opts.get('block', False), source_member=member.name,
        emit_name=_synthesize_block_name(member.name) if kind is InterfaceKind.BUFFER else '',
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
        if arrayed and m.array:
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
        suffix = '[]' if arrayed else ''
        lines.append(f'{prefix}{quals}{direction} {m.type_name} {m.name}{m.array}{suffix};')
    return lines


def _emit_loose(decl: InterfaceDecl, keyword: str) -> list[str]:
    lines = []
    for m in decl.members:
        layout = f'layout({m.layout}) ' if m.layout else ''
        quals = ''.join(f'{q} ' for q in m.qualifiers)
        lines.append(f'{layout}{quals}{keyword} {m.type_name} {m.name}{m.array};')
    return lines


def _emit_block(decl: InterfaceDecl, keyword: str) -> list[str]:
    for m in decl.members:
        if m.layout or _is_image(m.type_name):
            raise TlangAttributeError(
                f"interface '{decl.name}' member '{m.name}': an image or a member with its own layout(...) can't "
                f"sit in a block -- declare it in a loose [uniforms] struct",
                SourceLocation(decl.module, m.line),
            )
    header = f'layout({decl.layout}) ' if decl.layout else ''
    lines = [f'{header}{keyword} {decl.emitted_name} {{']
    for m in decl.members:
        quals = ''.join(f'{q} ' for q in m.qualifiers)
        lines.append(f'    {quals}{m.type_name} {m.name}{m.array};')
    lines.append('};')
    return lines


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
    if decl.kind is InterfaceKind.UNIFORMS:
        return _emit_block(decl, 'uniform') if decl.block else _emit_loose(decl, 'uniform')
    return _emit_block(decl, 'buffer')  # InterfaceKind.BUFFER


class InterfaceTable:
    """A module's interfaces by name."""

    def __init__(self) -> None:
        self._decls: dict[str, InterfaceDecl] = {}

    def add(self, decl: InterfaceDecl) -> None:
        if (existing := self._decls.get(decl.name)) is not None:
            def hint(d: InterfaceDecl) -> str:
                return f" (the [buffer] shorthand handle for member '{d.source_member}')" if d.source_member else ''
            raise TlangAttributeError(
                f"interface '{decl.name}' is declared twice in this module "
                f"(first at {existing.location}{hint(existing)}, again at {decl.location}{hint(decl)})",
                decl.location,
            )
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
    'InterfaceKind', 'InterfaceMember', 'InterfaceDecl',
    'parse_struct_at', 'parse_declarator_at', 'location_span', 'member_locations', 'is_arrayed',
    'emit_glsl', 'InterfaceTable',
    'ExternConst', 'EXTERN_TYPES', 'check_extern_value', 'extern_literal', 'parse_extern_default',
    'parse_extern_precompile_list',
]
