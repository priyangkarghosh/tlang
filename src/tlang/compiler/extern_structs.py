# -------------------------------------------------------------
# @file          extern_structs.py
# @description   `[extern] S name;` for a plain struct S declared earlier in the same module.
#                The host's value is a mapping of S's member names (nested mappings for
#                nested structs), such as a config's model_dump() or a dataclass's asdict().
#                The extern becomes `const S name = S(...);`, a compile-time constant like a
#                scalar extern.
# -------------------------------------------------------------

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import regex as re

from tlang.compiler.dead_code import _function_spans
from tlang.compiler.glsl_scan import mask, match_brace, split_top_level
from tlang.frontend.interface_registry import EXTERN_TYPES, check_extern_value, extern_literal

_STRUCT_PATTERN = re.compile(r'\bstruct\s+([A-Za-z_]\w*)\s*\{')
_MEMBER_PATTERN = re.compile(r'^\s*([A-Za-z_]\w*)\s+([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*$')


@dataclass(frozen=True)
class StructDef:
    name: str
    offset: int                              # where `struct` starts in the module text
    members: tuple[tuple[str, str], ...]     # (type, name) in declaration order
    unsupported: tuple[str, ...] = ()        # member statements that aren't `TYPE name[, name]`


def module_structs(text: str) -> dict[str, StructDef]:
    """Every top-level plain struct of a module's text, by name."""
    masked = mask(text)
    structs: dict[str, StructDef] = {}
    for m in _STRUCT_PATTERN.finditer(masked):
        if masked.count('{', 0, m.start()) != masked.count('}', 0, m.start()): continue
        close = match_brace(masked, m.end() - 1)
        if close is None: continue
        members, unsupported = [], []
        for statement in split_top_level(masked[m.end():close]):
            if not statement.strip(): continue
            if (member := _MEMBER_PATTERN.match(statement)) is None:
                unsupported.append(' '.join(statement.split()))
                continue
            type_name, names = member.groups()
            members += [(type_name, name.strip()) for name in names.split(',')]
        structs[m.group(1)] = StructDef(m.group(1), m.start(), tuple(members), tuple(unsupported))
    return structs


def struct_literal(type_name: str, value: Any, structs: Mapping[str, StructDef], path: str) -> str:
    """`S(...)` for `value`, read member by member. Raises ValueError naming the member at fault."""
    struct = structs[type_name]
    if struct.unsupported:
        raise ValueError(f"struct {type_name} has members an [extern] can't fill: {'; '.join(struct.unsupported)} "
                         f"(only {', '.join(sorted(EXTERN_TYPES))} and structs, one per name, no arrays)")
    if not isinstance(value, Mapping):
        raise ValueError(f"'{path}' expects a mapping of {type_name}'s members (a config's model_dump(), a "
                         f"dataclass's asdict()), got {type(value).__name__}")
    parts = []
    for member_type, member in struct.members:
        where = f'{path}.{member}'
        if member not in value: raise ValueError(f"'{where}' is missing from the mapping given")
        item = value[member]
        if member_type in EXTERN_TYPES:
            if (bad := check_extern_value(member_type, item)) is not None:
                raise ValueError(f"'{where}' ({member_type}) expects {bad}")
            parts.append(extern_literal(member_type, item))
        elif member_type in structs and structs[member_type].offset < struct.offset:
            parts.append(struct_literal(member_type, item, structs, where))
        else:
            raise ValueError(f"'{where}' has type '{member_type}', which is neither {', '.join(sorted(EXTERN_TYPES))} "
                             f"nor a struct declared earlier in this module")
    return f"{type_name}({', '.join(parts)})"


_CONST_PATTERN = re.compile(r'\bconst\s+([A-Za-z_]\w*)\s+([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\s*\(')
_BEFORE_NAME = re.compile(r'(?:([A-Za-z_]\w*)(?:\s*\[[^\]]*\])*\s+|,\s*)$')  # a type, or a declarator's comma
_STATEMENTS = frozenset({'return', 'case', 'else'})
_STEP_PATTERN = re.compile(r'\s*\.\s*([A-Za-z_]\w*)')
_LITERALS = {
    'bool': re.compile(r'(?:true|false)$'),
    'int': re.compile(r'-?\d+$'),
    'uint': re.compile(r'\d+u$'),
    'float': re.compile(r'-?(?:\d+\.\d*(?:e[+-]?\d+)?|\d+e[+-]?\d+)$'),
}


def _constructor_leaves(text: str, start: int, struct: StructDef, structs: Mapping[str, StructDef],
                        prefix: tuple[str, ...]) -> dict[tuple[str, ...], str] | None:
    """Member path -> literal text of the constructor whose '(' is at `start`, or None when it
    isn't plain literals and nested constructors of known structs, one per member."""
    depth, args, cursor = 0, [], start + 1
    for i in range(start + 1, len(text)):
        c = text[i]
        if c == '(': depth += 1
        elif c == ')' and depth: depth -= 1
        elif (c == ',' and not depth) or c == ')':
            args.append((cursor, i))
            cursor = i + 1
            if c == ')': break
    else:
        return None
    if len(args) != len(struct.members): return None

    leaves: dict[tuple[str, ...], str] = {}
    for (member_type, member), (a, b) in zip(struct.members, args):
        arg = text[a:b].strip()
        path = (*prefix, member)
        if member_type in structs:
            nested = re.match(rf'{member_type}\s*\(', arg)
            if nested is None: return None
            inner = _constructor_leaves(text, a + (len(text[a:b]) - len(text[a:b].lstrip())) + nested.end() - 1,
                                        structs[member_type], structs, path)
            if inner is None: return None
            leaves.update(inner)
        else:
            # only its member's own type: `S(1)` makes a float member 1.0, which `1` isn't
            if not (literal := _LITERALS.get(member_type)) or not literal.match(arg): return None
            leaves[path] = arg if not arg.startswith('-') else f'({arg})'
    return leaves


def _shadowed_spans(masked: str, names: Mapping[str, int]) -> dict[str, list[tuple[int, int]]]:
    """Per name, the functions with a parameter or a local of that name. `names` gives where
    each constant is declared."""
    words = '|'.join(map(re.escape, names))
    found = []
    for m in re.finditer(rf'(?<![\w.])({words})\s*(?:\[[^\]]*\]\s*)*([=;,)])', masked):
        before = _BEFORE_NAME.search(masked, max(0, m.start() - 80), m.start())
        if before is None or m.start() == names[m.group(1)]: continue
        if before.group(1) not in _STATEMENTS if before.group(1) else m.group(2) in '=;':
            found.append((m.group(1), m.start()))
    if not found: return {}

    functions = _function_spans(masked) or [('', 0, len(masked), 0, len(masked))]
    spans: dict[str, list[tuple[int, int]]] = {}
    for name, at in found:
        spans.setdefault(name, []).extend((start, end) for _, start, end, *_ in functions if start <= at < end)
    return spans


def inline_extern_structs(src: str) -> str:
    """Replace every `name.member[.member...]` read of a struct constant built from literals (what
    `[extern] S name;` emits) with the member's literal, so it is a constant integral expression
    where GLSL wants one (array sizes): a member of a const struct is not one to every driver."""
    masked = mask(src)
    structs = module_structs(src)
    if not structs: return src

    leaves: dict[str, dict[tuple[str, ...], str]] = {}
    declared: dict[str, int] = {}
    for m in _CONST_PATTERN.finditer(masked):
        type_name, name, ctor = m.groups()
        if type_name != ctor or type_name not in structs: continue
        if masked.count('{', 0, m.start()) != masked.count('}', 0, m.start()): continue  # a local
        found = _constructor_leaves(masked, m.end() - 1, structs[type_name], structs, ())
        if found is not None: leaves[name], declared[name] = found, m.start(2)
    if not leaves: return src

    shadowed = _shadowed_spans(masked, declared)
    access = re.compile(rf'(?<![\w.])({"|".join(map(re.escape, leaves))})\b((?:\s*\.\s*[A-Za-z_]\w*)+)')
    edits = []
    for m in access.finditer(masked):
        if any(a <= m.start() < b for a, b in shadowed.get(m.group(1), ())): continue
        steps = list(_STEP_PATTERN.finditer(masked, m.start(2), m.end(2)))
        path = tuple(step.group(1) for step in steps)
        table = leaves[m.group(1)]
        for n in range(len(path), 0, -1):  # the longest prefix that is a leaf; a scalar's swizzle stays
            if path[:n] in table:
                edits.append((m.start(), steps[n - 1].end(), table[path[:n]]))
                break

    out, cursor = [], 0
    for start, end, text in edits:
        out += [src[cursor:start], text]
        cursor = end
    out.append(src[cursor:])
    return ''.join(out)
