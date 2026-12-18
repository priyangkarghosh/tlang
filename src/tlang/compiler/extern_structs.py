# -------------------------------------------------------------
# @file          extern_structs.py
# @description   `[extern] S name;` for a struct S: the host's mapping, or object, becomes
#                `const S name = S(...);`.
# @license       MIT
# -------------------------------------------------------------

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import regex as re

from tlang.compiler.glsl_scan import function_spans, mask, match_brace, redeclared, splice, statements
from tlang.frontend.interface_registry import EXTERN_TYPES, check_extern_value, extern_literal

_STRUCT_PATTERN = re.compile(r'\bstruct\s+([A-Za-z_]\w*)\s*\{')
_MEMBER_PATTERN = re.compile(r'^\s*([A-Za-z_]\w*)\s+([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*$')


@dataclass(frozen=True)
class StructDef:
    name: str
    offset: int  # where `struct` starts
    members: tuple[tuple[str, str], ...]  # type and name
    unsupported: tuple[str, ...] = ()  # statements that aren't `TYPE name;`


def module_structs(text: str) -> dict[str, StructDef]:
    """The structs of a module, by name."""
    masked = mask(text)
    structs: dict[str, StructDef] = {}
    for m in _STRUCT_PATTERN.finditer(masked):
        if masked.count('{', 0, m.start()) != masked.count('}', 0, m.start()): continue
        close = match_brace(masked, m.end() - 1)
        if close is None: continue
        members, unsupported = [], []
        for statement in statements(masked[m.end():close]):
            if not statement.strip(): continue
            if (member := _MEMBER_PATTERN.match(statement)) is None:
                unsupported.append(' '.join(statement.split()))
                continue
            type_name, names = member.groups()
            members += [(type_name, name.strip()) for name in names.split(',')]
        structs[m.group(1)] = StructDef(m.group(1), m.start(), tuple(members), tuple(unsupported))
    return structs


def _member_of(value: Any, member: str, where: str) -> Any:
    """A member of a mapping, or an attribute of any other object."""
    if isinstance(value, Mapping):
        if member not in value: raise ValueError(f"'{where}' is missing from the mapping given")
        return value[member]
    if not hasattr(value, member):
        given = type(value).__name__
        raise ValueError(f"'{where}' is missing: the {given} given has no attribute '{member}'")
    return getattr(value, member)


def struct_values(
    type_name: str, value: Any, structs: Mapping[str, StructDef], path: str,
) -> dict[str, Any]:
    """S's members of `value`, as a dict. Raises ValueError with the member it doesn't fit.

    `value` is a mapping, or an object with an attribute of each member, such as a dataclass.
    What else it has is ignored.
    """
    struct = structs[type_name]
    scalars = ', '.join(sorted(EXTERN_TYPES))
    if struct.unsupported:
        raise ValueError(f"struct {type_name} has members an [extern] can't fill: "
                         f"{'; '.join(struct.unsupported)} (only {scalars} and structs, one per "
                         f"name, no arrays)")
    values: dict[str, Any] = {}
    for member_type, member in struct.members:
        where = f'{path}.{member}'
        item = _member_of(value, member, where)
        if member_type in EXTERN_TYPES:
            if (bad := check_extern_value(member_type, item)) is not None:
                raise ValueError(f"'{where}' ({member_type}) expects {bad}")
            values[member] = item
        elif member_type in structs and structs[member_type].offset < struct.offset:
            values[member] = struct_values(member_type, item, structs, where)
        else:
            raise ValueError(f"'{where}' has type '{member_type}', which is neither {scalars} nor "
                             f"a struct declared earlier in this module")
    return values


def struct_literal(
    type_name: str, values: Mapping[str, Any], structs: Mapping[str, StructDef],
) -> str:
    """The call of S, of the members that `struct_values` gave."""
    parts = []
    for member_type, member in structs[type_name].members:
        item = values[member]
        if member_type in EXTERN_TYPES: parts.append(extern_literal(member_type, item))
        else: parts.append(struct_literal(member_type, item, structs))
    return f"{type_name}({', '.join(parts)})"


_CONST_PATTERN = re.compile(r'\bconst\s+([A-Za-z_]\w*)\s+([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\s*\(')
_STEP_PATTERN = re.compile(r'\s*\.\s*([A-Za-z_]\w*)')
_LITERALS = {
    'bool': re.compile(r'(?:true|false)$'),
    'int': re.compile(r'-?\d+$'),
    'uint': re.compile(r'\d+u$'),
    'float': re.compile(r'-?(?:\d+\.\d*(?:e[+-]?\d+)?|\d+e[+-]?\d+)$'),
}


def _constructor_leaves(text: str, start: int, struct: StructDef, structs: Mapping[str, StructDef],
                        prefix: tuple[str, ...]) -> dict[tuple[str, ...], str] | None:
    """The literal of each member of the constructor at `start`, or None if one isn't a literal."""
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
            # `S(1)` makes a float member 1.0, which `1` isn't
            if not (literal := _LITERALS.get(member_type)) or not literal.match(arg): return None
            leaves[path] = arg if not arg.startswith('-') else f'({arg})'
    return leaves


def _shadowed_spans(masked: str, names: Mapping[str, int]) -> dict[str, list[tuple[int, int]]]:
    """Where the functions are that declare a name of `names` again."""
    found = [(name, at) for name, at in redeclared(masked, names) if at != names[name]]
    if not found: return {}

    functions = function_spans(masked) or [('', 0, len(masked), 0, len(masked))]
    spans: dict[str, list[tuple[int, int]]] = {}
    for name, at in found:
        spans.setdefault(name, []).extend((start, end) for _, start, end, *_ in functions if start <= at < end)
    return spans


def inline_extern_structs(src: str) -> str:
    """Replaces each read of such a constant's member by its literal.

    A member of a const struct is not a constant to every driver, as for an array's size.
    """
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
        for n in range(len(path), 0, -1):  # the longest first, as the rest may be a swizzle
            if path[:n] in table:
                edits.append((m.start(), steps[n - 1].end(), table[path[:n]]))
                break

    return splice(src, edits)
