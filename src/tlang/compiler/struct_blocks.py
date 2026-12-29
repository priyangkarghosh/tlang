# -------------------------------------------------------------
# @file          struct_blocks.py
# @description   `[buffer] S name;` where S ends in a runtime-sized array, which GLSL allows only a
#                block to have. The block takes the members of S, and S goes:
#                `layout(std430) buffer tlang_blkname { uint count; uvec4 items[]; } name;`
# @license       MIT
# -------------------------------------------------------------

import regex as re

from tlang.compiler.declarations import BLOCK_PATTERN
from tlang.compiler.glsl_scan import FIELD_QUALIFIER_WORDS, mask, match_brace, splice, statements

_STRUCT_PATTERN = re.compile(r'\bstruct\s+([A-Za-z_]\w*)\s*\{')
_RUNTIME_ARRAY_PATTERN = re.compile(r'\[\s*\]\s*$')
_SHORTHAND_MEMBER_PATTERN = re.compile(r'^\s*((?:\w+\s+)*?)([A-Za-z_]\w*)\s+([A-Za-z_]\w*)\s*$')
_CLOSE_PATTERN = re.compile(r'\s*;')
_COMMENT_PATTERN = re.compile(r'//[^\n]*|/\*.*?\*/', re.S)


def _depth_at(masked: str, offset: int) -> int:
    return masked.count('{', 0, offset) - masked.count('}', 0, offset)


def _runtime_structs(src: str, masked: str) -> tuple[dict[str, list[str]], list[tuple[int, int]]]:
    """The members of each struct that ends in a runtime-sized array, and where it is."""
    structs: dict[str, list[str]] = {}
    spans: list[tuple[int, int]] = []

    for m in _STRUCT_PATTERN.finditer(masked):
        if _depth_at(masked, m.start()) != 0: continue
        open_brace = m.end() - 1
        if (close_brace := match_brace(masked, open_brace)) is None: continue
        if not (tail := _CLOSE_PATTERN.match(masked, close_brace + 1)): continue

        body = masked[open_brace + 1:close_brace]
        members, start = [], open_brace + 1
        for stmt in statements(body):
            # without comments, as they go on one line, which a `//` would end
            member = _COMMENT_PATTERN.sub(' ', src[start:start + len(stmt)])
            if member.strip(): members.append(' '.join(member.split()))
            start += len(stmt) + 1

        if not members or not _RUNTIME_ARRAY_PATTERN.search(mask(members[-1])): continue
        structs[m.group(1)] = members
        spans.append((m.start(), tail.end()))

    return structs, spans


def expand_struct_buffers(src: str) -> str:
    """Gives each block of such a struct the struct's members, and blanks the struct."""
    masked = mask(src)
    structs, spans = _runtime_structs(src, masked)
    if not structs: return src

    edits: list[tuple[int, int, str]] = [(a, b, '') for a, b in spans]

    for m in BLOCK_PATTERN['buffer'].finditer(masked):
        open_brace = m.end() - 1
        if (close_brace := match_brace(masked, open_brace)) is None: continue
        if not (tail := _CLOSE_PATTERN.match(masked, close_brace + 1)): continue

        members = [s for s in statements(masked[open_brace + 1:close_brace]) if s.strip()]
        if len(members) != 1: continue
        if not (member := _SHORTHAND_MEMBER_PATTERN.match(members[0])): continue
        qualifiers, type_name, instance = member.groups()
        if type_name not in structs: continue
        if any(q not in FIELD_QUALIFIER_WORDS for q in qualifiers.split()): continue

        prefix = ' '.join(qualifiers.split())
        fields = ' '.join(f'{prefix} {s};'.lstrip() for s in structs[type_name])
        body = src[open_brace + 1:close_brace]
        lead = body[:len(body) - len(body.lstrip())]
        trail = body[len(body.rstrip()):]
        edits.append((open_brace + 1, tail.end(), f'{lead}{fields}{trail}}} {instance};'))

    return splice(src, edits)
