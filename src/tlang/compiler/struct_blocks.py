# -------------------------------------------------------------
# @file          struct_blocks.py
# @description   Buffers declared from a plain struct that ends in a runtime-sized array.
#                GLSL allows a runtime-sized array only as a buffer block's last member, so
#                `struct S { uint count; uvec4 items[]; };` is not GLSL on its own. tlang lets
#                it be written in the structs part of a file anyway and declared as a buffer
#                with the shorthand, `[buffer] S name;`. At link time, when the whole unit's
#                text is known (the struct may come from an [include]d module), every such
#                struct definition is blanked and every shorthand block holding one is
#                rewritten to the block of the struct's members with the instance `name`:
#                `layout(std430) buffer name__blk { uint count; uvec4 items[]; } name;`.
#                Code reads it as `name.count`, the same as a buffer of a struct without a
#                runtime-sized array, and Python binds it by `name`, the shorthand's handle.
# -------------------------------------------------------------

import regex as re

from tlang.compiler.binding_registry import BLOCK_PATTERN
from tlang.compiler.glsl_scan import FIELD_QUALIFIER_WORDS, mask, match_brace, split_top_level

_STRUCT_PATTERN = re.compile(r'\bstruct\s+([A-Za-z_]\w*)\s*\{')
_RUNTIME_ARRAY_PATTERN = re.compile(r'\[\s*\]\s*$')
_SHORTHAND_MEMBER_PATTERN = re.compile(r'^\s*((?:\w+\s+)*?)([A-Za-z_]\w*)\s+([A-Za-z_]\w*)\s*$')
_CLOSE_PATTERN = re.compile(r'\s*;')
_COMMENT_PATTERN = re.compile(r'//[^\n]*|/\*.*?\*/', re.S)


def _depth_at(masked: str, offset: int) -> int:
    return masked.count('{', 0, offset) - masked.count('}', 0, offset)


def _runtime_structs(src: str, masked: str) -> tuple[dict[str, list[str]], list[tuple[int, int]]]:
    """Top-level plain structs whose last member is a runtime-sized array: name -> member
    statements as written, and the spans of their definitions (through the ';')."""
    structs: dict[str, list[str]] = {}
    spans: list[tuple[int, int]] = []

    for m in _STRUCT_PATTERN.finditer(masked):
        if _depth_at(masked, m.start()) != 0: continue
        open_brace = m.end() - 1
        if (close_brace := match_brace(masked, open_brace)) is None: continue
        if not (tail := _CLOSE_PATTERN.match(masked, close_brace + 1)): continue

        body = masked[open_brace + 1:close_brace]
        offsets, cursor = [], 0
        for stmt in split_top_level(body):
            offsets.append((cursor, cursor + len(stmt)))
            cursor += len(stmt) + 1
        # members as written, without their comments: they are joined onto one line, where a `//` would end it
        statements = [_COMMENT_PATTERN.sub(' ', src[open_brace + 1 + a:open_brace + 1 + b]).strip() for a, b in offsets]
        statements = [s for s in statements if s]

        if not statements or not _RUNTIME_ARRAY_PATTERN.search(mask(statements[-1])): continue
        structs[m.group(1)] = [' '.join(s.split()) for s in statements]
        spans.append((m.start(), tail.end()))

    return structs, spans


def expand_struct_buffers(src: str) -> str:
    """Rewrite `[buffer] S name;` blocks whose S ends in a runtime-sized array into the block of
    S's members with the instance `name`, and blank every such struct's definition. Line
    count is kept, so #line-based diagnostics stay accurate."""
    masked = mask(src)
    structs, spans = _runtime_structs(src, masked)
    if not structs: return src

    edits: list[tuple[int, int, str]] = [(a, b, '\n' * src.count('\n', a, b)) for a, b in spans]

    for m in BLOCK_PATTERN['buffer'].finditer(masked):
        open_brace = m.end() - 1
        if (close_brace := match_brace(masked, open_brace)) is None: continue
        if not (tail := _CLOSE_PATTERN.match(masked, close_brace + 1)): continue

        statements = [s for s in split_top_level(masked[open_brace + 1:close_brace]) if s.strip()]
        if len(statements) != 1: continue
        if not (member := _SHORTHAND_MEMBER_PATTERN.match(statements[0])): continue
        qualifiers, type_name, instance = member.groups()
        if type_name not in structs: continue
        if any(q not in FIELD_QUALIFIER_WORDS for q in qualifiers.split()): continue

        prefix = ' '.join(qualifiers.split())
        fields = ' '.join(f'{prefix} {s};'.lstrip() for s in structs[type_name])
        body = src[open_brace + 1:close_brace]
        lead = body[:len(body) - len(body.lstrip())]
        trail = body[len(body.rstrip()):]
        edits.append((open_brace + 1, tail.end(), f'{lead}{fields}{trail}}} {instance};'))

    out, cursor = [], 0
    for start, end, text in sorted(edits):
        out.append(src[cursor:start])
        out.append(text)
        cursor = end
    out.append(src[cursor:])
    return ''.join(out)
