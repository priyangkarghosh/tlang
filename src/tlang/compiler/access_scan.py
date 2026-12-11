# -------------------------------------------------------------
# @file          access_scan.py
# @description   Which buffer members and images a compute kernel's GLSL may write. The driver says
#                what a kernel uses but not how, so this scans the text. Unsure, it says write.
# @license       MIT
# -------------------------------------------------------------

import regex as re

from tlang.compiler.binding_registry import BLOCK_PATTERN, OPAQUE_PATTERN, OPAQUE_PREFIX_PATTERN
from tlang.compiler.dead_code import INSTANCE_TAIL_PATTERN
from tlang.compiler.glsl_scan import mask, match_brace, split_top_level, statement_field_names
from tlang.frontend.function_manager import FUNC_PATTERN

_ASSIGN = re.compile(r'\s*(?:(?:<<|>>|[-+*/%&|^])?=(?!=)|\+\+|--)')
_STEP_BEFORE = re.compile(r'(?:\+\+|--)\s*$')
_CALLEE = re.compile(r'([A-Za-z_]\w*)\s*$')
_MEMBER = re.compile(r'\s*\.\s*\w+')
_INDEX = re.compile(r'\s*(\[(?:[^\[\]]|(?1))*\])')
_IMAGE_READS = frozenset({'imageLoad', 'imageSize'})


def _call_around(text: str, pos: int) -> tuple[str, int] | None:
    """The function `pos` is directly an argument of, and which argument it is."""
    depth, arg = 0, 0
    for i in range(pos - 1, -1, -1):
        c = text[i]
        if c in ')]': depth += 1
        elif c in '([' and depth: depth -= 1
        elif c == '(':
            callee = _CALLEE.search(text, max(0, i - 80), i)
            return (callee.group(1), arg) if callee else None
        elif c in '[;{}': return None
        elif c == ',' and not depth: arg += 1
    return None


def _out_args(text: str) -> dict[str, set[int]]:
    """Per function defined in `text`, the arguments any overload of it may write."""
    outs: dict[str, set[int]] = {}
    for m in FUNC_PATTERN.finditer(text):
        for i, param in enumerate(m.group('params').split(',')):
            if {'out', 'inout'} & set(param.split()): outs.setdefault(m.group('name'), set()).add(i)
    return outs


def _is_write(text: str, start: int, end: int, outs: dict[str, set[int]]) -> bool:
    while (m := _INDEX.match(text, end) or _MEMBER.match(text, end)): end = m.end()
    if _ASSIGN.match(text, end) or _STEP_BEFORE.search(text, max(0, start - 8), start): return True
    if (call := _call_around(text, start)) is None: return False
    return call[0].startswith('atomic') or call[1] in outs.get(call[0], ())


def written_members(src: str) -> dict[str, set[str]]:
    """Per buffer block (its name in the GLSL), the members the code may write."""
    masked = mask(src)
    macros = ' '.join(m.group() for m in re.finditer(r'^[ \t]*#[ \t]*define\b.*', src, re.M))
    outs = _out_args(masked)
    found: dict[str, set[str]] = {}
    for block in BLOCK_PATTERN['buffer'].finditer(masked):
        close = match_brace(masked, block.end() - 1)
        if close is None or not (tail := INSTANCE_TAIL_PATTERN.match(masked, close + 1)): continue
        written = found.setdefault(block.group(3), set())
        instance, rest = tail.group(1), masked[tail.end():]
        for stmt in split_top_level(masked[block.end():close]):
            for member in statement_field_names(stmt):
                if instance: name = rf'\b{instance}\s*(?:\[[^\]]*\]\s*)?\.\s*{member}\b'
                else: name = rf'(?<!\.\s*)\b{member}\b'
                uses = re.finditer(name, rest)
                if re.search(name, macros) or any(_is_write(rest, *m.span(), outs) for m in uses):
                    written.add(member)
    return found


def written_images(src: str) -> set[str]:
    """The image uniforms the code may write."""
    masked = mask(src)
    found: set[str] = set()
    for m in OPAQUE_PATTERN['image'].finditer(masked):
        prefix, name = OPAQUE_PREFIX_PATTERN.search(masked, 0, m.start()), m.group(2)
        if 'readonly' in (prefix.group() if prefix else '') + m.group(): continue
        uses = re.finditer(rf'\b{name}\b', masked, pos=m.end())
        calls = (_call_around(masked, use.start()) for use in uses)
        if any(call is None or call[0] not in _IMAGE_READS for call in calls): found.add(name)
    return found


def scan_writes(src: str) -> tuple[dict[str, set[str]], set[str]]:
    return written_members(src), written_images(src)
