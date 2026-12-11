# -------------------------------------------------------------
# @file          access_scan.py
# @description   Which buffer members and images a kernel may write, by scanning its GLSL.
#                Unsure, it says write.
# @license       MIT
# -------------------------------------------------------------

from collections.abc import Iterable

import regex as re

from tlang.compiler.binding_registry import BLOCK_PATTERN, OPAQUE_PATTERN, OPAQUE_PREFIX_PATTERN
from tlang.compiler.dead_code import INSTANCE_TAIL_PATTERN
from tlang.compiler.glsl_scan import mask, macro_bodies, match_brace, split_top_level, statement_field_names
from tlang.frontend.function_manager import FUNC_PATTERN

_MAX_MACRO_ARGS = 32
_ASSIGN = re.compile(r'\s*(?:(?:<<|>>|[-+*/%&|^])?=(?!=)|\+\+|--)')
_STEP_BEFORE = re.compile(r'(?:\+\+|--)\s*$')
_CALLEE = re.compile(r'([A-Za-z_]\w*)\s*$')
_MEMBER = re.compile(r'\s*\.\s*\w+')
_INDEX = re.compile(r'\s*(\[(?:[^\[\]]|(?1))*\])')
_PARENTHESES = re.compile(r'(?<![\w\s])\s*\(\s*$'), re.compile(r'\s*\)')
_IMAGE_READS = frozenset({'imageLoad', 'imageSize'})
# the arguments GLSL's own functions write
_BUILTIN_OUTS = {
    'modf': {1}, 'frexp': {1}, 'uaddCarry': {2}, 'usubBorrow': {2}, 'umulExtended': {2, 3}, 'imulExtended': {2, 3},
}


def _call_around(text: str, pos: int) -> tuple[str, int] | None:
    """The call that `pos` is an argument of, and which argument."""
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


def _out_args(text: str, macros: Iterable[str]) -> dict[str, set[int]]:
    """The arguments each function may write. A macro may write any of its own."""
    outs = {name: set(args) for name, args in _BUILTIN_OUTS.items()}
    outs.update((name, set(range(_MAX_MACRO_ARGS))) for name in macros)
    for m in FUNC_PATTERN.finditer(text):
        for i, param in enumerate(m.group('params').split(',')):
            if {'out', 'inout'} & set(param.split()): outs.setdefault(m.group('name'), set()).add(i)
    return outs


def _is_write(text: str, start: int, end: int, outs: dict[str, set[int]]) -> bool:
    while True:
        if (m := _INDEX.match(text, end) or _MEMBER.match(text, end)): end = m.end()
        elif (a := _PARENTHESES[0].search(text, max(0, start - 8), start)) and (b := _PARENTHESES[1].match(text, end)):
            start, end = a.start(), b.end()
        else: break
    if _ASSIGN.match(text, end) or _STEP_BEFORE.search(text, max(0, start - 8), start): return True
    if (call := _call_around(text, start)) is None: return False
    return call[0].startswith('atomic') or call[1] in outs.get(call[0], ())


def written_members(src: str) -> dict[str, set[str]]:
    """The members of each buffer block that may be written."""
    masked = mask(src)
    bodies = macro_bodies(src)
    macros = ' '.join(bodies.values())
    outs = _out_args(masked, bodies)
    found: dict[str, set[str]] = {}
    for block in BLOCK_PATTERN['buffer'].finditer(masked):
        close = match_brace(masked, block.end() - 1)
        if close is None or not (tail := INSTANCE_TAIL_PATTERN.match(masked, close + 1)): continue
        written = found.setdefault(block.group(3), set())
        instance, rest = tail.group(1), masked[tail.end():]
        for stmt in split_top_level(masked[block.end():close]):
            for member in statement_field_names(stmt):
                if instance: name = rf'\b{instance}\s*(?:(\[(?:[^\[\]]|(?1))*\])\s*)?\.\s*{member}\b'
                else: name = rf'(?<!\.\s*)\b{member}\b'
                uses = re.finditer(name, rest)
                if re.search(name, macros) or any(_is_write(rest, *m.span(), outs) for m in uses):
                    written.add(member)
    return found


def written_images(src: str) -> set[str]:
    """The images that may be written."""
    masked = mask(src)
    macros = ' '.join(macro_bodies(src).values())
    found: set[str] = set()
    for m in OPAQUE_PATTERN['image'].finditer(masked):
        prefix, name = OPAQUE_PREFIX_PATTERN.search(masked, 0, m.start()), m.group(2)
        if 'readonly' in (prefix.group() if prefix else '') + m.group(): continue
        if re.search(rf'\b{name}\b', macros): found.add(name)
        uses = re.finditer(rf'\b{name}\b', masked, pos=m.end())
        calls = (_call_around(masked, use.start()) for use in uses)
        if any(call is None or call[0] not in _IMAGE_READS for call in calls): found.add(name)
    return found


def scan_writes(src: str) -> tuple[dict[str, set[str]], set[str]]:
    return written_members(src), written_images(src)
