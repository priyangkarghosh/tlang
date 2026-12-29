# -------------------------------------------------------------
# @file          access_scan.py
# @description   Which buffer members and images a kernel or program may write. The driver can't say, so
#                this scans the GLSL.
# @license       MIT
# -------------------------------------------------------------

import logging
from collections.abc import Iterable

import regex as re

from tlang.compiler.declarations import BLOCK_PATTERN, OPAQUE_PATTERN, OPAQUE_PREFIX_PATTERN
from tlang.compiler.dead_code import INSTANCE_TAIL_PATTERN
from tlang.compiler.glsl_scan import (
    macro_bodies, mask, match_brace, statements, statement_field_names,
)

logger = logging.getLogger(__name__)

# per buffer block, whether each member may be written. then the images that may be
Writes = tuple[dict[str, dict[str, bool]], list[str]]

_ASSIGN = re.compile(r'\s*(?:(?:<<|>>|[-+*/%&|^])?=(?!=)|\+\+|--)')
_WORD = re.compile(r'\s*[A-Za-z_]')
_IDENT = re.compile(r'[A-Za-z_]\w*')
_CALLEE = re.compile(r'([A-Za-z_]\w*)\s*$')
_MEMBER = re.compile(r'\s*\.\s*\w+')
_INDEX = re.compile(r'\s*(?P<ix>\[(?:[^\[\]]|(?&ix))*\])')
_CLOSE = re.compile(r'\s*\)')
_READONLY = re.compile(r'\breadonly\b')
_IMAGE_READS = frozenset({'imageLoad', 'imageSize'})
_CONTROL_WORDS = frozenset({
    'return', 'else', 'do', 'case', 'break', 'continue', 'discard', 'struct', 'layout',
})
_DECL_QUALIFIERS = frozenset({
    'const', 'in', 'out', 'inout', 'highp', 'mediump', 'lowp', 'precise', 'invariant',
    'flat', 'smooth', 'noperspective', 'centroid', 'sample', 'patch', 'shared',
})

_OUT = re.compile(r'\b(?:out|inout)\b')
_PARAMS = re.compile(r'\b(\w+)\s*(?P<args>\((?:[^()]|(?&args))*\))')
_COMMA = re.compile(r'(?P<args>\((?:[^()]|(?&args))*\))|,')
# GLSL's own functions that write an argument
_BUILTIN_OUTS = {
    'modf': {1}, 'frexp': {1}, 'uaddCarry': {2}, 'usubBorrow': {2}, 'umulExtended': {2, 3},
    'imulExtended': {2, 3},
}


class _Source:
    """A kernel's GLSL, and what of it may write an argument."""

    def __init__(self, src: str) -> None:
        self.text = mask(src)
        self.macros = macro_bodies(src)
        self.macro_text = ' '.join(self.macros.values())

        self.outs = {name: set(args) for name, args in _BUILTIN_OUTS.items()}
        for m in _PARAMS.finditer(self.text):
            params = m.group('args')[1:-1]
            for out in _OUT.finditer(params):
                i = sum(c.group() == ',' for c in _COMMA.finditer(params, 0, out.start()))
                self.outs.setdefault(m.group(1), set()).add(i)

    def in_macro(self, name: str) -> bool:
        # `##` can make any name
        return '##' in self.macro_text or bool(re.search(rf'\b{name}\b', self.macro_text))

    def is_write(self, start: int, end: int) -> bool:
        """Whether the code may write the variable named at `start` to `end`."""
        text = self.text
        while True:
            while m := _INDEX.match(text, end) or _MEMBER.match(text, end): end = m.end()
            start = _skip_back(text, start)
            if _ASSIGN.match(text, end) or text.endswith(('++', '--'), 0, start): return True

            # a macro can be the `=` or the `++`
            word = _CALLEE.search(text, max(0, start - 80), start)
            if _WORD.match(text, end) or word and word.group(1) in self.macros: return True

            # `(data[i]).x = 1.0`
            close = _CLOSE.match(text, end)
            if not close or text[start - 1] != '(': break
            if _CALLEE.search(text, max(0, start - 80), start - 1): break
            start, end = start - 1, close.end()

        if (call := _call_around(text, start)) is None: return False
        callee, arg = call
        if callee.startswith('atomic') or callee in self.macros or arg in self.outs.get(callee, ()):
            return True
        # a macro for `out` hides which arguments are
        return bool(_OUT.search(self.macro_text))


def _skip_back(text: str, pos: int) -> int:
    while pos and text[pos - 1].isspace(): pos -= 1
    return pos


def _call_around(text: str, pos: int) -> tuple[str, int] | None:
    # the call `pos` is directly an argument of, and which one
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


_BLOCK_WORDS = frozenset({'else', 'do'})


def _enclosing_brace_end(text: str, pos: int) -> int | None:
    # matching `}` of the code block `{` that encloses `pos`, or None in structs/blocks/file scope
    depth = 0
    for i in range(pos - 1, -1, -1):
        c = text[i]
        if c == '}': depth += 1
        elif c == '{':
            if depth: depth -= 1
            else:
                prev = _skip_back(text, i)
                if prev and (text[prev - 1].isalnum() or text[prev - 1] == '_'):
                    word = _CALLEE.search(text, max(0, prev - 32), prev)
                    if not word or word.group(1) not in _BLOCK_WORDS: return None
                return match_brace(text, i)
    return None


def _declared_in_statement(text: str, start: int, end: int, macros: set[str]) -> list[tuple[str, int]]:
    # `(name, pos)` of each variable declared by `text[start:end]`, or empty if not a declaration
    pos = start
    n = end
    while pos < n and text[pos].isspace(): pos += 1
    while m := _IDENT.match(text, pos):
        word = m.group()
        if word not in _DECL_QUALIFIERS: break
        pos = m.end()
        while pos < n and text[pos].isspace(): pos += 1
    type_m = _IDENT.match(text, pos)
    if not type_m: return []
    type_name = type_m.group()
    if type_name in _CONTROL_WORDS or type_name in macros: return []
    pos = type_m.end()
    while m := _INDEX.match(text, pos): pos = m.end()
    if pos >= n or (pos == type_m.end() and not text[pos].isspace()): return []
    while pos < n and text[pos].isspace(): pos += 1
    first = _IDENT.match(text, pos)
    if not first: return []

    declared: list[tuple[str, int]] = []
    depth = 0
    expect_name = True
    while pos < n:
        if expect_name:
            while pos < n and text[pos].isspace(): pos += 1
            if (m := _IDENT.match(text, pos)) is not None:
                declared.append((m.group(), m.start()))
                pos = m.end()
            expect_name = False
            continue
        c = text[pos]
        if c in '([': depth += 1
        elif c in ')]' and depth: depth -= 1
        elif c == ',' and not depth: expect_name = True
        pos += 1
    return declared


def _for_scope_end(text: str, lparen: int) -> int | None:
    # end of a `for (...)` loop's header and body, or None if `(` isn't a `for`
    m = _CALLEE.search(text, max(0, lparen - 16), lparen)
    if not m or m.group(1) != 'for': return None
    depth = 1
    pos = lparen + 1
    n = len(text)
    while pos < n and depth:
        c = text[pos]
        if c == '(': depth += 1
        elif c == ')': depth -= 1
        pos += 1
    if depth: return None
    while pos < n and text[pos].isspace(): pos += 1
    if pos >= n: return None
    if text[pos] == '{': return match_brace(text, pos)
    depth = 0
    while pos < n:
        c = text[pos]
        if c in '([': depth += 1
        elif c in ')]' and depth: depth -= 1
        elif c == ';' and not depth: return pos + 1
        pos += 1
    return None


def _local_shadow_spans(text: str, member: str, pos: int, macros: set[str]) -> list[tuple[int, int]]:
    """`(start, end)` ranges where a local declaration or parameter shadows `member`."""
    spans: list[tuple[int, int]] = []
    # function parameters: `Type member` inside a function's `(...) {` header
    for m in _PARAMS.finditer(text, pos):
        body_start = m.end()
        while body_start < len(text) and text[body_start].isspace(): body_start += 1
        if body_start >= len(text) or text[body_start] != '{': continue
        body_end = match_brace(text, body_start)
        if body_end is None: continue
        params = m.group('args')[1:-1]
        if not re.search(rf'\b{member}\b', params): continue
        p0 = m.start('args') + 1
        depth = 0
        seg = p0
        for i in range(p0, m.end('args')):
            c = text[i] if i < m.end('args') - 1 else ','
            if c in '([': depth += 1
            elif c in ')]' and depth: depth -= 1
            elif c == ',' and not depth:
                for name, _ in _declared_in_statement(text, seg, i, macros):
                    if name == member: spans.append((body_start, body_end))
                seg = i + 1

    # local declarations inside blocks or `for (...)` headers: `Type ..., member = ...;`
    for use in re.finditer(rf'(?<!\.\s*)\b{member}\b', text, pos=pos):
        start = use.start()
        if any(lo <= start < hi for lo, hi in spans): continue
        brace_end = _enclosing_brace_end(text, start)
        if brace_end is None: continue
        depth = 0
        stmt_start: int | None = None
        scope_end = brace_end
        for i in range(start - 1, -1, -1):
            c = text[i]
            if c in ')]': depth += 1
            elif c in '([':
                if depth: depth -= 1
                else:
                    if c == '(' and (for_end := _for_scope_end(text, i)) is not None:
                        stmt_start = i + 1
                        scope_end = for_end
                    break
            elif c in ';{}' and not depth:
                stmt_start = i + 1
                break
        if stmt_start is None: continue
        depth = 0
        stmt_end = use.end()
        for i in range(use.end(), scope_end):
            c = text[i]
            if c in '([': depth += 1
            elif c in ')]' and depth: depth -= 1
            elif c in ';{}' and not depth:
                stmt_end = i
                break
        for name, decl_pos in _declared_in_statement(text, stmt_start, stmt_end, macros):
            if name == member and decl_pos == start:
                spans.append((start, scope_end))
                break
    return spans


def _field_path(text: str, pos: int, macros: set[str]) -> list[str]:
    # consecutive `.field` accesses before any `[` or macro expansion
    fields: list[str] = []
    while m := _MEMBER.match(text, pos):
        field = m.group().lstrip().lstrip('.').lstrip()
        if field in macros: break
        fields.append(field)
        pos = m.end()
    return fields


def _written_members(source: _Source) -> dict[str, dict[str, bool]]:
    found: dict[str, dict[str, bool]] = {}
    has_paste = '##' in source.macro_text
    macro_names = set(source.macros)
    for block in BLOCK_PATTERN['buffer'].finditer(source.text):
        close = match_brace(source.text, block.end() - 1)
        tail = close and INSTANCE_TAIL_PATTERN.match(source.text, close + 1)
        if not tail: continue
        written, instance = found.setdefault(block.group(3), {}), tail.group(1)

        # a macro may declare members, which can't be seen here
        declared = _INDEX.sub('', source.text[block.end():close])
        written |= dict.fromkeys(macro_names.intersection(_IDENT.findall(declared)), True)

        for stmt in statements(source.text[block.end():close]):
            for member in statement_field_names(stmt):
                if instance: name = rf'\b{instance}(?:{_INDEX.pattern})?\s*\.\s*{member}\b'
                else: name = rf'(?<!\.\s*)\b{member}\b'
                if source.in_macro(instance or member) or (instance and source.in_macro(member)):
                    written[member] = True
                    continue
                shadows = () if instance else _local_shadow_spans(
                    source.text, member, tail.end(), macro_names)
                if shadows:
                    logger.warning(
                        "local variable or parameter '%s' shadows buffer member '%s' of block '%s'",
                        member, member, block.group(3),
                    )
                written.setdefault(member, False)
                for use in re.finditer(name, source.text, pos=tail.end()):
                    if shadows and any(lo <= use.start() < hi for lo, hi in shadows): continue
                    if not source.is_write(*use.span()): continue
                    fields = () if has_paste else _field_path(source.text, use.end(), macro_names)
                    key = '.'.join((member, *fields)) if fields else member
                    written[key] = True
    return found


def _written_images(source: _Source) -> set[str]:
    found: set[str] = set()
    macro_names = set(source.macros)
    for m in OPAQUE_PATTERN['image'].finditer(source.text):
        prefix, name = OPAQUE_PREFIX_PATTERN.search(source.text, 0, m.start()), m.group(2)
        if _READONLY.search((prefix.group() if prefix else '') + m.group()): continue
        shadows = _local_shadow_spans(source.text, name, m.end(), macro_names)
        if shadows:
            logger.warning("local variable or parameter '%s' shadows image '%s'", name, name)
        uses = (u for u in re.finditer(rf'(?<!\.\s*)\b{name}\b', source.text, pos=m.end())
                if not (shadows and any(lo <= u.start() < hi for lo, hi in shadows)))
        calls = (_call_around(source.text, use.start()) for use in uses)
        reads = all(call is not None and call[0] in _IMAGE_READS for call in calls)
        if source.in_macro(name) or not reads: found.add(name)
    return found


def scan_writes(src: str) -> Writes:
    """What the GLSL of a stage may write."""
    source = _Source(src)
    return _written_members(source), sorted(_written_images(source))


def merge_writes(stages: Iterable[Writes]) -> Writes:
    """What a program may write, from what each of its stages may."""
    blocks: dict[str, dict[str, bool]] = {}
    images: set[str] = set()
    for stage_blocks, stage_images in stages:
        for block, members in stage_blocks.items():
            held = blocks.setdefault(block, {})
            for member, is_written in members.items():
                held[member] = held.get(member, False) or is_written
        images.update(stage_images)
    return blocks, sorted(images)
