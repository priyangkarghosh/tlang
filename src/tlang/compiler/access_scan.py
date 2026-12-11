# -------------------------------------------------------------
# @file          access_scan.py
# @description   Which buffer members and images a compute kernel may write. The driver can't say, so
#                this scans the GLSL.
# @license       MIT
# -------------------------------------------------------------

import regex as re

from tlang.compiler.binding_registry import BLOCK_PATTERN, OPAQUE_PATTERN, OPAQUE_PREFIX_PATTERN
from tlang.compiler.dead_code import INSTANCE_TAIL_PATTERN
from tlang.compiler.glsl_scan import mask, match_brace, split_top_level, statement_field_names

_ASSIGN = re.compile(r'\s*(?:(?:<<|>>|[-+*/%&|^])?=(?!=)|\+\+|--)')
_STEP_BEFORE = re.compile(r'(?:\+\+|--)\s*$')
_CALLEE = re.compile(r'([A-Za-z_]\w*)\s*$')
_MEMBER = re.compile(r'\s*\.\s*\w+')
_INDEX = re.compile(r'\s*(?P<ix>\[(?:[^\[\]]|(?&ix))*\])')
_GROUP = re.compile(r'(?<![\w\s])\s*\(\s*$')  # a bracket that calls nothing
_CLOSE = re.compile(r'\s*\)')
_READONLY = re.compile(r'\breadonly\b')
_IMAGE_READS = frozenset({'imageLoad', 'imageSize'})

_DEFINE = re.compile(r'^[ \t]*#[ \t]*define[ \t]+(\w+)((?:\\\r?\n|.)*)', re.M)
_OUT = re.compile(r'\b(?:out|inout)\b')
_OUT_FUNC = re.compile(r'\b(\w+)\s*\(([^()]*\b(?:out|inout)\b[^()]*)\)')
# GLSL's own functions that write an argument
_BUILTIN_OUTS = {
    'modf': {1}, 'frexp': {1}, 'uaddCarry': {2}, 'usubBorrow': {2}, 'umulExtended': {2, 3},
    'imulExtended': {2, 3},
}


class _Source:
    """A kernel's GLSL, and what of it may write an argument."""

    def __init__(self, src: str) -> None:
        self.text = mask(src)
        defines = list(_DEFINE.finditer(src))
        self.macros = {m.group(1) for m in defines}
        self.macro_text = ' '.join(m.group(2) for m in defines)

        self.outs = {name: set(args) for name, args in _BUILTIN_OUTS.items()}
        for m in _OUT_FUNC.finditer(self.text):
            for i, param in enumerate(m.group(2).split(',')):
                if _OUT.search(param): self.outs.setdefault(m.group(1), set()).add(i)

    def in_macro(self, name: str) -> bool:
        return bool(re.search(rf'\b{name}\b', self.macro_text))

    def is_write(self, start: int, end: int) -> bool:
        """Whether the code may write the variable named at `start` to `end`."""
        text = self.text
        while True:
            while m := _INDEX.match(text, end) or _MEMBER.match(text, end): end = m.end()
            if _ASSIGN.match(text, end) or _STEP_BEFORE.search(text, max(0, start - 8), start): return True

            # `(data[i]).x = 1.0`
            before, after = _GROUP.search(text, max(0, start - 80), start), _CLOSE.match(text, end)
            if not before or not after: break
            start, end = before.start(), after.end()

        if (call := _call_around(text, start)) is None: return False
        callee, arg = call
        if callee.startswith('atomic') or callee in self.macros or arg in self.outs.get(callee, ()):
            return True
        # a macro for `out` hides which arguments are
        return bool(_OUT.search(self.macro_text))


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


def _written_members(source: _Source) -> dict[str, dict[str, bool]]:
    found: dict[str, dict[str, bool]] = {}
    for block in BLOCK_PATTERN['buffer'].finditer(source.text):
        close = match_brace(source.text, block.end() - 1)
        tail = close and INSTANCE_TAIL_PATTERN.match(source.text, close + 1)
        if not tail: continue
        written, instance = found.setdefault(block.group(3), {}), tail.group(1)
        for stmt in split_top_level(source.text[block.end():close]):
            for member in statement_field_names(stmt):
                if instance: name = rf'\b{instance}(?:{_INDEX.pattern})?\s*\.\s*{member}\b'
                else: name = rf'(?<!\.\s*)\b{member}\b'
                uses = re.finditer(name, source.text, pos=tail.end())
                written[member] = source.in_macro(instance or member) or any(
                    source.is_write(*use.span()) for use in uses)
    return found


def _written_images(source: _Source) -> set[str]:
    found: set[str] = set()
    for m in OPAQUE_PATTERN['image'].finditer(source.text):
        prefix, name = OPAQUE_PREFIX_PATTERN.search(source.text, 0, m.start()), m.group(2)
        if _READONLY.search((prefix.group() if prefix else '') + m.group()): continue
        uses = re.finditer(rf'\b{name}\b', source.text, pos=m.end())
        calls = (_call_around(source.text, use.start()) for use in uses)
        reads = all(call is not None and call[0] in _IMAGE_READS for call in calls)
        if source.in_macro(name) or not reads: found.add(name)
    return found


def scan_writes(src: str) -> tuple[dict[str, dict[str, bool]], set[str]]:
    """Per buffer block, whether each member may be written. Then the images that may be."""
    source = _Source(src)
    return _written_members(source), _written_images(source)
