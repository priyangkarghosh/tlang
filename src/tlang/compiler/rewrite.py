# -------------------------------------------------------------
# @file          rewrite.py
# @description   What the passes that write tlang's syntax as GLSL share: a module's lines as one
#                text, the code in a text, and a function's every part.
# @license       MIT
# -------------------------------------------------------------

from bisect import bisect
from collections.abc import Callable, Sequence
from itertools import accumulate

import regex as re

from tlang.compiler.glsl_scan import DEFINE, mask, source_location
from tlang.errors import SourceLocation
from tlang.frontend.function_manager import FunctionDef
from tlang.shader_source_line import ShaderSourceLine
from tlang.shader_utils import mask_comments_and_strings

Locate = Callable[[int], SourceLocation]
Lower = Callable[[str, Locate], str]

TEMPLATE = re.compile(r'\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\}', re.DOTALL)
_NOT_NEWLINE = re.compile(r'[^\n]')


class Lines:
    """Lines as one text, to edit and put back."""

    def __init__(self, lines: dict[int, ShaderSourceLine]) -> None:
        self._lines, self._order = lines, sorted(lines)
        data = [lines[index].data for index in self._order]
        self.text = ''.join(data)
        self._starts = list(accumulate(map(len, data), initial=0))

    def location(self, pos: int) -> SourceLocation:
        at = min(bisect(self._starts, pos), len(self._order)) - 1
        index = self._order[at]
        below = self.text.count('\n', self._starts[at], pos)  # a line may hold several
        return SourceLocation(self._lines[index].vctx, index + below)

    def write(self, text: str) -> None:
        """Puts back `text`, which has a newline wherever the lines had one."""
        if text == self.text: return
        cursor = 0
        for n, index in enumerate(self._order):
            line, end = self._lines[index], cursor
            for _ in range(line.data.count('\n')): end = text.index('\n', end) + 1
            if n == len(self._order) - 1: end = len(text)
            line.data, cursor = text[cursor:end], end


def depth(masked: str, pos: int) -> int:
    """How many brackets are open at `pos`."""
    return sum(masked.count(c, 0, pos) for c in '({') - sum(masked.count(c, 0, pos) for c in ')}')


def listed(names: Sequence[str]) -> str:
    """'a, b and c'."""
    return ' and '.join([', '.join(names[:-1]), names[-1]] if len(names) > 1 else names)


def blank(match: re.Match) -> str:
    return _NOT_NEWLINE.sub(' ', match.group())


def driver_code(text: str) -> tuple[str, str]:
    """`text` as the driver compiles it, and without its comments and strings. Offsets are kept.

    The first has no directives or `{{ }}` either, but has the bodies of its macros, which are code.
    """
    comments = mask_comments_and_strings(text)
    code = mask(text)
    for m in DEFINE.finditer(comments):
        code = code[:m.start(2)] + comments[m.start(2):m.end(2)] + code[m.end(2):]
    return TEMPLATE.sub(blank, code), comments


def lower_lines(lines: dict[int, ShaderSourceLine], lower: Lower) -> None:
    """Writes a module's text through `lower`."""
    text = Lines(lines)
    text.write(lower(text.text, text.location))


def lower_function(func: FunctionDef, lower: Lower) -> None:
    """Writes a function through `lower`: its body, its header and what goes above it."""
    body = Lines(func.line_body)
    body.write(lower(body.text, body.location))
    header = SourceLocation(func.module, func.line_start)
    func.params = lower(func.params, lambda _: header)
    func.return_type = lower(func.return_type, lambda _: header)

    # each declaration follows the #line it is at
    config = list(func.config)
    for i, text in enumerate(config):
        if text.startswith('#line'): continue
        above = f'{config[i - 1]}\n' if i else ''
        config[i] = lower(text, lambda pos: source_location(above + text, len(above) + pos,
                                                            func.module))
    func.config = config
