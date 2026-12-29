# -------------------------------------------------------------
# @file          shader_source_line.py
# @author        Priyangkar Ghosh
# @created       2025-06-10
# @description   The lines of a .tlang file.
# @license       MIT
# -------------------------------------------------------------

import re
from dataclasses import dataclass

from tlang.errors import SourceLocation


_NAMED = re.compile(r'^#line (\d+) "([^"\n]*)"', re.MULTILINE)


@dataclass(slots=True)
class ShaderSourceLine:
    vctx: str # virtual context
    data: str

    def location(self, line: int) -> SourceLocation:
        return SourceLocation(self.vctx, line)


def line_directive(line: int, module: str) -> str:
    return f'#line {line} "{module}"'


def number_modules(src: str, modules: list[str]) -> str:
    """`src` with a number for the module that each #line names, as core GLSL takes no name there.

    A module's number is its place in `modules`, counted from 1. Those not in it yet are added.
    """
    def number(m: re.Match) -> str:
        if m[2] not in modules: modules.append(m[2])
        return f'#line {m[1]} {modules.index(m[2]) + 1}'

    return _NAMED.sub(number, src)


def source_text(lines: dict[int, ShaderSourceLine]) -> str:
    """The lines as GLSL, with a #line wherever one doesn't follow the last."""
    parts = []
    prev_index, prev_vctx = 0, None
    for index, line in sorted(lines.items()):
        span = line.data.count('\n') > 1
        incl = '{%' in line.data  # a Jinja statement may add lines
        emit = line.vctx != prev_vctx or (index - prev_index) != 1

        if emit or span or incl: parts.append(line_directive(index, line.vctx) + '\n')
        parts.append(line.data)
        if span or incl: parts.append(line_directive(index + 1, line.vctx) + '\n')

        prev_index, prev_vctx = index, line.vctx
    return ''.join(parts) + '\n'
