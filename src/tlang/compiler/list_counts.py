# -------------------------------------------------------------
# @file          list_counts.py
# @description   `name.count` of a `[list]`, as the block member that holds it.
# @license       MIT
# -------------------------------------------------------------

from bisect import bisect
from collections.abc import Collection

import regex as re

from tlang.compiler.glsl_scan import function_spans, mask, redeclared, splice
from tlang.shader_utils import list_count


def rewrite_list_counts(src: str, lists: Collection[str]) -> str:
    """`src` with each `name.count` of a list in `lists` as its count's member.

    A function where a variable or parameter takes a list's name keeps that name's `.count`.
    """
    if not lists: return src
    masked = mask(src)
    names = '|'.join(map(re.escape, sorted(lists)))
    uses = list(re.finditer(rf'(?<!\w|\.\s*)\b({names})\s*\.\s*count\b', masked))
    if not uses: return src

    functions = function_spans(masked) or []
    starts = [start for _, start, *_ in functions]

    def function_at(pos: int) -> int:
        i = bisect(starts, pos) - 1
        return i if i >= 0 and pos < functions[i][2] else -1

    # where a function has its own variable of the name
    shadowed = {(name, function_at(at)) for name, at in redeclared(masked, lists)}
    edits = [(m.start(), m.end(), list_count(m.group(1))) for m in uses
             if (m.group(1), function_at(m.start())) not in shadowed]
    return splice(src, edits)


__all__ = ['rewrite_list_counts']
