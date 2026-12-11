# -------------------------------------------------------------
# @file          texel_access.py
# @description   `field[q]` and `image[q] = v;`, as GLSL's texelFetch, imageLoad and imageStore.
# @license       MIT
# -------------------------------------------------------------

from bisect import bisect

import regex as re

from tlang.compiler.glsl_scan import DEFINE, function_spans, mask, match_bracket, redeclared, source_location, splice
from tlang.errors import TlangSyntaxError
from tlang.shader_utils import mask_comments_and_strings

# without those that one place and level don't name a texel of
_DECLARED = re.compile(
    r'\b([iu]?(?:sampler|image)(?:[123]D|2DRect|Buffer|[12]DArray|(?<=image)Cube(?:Array)?))\s+(\w+)\s*(\[)?')
_UNIFORM = re.compile(r'\buniform\s[\w\s]*$')
_LEVELLESS = ('samplerBuffer', 'sampler2DRect')

_INDEXED = re.compile(r'(?<=(?<!\w|\.\s*)(\w+)\s*)\[')
_INDEX = re.compile(r'\s*\[')
_SWIZZLE = re.compile(r'\s*\.\s*\w+')
_WRITE = re.compile(r'\s*(\+\+|--|(?:<<|>>|[-+*/%&|^])=|=(?!=))[ \t]*')
_STEPPED = re.compile(r'(?:\+\+|--)\s*$')
_VALUE_END = re.compile(r'[][(){};,]')

# a scalar fills every channel, as that costs nothing where there is only one
_PAD = '''\
{v}4 tlang_{v}4(bool v) {{ return {v}4(v); }}
{v}4 tlang_{v}4({s} v) {{ return {v}4(v); }}
{v}4 tlang_{v}4({v}2 v) {{ return {v}4(v, 0, 0); }}
{v}4 tlang_{v}4({v}3 v) {{ return {v}4(v, 0); }}
{v}4 tlang_{v}4({v}4 v) {{ return v; }}
'''
_SCALARS = {'vec': 'float', 'ivec': 'int', 'uvec': 'uint'}

type _Unit = tuple[str, bool]  # a sampler's or an image's type, and whether it is an array


def _value_end(text: str, pos: int, limit: int) -> int:
    """Where the value that starts at `pos` ends."""
    while m := _VALUE_END.search(text, pos, limit):
        if m.group() not in '([{':
            limit = m.start()
            break
        if (close := match_bracket(text, m.start())) is None: break
        pos = close + 1
    return len(text[:limit].rstrip())


def _with_macros(src: str, masked: str) -> tuple[str, list[tuple[int, int]]]:
    """`masked` with its macros, and where those that index something are."""
    spans = [m.span() for m in DEFINE.finditer(src) if '[' in m.group()]
    for start, end in spans:
        masked = masked[:start] + mask_comments_and_strings(src[start:end]) + masked[end:]
    return masked, spans


def _check_write(name: str, kind: str, write: re.Match | None, part: bool) -> str | None:
    """What is wrong with a write to `name`, or to a `part` of one of its texels."""
    if 'sampler' in kind: return f"'{name}' is a {kind}, which can't be written"
    if part: return f"'{name}' is an image, which takes a whole texel at a time: '{name}[...] = v'"
    if write and write.group(1) == '=': return None
    return (f"'{name}' is an image, whose texels can't be changed in place, as another thread may write one "
            f"between the read and the write. Read it and write it with '=', or use imageAtomicAdd or its like")


def rewrite_texels(src: str, module: str) -> tuple[str, str]:
    """`src` with its texels read and written by GLSL's functions, and the functions that needs.

    `normalize_declarations` must run first.
    """
    masked = mask(src)
    declared = list(_DECLARED.finditer(masked))
    names = {m.group(2) for m in declared}
    text, macros = _with_macros(src, masked)
    at_names = {m.start(2) for m in declared}
    found = [m for m in _INDEXED.finditer(text) if m.group(1) in names and m.start(1) not in at_names]
    if not found: return src, ''

    units: dict[str, _Unit] = {}
    params: list[re.Match] = []
    for m in declared:
        if _UNIFORM.search(masked, max(0, m.start() - 100), m.start()): units[m.group(2)] = m.group(1), bool(m.group(3))
        else: params.append(m)

    # a function's own names hide these
    others = [(name, at) for name, at in redeclared(masked, names) if at not in at_names]
    functions = function_spans(masked) or [] if params or others else []
    starts = [start for _, start, *_ in functions]

    def function_at(pos: int) -> int:
        i = bisect(starts, pos) - 1
        return i if i >= 0 and pos < functions[i][2] else -1

    own: dict[int, dict[str, _Unit | None]] = {}
    for name, at in others: own.setdefault(function_at(at), {})[name] = None
    for m in params: own.setdefault(function_at(m.start()), {})[m.group(2)] = m.group(1), bool(m.group(3))
    own.pop(-1, None)

    edits: list[tuple[int, int, str]] = []
    stored: set[str] = set()
    for m in found:
        name, start, opens = m.group(1), m.start(1), m.start()
        if (unit := own.get(function_at(start), {}).get(name, units.get(name))) is None: continue
        kind, is_array = unit

        closes = match_bracket(text, opens)
        if is_array and closes is not None:  # its own index comes first
            if (index := _INDEX.match(text, closes + 1)) is None: continue
            opens = index.end() - 1
            closes = match_bracket(text, opens)
        if closes is None: continue

        end = closes + 1
        while (step := _SWIZZLE.match(text, end)) or (step := _INDEX.match(text, end)):
            close = step.end() - 1 if step.group()[-1] != '[' else match_bracket(text, step.end() - 1)
            if close is None: break
            end = close + 1

        write = _WRITE.match(text, end)
        if write or _STEPPED.search(text, max(0, start - 8), start):
            if wrong := _check_write(name, kind, write, end > closes + 1):
                raise TlangSyntaxError(wrong, source_location(src, start, module))

        if write:
            vector = kind.split('image')[0] + 'vec'
            stored.add(vector)
            # one in a macro ends with it
            end = _value_end(text, write.end(), next((e for s, e in macros if s <= start < e), len(text)))
            edits += (start, start, 'imageStore('), (opens, opens + 1, ', ')
            edits += (closes, write.end(), f', tlang_{vector}4('), (end, end, '))')
        else:
            is_image = 'image' in kind
            edits += (start, start, 'imageLoad(' if is_image else 'texelFetch('), (opens, opens + 1, ', ')
            edits.append((closes, closes + 1, ')' if is_image or kind.endswith(_LEVELLESS) else ', 0)'))

    return splice(src, edits), ''.join(_PAD.format(v=v, s=_SCALARS[v]) for v in sorted(stored))
