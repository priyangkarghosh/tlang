# -------------------------------------------------------------
# @file          printf_glsl.py
# @author        Priyangkar Ghosh
# @created       2026-09-10
# @description   `printf` in GLSL: its functions, its buffer and the rewriting of its calls.
# @license       MIT
# -------------------------------------------------------------

import regex as re

from tlang.compiler.glsl_scan import source_location
from tlang.errors import SourceLocation, TlangAttributeError
from tlang.runtime.printf_log import (
    BUFFER_HANDLE, CAS_SPIN_LIMIT, DATA_FIELD, DROPPED_FIELD, MAX_PRINTF_ARGS, READY_FIELD,
    RECORD_WORDS, RESERVED_FIELD, VALUE_SPECIFIERS, PrintfTable,
)
from tlang.shader_utils import mask_comments_and_strings

# one per number of arguments, all uint: with a function per type, GLSL would convert the
# arguments of a mixed call to fit one, and their values would be lost
def _overload(arity: int, *, real: bool, capacity: int) -> str:
    params = ''.join(f', uint a{i}' for i in range(arity))
    if not real: return f'void printf(uint tlang_pf_id{params}) {{}}\n'

    # the call has cast each to uint
    writes = '\n'.join(f'    {DATA_FIELD}[tlang_pf_base + {i + 1}u] = a{i};' for i in range(arity))
    # a slot is claimed only if it is then written, as the host stops at one that isn't (see
    # printf_log). its ready flag goes last, or the host could read half a record
    return f'''\
void printf(uint tlang_pf_id{params}) {{
    uint tlang_pf_pos = {RESERVED_FIELD}, tlang_pf_slot = 0u;
    bool tlang_pf_claimed = false;
    for (int tlang_pf_spin = 0; tlang_pf_spin < {CAS_SPIN_LIMIT}; ++tlang_pf_spin) {{
        tlang_pf_slot = tlang_pf_pos % {capacity}u;
        int tlang_pf_dif = int({READY_FIELD}[tlang_pf_slot]) - int(tlang_pf_pos);
        if (tlang_pf_dif == 0) {{
            uint tlang_pf_prev = atomicCompSwap({RESERVED_FIELD}, tlang_pf_pos, tlang_pf_pos + 1u);
            if (tlang_pf_prev == tlang_pf_pos) {{ tlang_pf_claimed = true; break; }}
            tlang_pf_pos = tlang_pf_prev;
        }} else if (tlang_pf_dif < 0) break;
        else tlang_pf_pos = {RESERVED_FIELD};
    }}
    if (!tlang_pf_claimed) {{
        atomicAdd({DROPPED_FIELD}, 1u);
        return;
    }}
    uint tlang_pf_base = tlang_pf_slot * {RECORD_WORDS}u;
    {DATA_FIELD}[tlang_pf_base] = tlang_pf_id;
{writes}
    memoryBarrierBuffer();
    {READY_FIELD}[tlang_pf_slot] = tlang_pf_pos + 1u;
}}
'''


def render_overloads(*, real: bool, capacity: int) -> str:
    """The `printf` functions, with empty bodies unless `real`."""
    return '\n'.join(
        _overload(arity, real=real, capacity=capacity)
        for arity in range(0, MAX_PRINTF_ARGS + 1)
    )


def render_buffer_decl(capacity: int) -> str:
    """The block that records go in.

    `tlang_pf_ready` says of each slot whether it is written, and then whether it is read.
    """
    return f'''\
layout(std430) buffer {BUFFER_HANDLE} {{
    uint {RESERVED_FIELD};
    uint {DROPPED_FIELD};
    uint {READY_FIELD}[{capacity}];
    uint {DATA_FIELD}[];
}};
'''


def render_printf_module(*, debug: bool, capacity: int, used: bool) -> str:
    """The GLSL that `printf` needs. Nothing unless `used`, and empty functions unless `debug`."""
    if not used: return ''
    buffer = render_buffer_decl(capacity) if debug else ''
    return '\n#line 1 "TLANG_PRINTF"\n' + buffer + render_overloads(real=debug, capacity=capacity)


# only ever calls, as the functions aren't in the text yet
_PRINTF_CALL_PATTERN = re.compile(r'\bprintf\s*\(')
_STRING = re.compile(r'"((?:[^"\\]|\\.)*+)"', re.DOTALL)
_SPEC_PATTERN = re.compile(r'%(.?)', re.DOTALL)

_ESCAPES: dict[str, str] = {'n': '\n', 't': '\t', 'r': '\r', '0': '\0'}


def _unescape(raw: str) -> str:
    return re.sub(r'\\(.)', lambda m: _ESCAPES.get(m[1], m[1]), raw, flags=re.DOTALL)


def _scan_string_literal(src: str, start: int, loc: SourceLocation) -> tuple[str, int]:
    """The text of the string at `start`, and where it ends."""
    if m := _STRING.match(src, start): return m[1], m.end()
    raise TlangAttributeError(
        "printf(...): unterminated string literal (missing closing '\"')",
        loc,
    )


def _parse_specifiers(fmt: str, loc: SourceLocation) -> list[str]:
    """The specifiers of a format that take an argument."""
    specs: list[str] = []
    for m in _SPEC_PATTERN.finditer(fmt):
        c = m.group(1)
        if c == '%': continue
        if not c or c.isspace():
            raise TlangAttributeError(
                f"printf format {fmt!r} has a '%' with no specifier after it -- write '%%' for a "
                f"percent sign",
                loc,
            )
        if c not in VALUE_SPECIFIERS:
            raise TlangAttributeError(
                f"printf format {fmt!r} uses unsupported specifier '%{c}' -- supported: "
                f"%d, %u, %f, %x, %%",
                loc,
            )
        specs.append(c)
    return specs


def _cast_expr(spec: str, expr: str) -> str:
    """`expr` cast to uint, with the bits its specifier reads."""
    if spec in ('d', 'u', 'x'): return f'uint({expr})'
    if spec == 'f': return f'floatBitsToUint({expr})'
    raise ValueError(f"unhandled printf specifier: {spec!r}")  # unreachable


def _split_call_args(masked: str, src: str, start: int, loc: SourceLocation) -> tuple[list[str], int]:
    """The arguments after the format, which ends at `start`, and where the call ends."""
    i, n = start, len(masked)
    while i < n and masked[i] in ' \t\r\n': i += 1
    if i < n and masked[i] == ')':
        return [], i + 1
    if i >= n or masked[i] != ',':
        found = src[i:i + 1] or '<end of file>'
        raise TlangAttributeError(
            f"printf(...): expected ',' or ')' after the format string, found {found!r}",
            loc,
        )
    i += 1  # skip the comma after the format string

    args: list[str] = []
    depth = 0
    arg_start = i
    while i < n:
        c = masked[i]
        if c in '([{':
            depth += 1
        elif c in ')]}':
            if c == ')' and depth == 0:
                args.append(src[arg_start:i].strip())
                return args, i + 1
            depth -= 1
        elif c == ',' and depth == 0:
            args.append(src[arg_start:i].strip())
            arg_start = i + 1
        i += 1
    raise TlangAttributeError("printf(...): unterminated call (missing closing ')')", loc)


def rewrite_printf_calls(src: str, module: str, table: PrintfTable) -> tuple[str, bool]:
    """Turns each `printf("x %d", x)` into `printf(7u, uint(x))`. Also says if there were any.

    The number is the call's in `table`. Raises if the arguments don't fit the format.
    """
    if 'printf' not in src: return src, False
    masked = mask_comments_and_strings(src, mask_strings=False)
    # a module's text comes once for each that includes it
    known = {(c.module, c.line, c.format): i for i, c in enumerate(map(table.callsite, range(len(table))))}
    out: list[str] = []
    cursor = 0
    used = False

    for m in _PRINTF_CALL_PATTERN.finditer(masked):
        call_start = m.start()
        if call_start < cursor: continue  # inside a call already rewritten
        paren_open = m.end() - 1
        loc = source_location(src, call_start, module)

        i = paren_open + 1
        while i < len(src) and src[i] in ' \t\r\n': i += 1
        if i >= len(src) or src[i] != '"':
            raise TlangAttributeError(
                "printf(...) requires a string literal as its first argument -- GLSL has no "
                "strings, so tlang needs the format text at build time, not at runtime",
                loc,
            )

        raw_fmt, after_fmt = _scan_string_literal(src, i, loc)
        fmt = _unescape(raw_fmt)
        specifiers = _parse_specifiers(fmt, loc)

        args, call_end = _split_call_args(masked, src, after_fmt, loc)

        if len(args) != len(specifiers):
            raise TlangAttributeError(
                f"printf format {fmt!r} has {len(specifiers)} specifier(s) but {len(args)} "
                f"argument(s) were passed",
                loc,
            )
        if len(args) > MAX_PRINTF_ARGS:
            raise TlangAttributeError(
                f"printf(...) supports at most {MAX_PRINTF_ARGS} arguments, got {len(args)}",
                loc,
            )

        if (callsite_id := known.get((loc.module, loc.line, fmt))) is None:
            callsite_id = table.register_callsite(loc.module, loc.line, fmt, specifiers)
        cast_args = [_cast_expr(spec, arg) for spec, arg in zip(specifiers, args)]
        new_call = f'printf({callsite_id}u' + (', ' + ', '.join(cast_args) if cast_args else '') + ')'
        new_call += '\n' * src.count('\n', call_start, call_end)  # keeps the lines of errors right

        out.append(src[cursor:call_start])
        out.append(new_call)
        cursor = call_end
        used = True

    out.append(src[cursor:])
    return ''.join(out), used


__all__ = [
    'MAX_PRINTF_ARGS',
    'render_overloads', 'render_buffer_decl', 'render_printf_module', 'rewrite_printf_calls',
]
