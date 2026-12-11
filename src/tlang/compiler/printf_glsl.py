# -------------------------------------------------------------
# @file          printf_glsl.py
# @author        Priyangkar Ghosh
# @created       2026-09-10
# @description   `printf` in GLSL: its functions, its buffer and the rewriting of its calls.
# @license       MIT
# -------------------------------------------------------------

import regex as re

from tlang.errors import SourceLocation, TlangAttributeError
from tlang.runtime.printf_log import (
    BUFFER_HANDLE, CAS_SPIN_LIMIT, DATA_FIELD, DROPPED_FIELD, MAX_PRINTF_ARGS, READY_FIELD,
    RECORD_WORDS, RESERVED_FIELD, VALUE_SPECIFIERS, PrintfTable,
)
from tlang.shader_utils import mask_comments_and_strings

# one per number of arguments, all uint: with a function per type, GLSL would convert the
# arguments of a mixed call to fit one, and their values would be lost
def _signature(arity: int) -> str:
    params = ['uint tlang_pf_id'] + [f'uint a{i}' for i in range(arity)]
    return ', '.join(params)


def _overload(arity: int, *, real: bool, capacity: int) -> str:
    sig = _signature(arity)
    if not real:
        return f'void printf({sig}) {{}}\n'

    lines = [f'void printf({sig}) {{']
    # a slot is claimed only if it is then written, as the host stops at one that isn't
    # (see printf_log)
    lines.append('    uint tlang_pf_pos = ' + RESERVED_FIELD + ';')
    lines.append('    bool tlang_pf_claimed = false;')
    lines.append('    uint tlang_pf_slot = 0u;')
    lines.append(f'    for (int tlang_pf_spin = 0; tlang_pf_spin < {CAS_SPIN_LIMIT}; ++tlang_pf_spin) {{')
    lines.append(f'        tlang_pf_slot = tlang_pf_pos % {capacity}u;')
    lines.append(f'        int tlang_pf_dif = int({READY_FIELD}[tlang_pf_slot]) - int(tlang_pf_pos);')
    lines.append('        if (tlang_pf_dif == 0) {')
    lines.append(f'            uint tlang_pf_prev = atomicCompSwap({RESERVED_FIELD}, tlang_pf_pos, tlang_pf_pos + 1u);')
    lines.append('            if (tlang_pf_prev == tlang_pf_pos) { tlang_pf_claimed = true; break; }')
    lines.append('            tlang_pf_pos = tlang_pf_prev;')
    lines.append('        } else if (tlang_pf_dif < 0) {')
    lines.append(f'            atomicAdd({DROPPED_FIELD}, 1u);')
    lines.append('            return;')
    lines.append('        } else {')
    lines.append(f'            tlang_pf_pos = {RESERVED_FIELD};')
    lines.append('        }')
    lines.append('    }')
    lines.append('    if (!tlang_pf_claimed) {')  # it ran out of tries
    lines.append(f'        atomicAdd({DROPPED_FIELD}, 1u);')
    lines.append('        return;')
    lines.append('    }')
    lines.append(f'    uint tlang_pf_base = tlang_pf_slot * {RECORD_WORDS}u;')
    lines.append(f'    {DATA_FIELD}[tlang_pf_base] = tlang_pf_id;')
    for i in range(arity):
        # the call has cast it to uint
        lines.append(f'    {DATA_FIELD}[tlang_pf_base + {i + 1}u] = a{i};')
    # before the ready flag, or the host could read half a record
    lines.append('    memoryBarrierBuffer();')
    lines.append(f'    {READY_FIELD}[tlang_pf_slot] = tlang_pf_pos + 1u;')
    lines.append('}')
    return '\n'.join(lines) + '\n'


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
    return (
        f'layout(std430) buffer {BUFFER_HANDLE} {{\n'
        f'    uint {RESERVED_FIELD};\n'
        f'    uint {DROPPED_FIELD};\n'
        f'    uint {READY_FIELD}[{capacity}];\n'
        f'    uint {DATA_FIELD}[];\n'
        '};\n'
    )


def render_printf_module(*, debug: bool, capacity: int, used: bool) -> str:
    """The GLSL that `printf` needs. Nothing unless `used`, and empty functions unless `debug`."""
    if not used:
        return ''
    if not debug:
        return '\n#line 1 "TLANG_PRINTF"\n' + render_overloads(real=False, capacity=capacity)
    return (
        '\n#line 1 "TLANG_PRINTF"\n'
        + render_buffer_decl(capacity)
        + render_overloads(real=True, capacity=capacity)
    )


# only ever calls, as the functions aren't in the text yet
_PRINTF_CALL_PATTERN = re.compile(r'\bprintf\s*\(')
_SPEC_PATTERN = re.compile(r'%(.)')

_ESCAPES: dict[str, str] = {'n': '\n', 't': '\t', 'r': '\r', '\\': '\\', '"': '"', '0': '\0'}


def _unescape(raw: str) -> str:
    out: list[str] = []
    i, n = 0, len(raw)
    while i < n:
        c = raw[i]
        if c == '\\' and i + 1 < n:
            out.append(_ESCAPES.get(raw[i + 1], raw[i + 1]))
            i += 2
        else:
            out.append(c)
            i += 1
    return ''.join(out)


# the text comes from several modules, and these say where each part is from
_LINE_DIRECTIVE = re.compile(r'^#line\s+(\d+)\s+"([^"]*)"\s*$', re.MULTILINE)


class _LineIndex:
    """Finds the module and line that a place in `src` is from."""

    __slots__ = ('_entries', '_fallback_module')

    def __init__(self, src: str, fallback_module: str) -> None:
        self._fallback_module = fallback_module
        self._entries: list[tuple[int, int, str]] = []
        for m in _LINE_DIRECTIVE.finditer(src):
            text_line = src.count('\n', 0, m.start()) + 1
            self._entries.append((text_line, int(m.group(1)), m.group(2)))
        self._entries.sort()

    def resolve(self, src: str, offset: int) -> tuple[str, int]:
        target_line = src.count('\n', 0, offset) + 1
        module, original = self._fallback_module, target_line
        for text_line, orig_line, mod in self._entries:
            if text_line >= target_line: break
            module, original = mod, orig_line + (target_line - text_line - 1)
        return module, original


def _scan_string_literal(src: str, start: int, loc: SourceLocation) -> tuple[str, int]:
    """The text of the string at `start`, and where it ends."""
    i, n = start + 1, len(src)
    while i < n:
        c = src[i]
        if c == '\\':
            i += 2
            continue
        if c == '"':
            return src[start + 1:i], i + 1
        i += 1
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
    line_index = _LineIndex(src, module)
    # a module's text comes once for each that includes it
    known = {(c.module, c.line, c.format): i for i, c in enumerate(map(table.callsite, range(len(table))))}
    out: list[str] = []
    cursor = 0
    used = False

    for m in _PRINTF_CALL_PATTERN.finditer(masked):
        call_start = m.start()
        if call_start < cursor: continue  # inside a call already rewritten
        paren_open = m.end() - 1
        call_module, call_line = line_index.resolve(src, call_start)
        loc = SourceLocation(call_module, call_line)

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

        if (callsite_id := known.get((call_module, call_line, fmt))) is None:
            callsite_id = table.register_callsite(call_module, call_line, fmt, specifiers)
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
