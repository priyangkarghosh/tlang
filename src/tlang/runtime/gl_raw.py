# -------------------------------------------------------------
# @file          gl_raw.py
# @description   Wrappers for tlang's raw PyOpenGL calls that ignore GL errors left pending
#                by earlier calls. PyOpenGL raises on whatever `glGetError()` holds after a
#                call, so a stale error would otherwise be attributed to tlang's call.
# @license       MIT
# -------------------------------------------------------------

import ctypes
import logging
from typing import Any, Callable

from OpenGL import GL
from OpenGL.GL import GL_NO_ERROR, glGetError, glGetIntegerv
from OpenGL.error import GLError

logger = logging.getLogger(__name__)

# A context-less glGetError can keep reporting an error forever on some drivers; never spin.
_MAX_DRAIN = 32

_ERROR_NAMES = {
    0x0500: 'GL_INVALID_ENUM', 0x0501: 'GL_INVALID_VALUE', 0x0502: 'GL_INVALID_OPERATION',
    0x0503: 'GL_STACK_OVERFLOW', 0x0504: 'GL_STACK_UNDERFLOW', 0x0505: 'GL_OUT_OF_MEMORY',
    0x0506: 'GL_INVALID_FRAMEBUFFER_OPERATION',
}

# Error codes already reported at WARNING; later sightings of the same code log at DEBUG, so a
# caller who leaves the same error pending every frame is told once, not every dispatch.
_warned_codes: set[int] = set()


def _error_name(code: int) -> str:
    return _ERROR_NAMES.get(code, f'0x{code:04x}')


def _report_stale(codes: list[int], operation: str) -> None:
    names = ', '.join(_error_name(c) for c in codes)
    fresh = [c for c in codes if c not in _warned_codes]
    _warned_codes.update(codes)
    level = logging.WARNING if fresh else logging.DEBUG
    logger.log(
        level,
        "Cleared GL error(s) %s left pending by an earlier GL call outside tlang, so they are "
        "not blamed on tlang's %s. They are not tlang's: check the GL calls made before this "
        "one (e.g. with ctx.error after each).", names, operation,
    )


def drain_errors() -> list[int]:
    """Read and clear every pending GL error flag, returning their codes (empty when none)."""
    codes: list[int] = []
    for _ in range(_MAX_DRAIN):
        try:
            code = int(glGetError())
        except Exception:  # pragma: no cover -- no context / no loader; nothing to drain
            break
        if code == GL_NO_ERROR: break
        codes.append(code)
    return codes


def clear_stale_errors(operation: str) -> None:
    """Drain errors left pending by earlier calls, before a raw PyOpenGL call that must not be
    repeated (it allocates, or its effect is not idempotent). Costs one `glGetError` when
    nothing is pending."""
    if (codes := drain_errors()): _report_stale(codes, operation)


def call(fn: Callable[..., Any], *args: Any) -> Any:
    """Call the idempotent PyOpenGL function `fn(*args)` -- a query, or a bind -- and only raise
    `GLError` if the call itself failed.

    The happy path costs nothing extra. When PyOpenGL raises, the error may predate this call:
    the remaining flags are drained and the call is made once more. Repeating a query or a bind
    is harmless, and the retry runs against a clean error state, so whatever it raises is its own.
    """
    try:
        return fn(*args)
    except GLError as first:
        stale = [int(first.err)] + drain_errors()
        try:
            result = fn(*args)
        except GLError:
            raise  # fails against a clean error state too -- genuinely this call's error
        _report_stale(stale, getattr(fn, '__name__', repr(fn)))
        return result


def get_integer(name: str) -> int | None:
    """`glGetIntegerv(GL.<name>)`, or `None` when PyOpenGL has no such enum or the context
    rejects it (an unsupported limit raises GL_INVALID_ENUM). A pending error from an earlier
    call is never mistaken for that rejection."""
    if (pname := getattr(GL, name, None)) is None: return None
    out = (ctypes.c_int * 1)()
    try:
        call(glGetIntegerv, pname, out)
    except Exception:
        return None
    return int(out[0])


__all__ = ['call', 'clear_stale_errors', 'drain_errors', 'get_integer']
