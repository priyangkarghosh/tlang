# -------------------------------------------------------------
# @file          gl_raw.py
# @description   Raw PyOpenGL calls. PyOpenGL raises whatever error is pending, even one that an
#                earlier call left: these tell it apart from the call's own.
# @license       MIT
# -------------------------------------------------------------

import ctypes
import logging
from typing import Any, Callable

from OpenGL import GL
from OpenGL.GL import GL_NO_ERROR, glGetError, glGetIntegerv
from OpenGL.error import GLError

logger = logging.getLogger(__name__)

# without a context, glGetError can give an error forever
_MAX_DRAIN = 32

_ERROR_NAMES = {int(error): error.name for error in (
    GL.GL_INVALID_ENUM, GL.GL_INVALID_VALUE, GL.GL_INVALID_OPERATION, GL.GL_STACK_OVERFLOW,
    GL.GL_STACK_UNDERFLOW, GL.GL_OUT_OF_MEMORY, GL.GL_INVALID_FRAMEBUFFER_OPERATION,
)}

# logged quietly from the second time on
_warned_codes: set[int] = set()


def _error_name(code: int) -> str:
    return _ERROR_NAMES.get(code, f'0x{code:04x}')


def _report_stale(codes: list[int], operation: str) -> None:
    names = ', '.join(_error_name(c) for c in codes)
    fresh = [c for c in codes if c not in _warned_codes]
    _warned_codes.update(codes)
    logger.log(
        logging.WARNING if fresh else logging.DEBUG,
        "Cleared GL error(s) %s left pending by an earlier GL call outside tlang, so they are "
        "not blamed on tlang's %s. They are not tlang's: check the GL calls made before this "
        "one (e.g. with ctx.error after each).", names, operation,
    )


def drain_errors() -> list[int]:
    """Clears GL's pending errors, and returns their codes."""
    codes: list[int] = []
    for _ in range(_MAX_DRAIN):
        try:
            code = int(glGetError())
        except Exception:  # pragma: no cover
            break  # no context
        if code == GL_NO_ERROR: break
        codes.append(code)
    return codes


def clear_stale_errors(operation: str) -> None:
    """Clears earlier errors. Goes before a call that can't be made twice."""
    if (codes := drain_errors()): _report_stale(codes, operation)


def call(fn: Callable[..., Any], *args: Any) -> Any:
    """Calls `fn`, and raises only if it fails itself.

    It may call it twice, so `fn` must only bind or ask.
    """
    try:
        return fn(*args)
    except GLError as first:
        stale = [int(first.err)] + drain_errors()
        result = fn(*args)
        _report_stale(stale, getattr(fn, '__name__', repr(fn)))
        return result


def get_integer(name: str | int) -> int | None:
    """`glGetIntegerv(name)`, or None if GL doesn't have it."""
    if (pname := getattr(GL, name, None) if isinstance(name, str) else name) is None: return None
    out = (ctypes.c_int * 1)()
    try:
        call(glGetIntegerv, pname, out)
    except Exception:
        return None
    return int(out[0])


__all__ = ['call', 'clear_stale_errors', 'drain_errors', 'get_integer']
