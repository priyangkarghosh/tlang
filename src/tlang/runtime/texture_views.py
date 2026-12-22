# -------------------------------------------------------------
# @file          texture_views.py
# @description   The storage and levels shared by texture views.
# @license       MIT
# -------------------------------------------------------------

import ctypes
from functools import cache
from typing import Any

from OpenGL import GL

# GL name of a view -> that of the texture it shows
_viewed: dict[int, int] = {}


def alias(texture: Any, view: Any) -> None:
    """Tells graphs that `view` is a `glTextureView` of `texture`."""
    _asked.cache_clear()
    _viewed[view.glo] = storage_of(texture.glo)


def forget_name(glo: int) -> None:
    # a new immutable texture can reuse a deleted view's name
    _viewed.pop(glo, None)
    _asked.cache_clear()


def storage_of(glo: int) -> int:
    # GL gives a deleted view's name to the next texture, though only a view surely has fixed levels
    if glo not in _viewed or not _asked(glo, GL.GL_TEXTURE_IMMUTABLE_FORMAT): return glo
    return _viewed[glo]


def first_level(texture: Any) -> int:
    # a view's level 0 can be any level of the texture
    glo = texture.glo
    return 0 if storage_of(glo) == glo else _asked(glo, GL.GL_TEXTURE_VIEW_MIN_LEVEL)


@cache
def _asked(texture: int, what: int) -> int:
    # the cache is cleared whenever a name may be another texture's
    value = ctypes.c_int()
    if GL.glIsTexture(texture): GL.glGetTextureParameteriv(texture, what, value)
    return value.value


def forget_views() -> None:
    """Asks GL about each texture again, as a deleted one's name goes to another."""
    _asked.cache_clear()
