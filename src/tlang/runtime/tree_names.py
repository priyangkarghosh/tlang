# -------------------------------------------------------------
# @file          tree_names.py
# @description   Every name in a tree's shaders, to catch one that bind() is given wrong.
# @license       MIT
# -------------------------------------------------------------

import difflib
import re
from collections.abc import Iterable, Mapping
from typing import Any

from tlang.errors import SourceLocation, TlangBindingError

_WORD = re.compile(r'[A-Za-z_]\w*')

# not bindings, though a shader may have a word like them
_HINTS = {name: ' A size has no name: dispatch(8, 8).' for name in 'xyz'} | {
    name: ' It goes in [program(...)].' for name in ('shape', 'blend')}
# a draw's options, which a shader may have as names too
_WITH_TARGET = {name: ' A draw takes it with to=.' for name in ('clear', 'viewport', 'scissor')}


class TreeNames:
    """Every name in a tree's shaders.

    One that a kernel doesn't use may be another's, or a uniform that was compiled out.
    """
    __slots__ = ('_known', '_texts')

    def __init__(self, resources: Iterable[str], texts: Iterable[str]) -> None:
        self._known = set(resources)
        self._texts = list(texts)  # read if a name isn't a resource's

    def check(self, given: Mapping[str, Any], artifact: Any) -> None:
        """Raises if no shader has one of the names `given` to an artifact."""
        if given.keys() <= self._known: return
        resources = sorted(self._known) if self._texts else ()
        while self._texts and not given.keys() <= self._known:
            self._known.update(set(_WORD.findall(self._texts.pop())) - _HINTS.keys())
        for name in sorted(given.keys() - self._known):
            near = (difflib.get_close_matches(name, artifact.resource_declarations, n=1)
                    or difflib.get_close_matches(name, resources or self._known, n=1))
            hint = _HINTS.get(name) or _WITH_TARGET.get(name) \
                or (f" Did you mean '{near[0]}'?" if near else '')
            raise TlangBindingError(f"'{artifact.name}' was given '{name}', which no shader "
                                    f"mentions.{hint}", SourceLocation(module=artifact.name))


__all__ = ['TreeNames']
