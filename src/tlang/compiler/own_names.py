# -------------------------------------------------------------
# @file          own_names.py
# @description   The names in Python that are tlang's own, and what of a shader can't be reached by its name for them.
# @license       MIT
# -------------------------------------------------------------

import inspect
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache

from tlang.compiler.rewrite import listed
from tlang.errors import SourceLocation
from tlang.runtime.kernel import Kernel
from tlang.runtime.pipeline import Pipeline

_CALLS = {
    Kernel: ('dispatch', 'dispatch_for', 'dispatch_indirect'),
    Pipeline: ('rasterize', 'rasterize_indirect', 'render', 'render_indirect', 'transform'),
}
# the argument is the uniform where a shader declares one
_GIVES_WAY = {'viewport', 'scissor'}


@dataclass(frozen=True)
class OwnNames:
    """The attributes that a `ShaderManager` and the groups under it have of their own."""
    manager: frozenset[str] = frozenset()
    group: frozenset[str] = frozenset()

    def hiding_module(self, module: str) -> str | None:
        """What is wrong with a module's name, or None."""
        parts = module.split('.')
        for i, part in enumerate(parts):
            if part not in (self.group if i else self.manager): continue
            what = 'file' if i == len(parts) - 1 else 'folder'
            return (f"module '{module}' can't be reached, as shaders.{'.'.join(parts[:i + 1])} is tlang's own. "
                    f"Rename the {what} '{part}'")
        return None

    def hiding(self, kind: str, name: str, at: SourceLocation) -> str | None:
        """What is wrong with a kernel's or a program's name, or None."""
        if name not in self.group: return None
        return f"{at}: {kind} '{name}' can't be reached, as shaders.{at.module}.{name} is tlang's own. Rename it"

    def half_hiding(self, kind: str, name: str, at: SourceLocation) -> str | None:
        """What to know of a name that only the manager has, or None."""
        if name in self.group or name not in self.manager: return None
        return f"{at}: shaders.{name} is tlang's own, so get {kind} '{name}' with shaders.{at.module}.{name}"


@cache
def _arguments(kind: type) -> dict[str, list[str]]:
    """The calls that take each argument by name."""
    calls: dict[str, list[str]] = {}
    for call in _CALLS[kind]:
        for name, param in inspect.signature(getattr(kind, call)).parameters.items():
            if param.kind not in (param.KEYWORD_ONLY, param.POSITIONAL_OR_KEYWORD): continue
            calls.setdefault(name, []).append(call)
    return calls


def clashing_arguments(label: str, artifact: Kernel | Pipeline) -> Iterator[str]:
    """What to know of each uniform or buffer that has the name of an argument."""
    calls = _arguments(Kernel if isinstance(artifact, Kernel) else Pipeline)
    for name in sorted(calls.keys() & artifact.resource_declarations.keys()):
        if name in _GIVES_WAY: continue
        takes = listed([f'{call}()' for call in calls[name]])
        yield f"'{name}' of {label} is also an argument of {takes}, so set it with bind({name}=...)"


__all__ = ['OwnNames', 'clashing_arguments']
