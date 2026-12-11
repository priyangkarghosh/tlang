# -------------------------------------------------------------
# @file          call_graph.py
# @author        Priyangkar Ghosh
# @created       2026-12-11
# @description   Finds the private functions that an entry point calls.
# @license       MIT
# -------------------------------------------------------------

import logging
import regex as re

from tlang.compiler.dead_code import CALL_SITE_PATTERN
from tlang.compiler.glsl_scan import macro_bodies, mask
from tlang.errors import SourceLocation, TlangAttributeError
from tlang.frontend.function_manager import FunctionDef
from tlang.shader_utils import GLSL_FUNCTIONS

logger = logging.getLogger(__name__)

_WORD = re.compile(r'\w+')


def _source(func: FunctionDef) -> str:
    return ''.join(line.data for _, line in sorted(func.line_body.items()))


class CallGraph:
    """The calls between the functions of one module."""

    def __init__(self, module: str, funcs: list[FunctionDef], text: str) -> None:
        """`text` is the module's, with its includes', for the macros in it."""
        self._module = module
        text = '\n'.join([text, *(line for f in funcs for line in (*f.config, _source(f)))])
        self._macros = {name: set(_WORD.findall(body)) for name, body in macro_bodies(text).items()}
        self._callees: dict[FunctionDef, set[str]] = {}
        self._warned: set[FunctionDef] = set()

        self._helpers: dict[str, list[FunctionDef]] = {}
        for f in funcs:
            if f.stage is None: self._helpers.setdefault(f.name, []).append(f)

    def helper(self, name: str) -> FunctionDef | None:
        """The function `name` of this module, unless it is an entry point."""
        return self._helpers.get(name, [None])[0]

    def linked(self, entry: FunctionDef) -> list[FunctionDef]:
        """The private functions `entry` needs, each after those it calls, as GLSL wants."""
        found: set[FunctionDef] = set()
        stack = [entry]
        while stack:
            caller = stack.pop()
            for callee in (*caller.links, *self._called_by(caller)):
                if callee not in caller.links and not callee.exported: self._check(caller, callee)
                if callee in found: continue
                found.add(callee)
                stack.append(callee)

        # the exported ones are in the module's own text
        pending = sorted((f for f in found if not f.exported), key=lambda f: f.line_start)
        ordered: list[FunctionDef] = []
        while pending:
            names = {f.name for f in pending}
            ready = next((f for f in pending if not self._names(f) & names), pending[0])
            pending.remove(ready)
            ordered.append(ready)
        return ordered

    def _called_by(self, func: FunctionDef) -> list[FunctionDef]:
        return [f for name in sorted(self._names(func)) for f in self._helpers[name]]

    def _names(self, func: FunctionDef) -> set[str]:
        """The other helpers `func` calls, itself or in a macro."""
        if (names := self._callees.get(func)) is not None: return names
        code = mask(_source(func))

        names = set(CALL_SITE_PATTERN.findall(code))
        unread, read = set(_WORD.findall(code)) & self._macros.keys(), set()
        while unread:
            read.add(macro := unread.pop())
            names |= self._macros[macro]
            unread |= (self._macros[macro] & self._macros.keys()) - read

        self._callees[func] = (names & self._helpers.keys()) - {func.name}
        return self._callees[func]

    def _check(self, caller: FunctionDef, callee: FunctionDef) -> None:
        here = SourceLocation(self._module, callee.line_start)
        if caller.exported and not any(f.exported for f in self._helpers[callee.name]):
            raise TlangAttributeError(
                f"'{caller.name}' is exported and calls '{callee.name}', which isn't. "
                f"Add [export()] to '{callee.name}'.", here,
            )
        if callee.conditional:
            raise TlangAttributeError(
                f"'{caller.name}' calls '{callee.name}', which is inside an #if. "
                f"Add [export()] to '{callee.name}'.", here,
            )
        if callee.name in GLSL_FUNCTIONS and callee not in self._warned:
            self._warned.add(callee)
            logger.warning("%s: '%s' is used instead of GLSL's own function of that name. "
                           "Rename it, or add [export()] if that is meant.", here, callee.name)
