# -------------------------------------------------------------
# @file          call_graph.py
# @author        Priyangkar Ghosh
# @created       2026-12-11
# @description   Finds the functions that an entry point calls, in its module and those it includes.
# @license       MIT
# -------------------------------------------------------------

import logging
from collections.abc import Callable, Mapping

import regex as re

from tlang.compiler.dead_code import CALL_SITE_PATTERN
from tlang.compiler.glsl_scan import macro_bodies, mask, words
from tlang.errors import SourceLocation, TlangAttributeError
from tlang.frontend.function_manager import FunctionDef, param_type_signature
from tlang.shader_source_line import source_text
from tlang.shader_utils import GLSL_FUNCTIONS

logger = logging.getLogger(__name__)


def _location(func: FunctionDef) -> SourceLocation:
    return SourceLocation(func.module, func.line_start)


class CallGraph:
    """The calls between the functions of a tree of modules."""

    def __init__(
        self, funcs: Mapping[str, list[FunctionDef]], texts: Mapping[str, str],
        includes: Callable[[str], list[str]],
    ) -> None:
        """Each module's functions, its own text, and what gives its includes and itself, in order."""
        self._includes = includes
        self._helpers: dict[str, dict[str, list[FunctionDef]]] = {}
        self._stages: dict[str, dict[str, FunctionDef]] = {}
        self._macros: dict[str, dict[str, set[str]]] = {}
        for module, found in funcs.items():
            helpers = self._helpers[module] = {}
            self._stages[module] = {f.name: f for f in found if f.stage is not None}
            for f in found:
                if f.stage is None: helpers.setdefault(f.name, []).append(f)

            text = '\n'.join([texts[module], *(line for f in found for line in (*f.config, source_text(f.line_body)))])
            self._macros[module] = {name: words(body).keys() for name, body in macro_bodies(text).items()}

        self._callees: dict[FunctionDef, list[FunctionDef]] = {}
        self._warned: set[FunctionDef] = set()

    def linked(self, entry: FunctionDef) -> list[FunctionDef]:
        """The functions `entry` needs, each after those it calls, as GLSL wants."""
        ordered: list[FunctionDef] = []
        seen: set[FunctionDef] = set()

        def add(caller: FunctionDef) -> None:
            for callee in self._called_by(caller):
                if callee in seen: continue
                seen.add(callee)
                add(callee)
                ordered.append(callee)
        add(entry)

        # a module's calls to a GLSL function come before another's function of that name
        order = self._includes(entry.module)
        ordered.sort(key=lambda f: order.index(f.module))
        self._check(ordered)
        return ordered

    def _called_by(self, func: FunctionDef) -> list[FunctionDef]:
        if (found := self._callees.get(func)) is not None: return found
        found = self._callees[func] = []
        *included, own = self._includes(func.module)
        for name in sorted(self._names(func)):
            found += (mine := self._helpers[own].get(name, []))
            # an include's is hidden by one of the module's own
            hidden = {param_type_signature(f.params) for f in mine} - {None}
            found += (f for module in included for f in self._helpers[module].get(name, ())
                      if param_type_signature(f.params) not in hidden)
        return found

    def _names(self, func: FunctionDef) -> set[str]:
        """What `func` calls, itself or in a macro."""
        macros: dict[str, set[str]] = {}
        for module in self._includes(func.module): macros |= self._macros[module]

        code = mask(source_text(func.line_body)).partition('{')[2]
        names = set(CALL_SITE_PATTERN.findall(code))
        for name in names - macros.keys(): self._check_call(func, name)
        unread, read = words(code).keys() & macros.keys(), set()
        while unread:
            read.add(macro := unread.pop())
            names |= macros[macro]
            unread |= (macros[macro] & macros.keys()) - read
        return names

    def _check_call(self, caller: FunctionDef, name: str) -> None:
        modules = self._includes(caller.module)
        if not any(name in self._stages[m] for m in modules) or any(name in self._helpers[m] for m in modules): return
        raise TlangAttributeError(f"'{caller.name}' calls '{name}', which is a stage. Move what they share to a "
                                  f"function of its own.", _location(caller))

    def _check(self, funcs: list[FunctionDef]) -> None:
        first: dict[tuple[str, tuple[str, ...]], FunctionDef] = {}
        for f in funcs:
            # under an #if, another may take its place
            if not f.guard and (types := param_type_signature(f.params)) is not None:
                if (other := first.setdefault((f.name, types), f)) is not f:
                    raise TlangAttributeError(
                        f"'{f.name}({', '.join(types)})' is defined twice: at {_location(other)} and at "
                        f"{_location(f)}", _location(f),
                    )
            if f.name in GLSL_FUNCTIONS and f not in self._warned:
                self._warned.add(f)
                logger.warning("%s: '%s' is used instead of GLSL's own function of that name. Rename it, "
                               "unless that is meant.", _location(f), f.name)
