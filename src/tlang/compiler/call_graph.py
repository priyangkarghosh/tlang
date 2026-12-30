# -------------------------------------------------------------
# @file          call_graph.py
# @author        Priyangkar Ghosh
# @created       2026-12-11
# @description   Finds the functions that an entry point calls, in its module and those it includes.
# @license       MIT
# -------------------------------------------------------------

import logging
import re
from collections.abc import Callable, Iterator, Mapping

from tlang.compiler.dead_code import CALL_SITE_PATTERN
from tlang.compiler.glsl_scan import macro_bodies, mask, words
from tlang.errors import SourceLocation, TlangAttributeError
from tlang.frontend.function_manager import FunctionDef, param_type_signature
from tlang.shader_source_line import source_text
from tlang.shader_utils import GLSL_FUNCTIONS

logger = logging.getLogger(__name__)

_OUT = re.compile(r'\b(?:in)?out\b|,')


def _location(func: FunctionDef) -> SourceLocation:
    return SourceLocation(func.module, func.line_start)


def _header(func: FunctionDef) -> str:
    return ' '.join(f'{func.return_type} {func.name}({func.params})'.split())


def _fits(func: FunctionDef, abstract: FunctionDef) -> bool:
    """Whether `func` has the parameter types of `abstract`, as far as can be told."""
    ours, theirs = param_type_signature(func.params), param_type_signature(abstract.params)
    return ours == theirs or None in (ours, theirs)


def _passing(func: FunctionDef) -> tuple[list[str], list[str]]:
    """What `func` returns, and which of its parameters it writes."""
    return func.return_type.split(), _OUT.findall(func.params)


def _mismatch(func: FunctionDef, abstract: FunctionDef) -> TlangAttributeError:
    return TlangAttributeError(
        f"'{_header(func)}' isn't the '{_header(abstract)}' that {_location(abstract)} declares as "
        f"[abstract]. Give it that return type and those parameters", _location(func))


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
        self._abstracts = [f for found in funcs.values() for f in found if f.abstract]
        for module, found in funcs.items():
            helpers = self._helpers[module] = {}
            self._stages[module] = {f.name: f for f in found if f.stage is not None}
            for f in found:
                if f.stage is None: helpers.setdefault(f.name, []).append(f)

            text = '\n'.join([texts[module], *(line for f in found for line in (*f.config, source_text(f.line_body)))])
            self._macros[module] = {name: words(body).keys() for name, body in macro_bodies(text).items()}

        self._callees: dict[FunctionDef, list[FunctionDef]] = {}
        self._warned: set[FunctionDef] = set()

    def linked(
        self, entry: FunctionDef, module: str, *, complete: bool = True,
    ) -> list[FunctionDef]:
        """The functions `entry` needs in `module`, each after those it calls, as GLSL wants.

        Unless `complete`, an abstract one may have no definition.
        """
        ordered: list[FunctionDef] = []
        seen: set[FunctionDef] = set()

        def defined(called: list[FunctionDef]) -> Iterator[FunctionDef]:
            for f in called:
                if f.abstract: yield from self._definitions(f, entry, module, complete)
                else: yield f

        def add(caller: FunctionDef) -> None:
            for callee in defined(self._called_by(caller)):
                if callee in seen: continue
                seen.add(callee)
                add(callee)
                ordered.append(callee)
        add(entry)

        # a module's calls to a GLSL function come before another's function of that name
        order = list(dict.fromkeys([*self._includes(entry.module), *self._includes(module)]))
        ordered.sort(key=lambda f: order.index(f.module))
        self._check(ordered, [f for f in self._abstracts if f.module in order])
        return ordered

    def _definitions(
        self, abstract: FunctionDef, entry: FunctionDef, module: str, complete: bool,
    ) -> list[FunctionDef]:
        """The definition of `abstract` that `entry`'s own file sees, or else the one `module` does.

        More than one if several includes of the file define it.
        """
        name, declarer = abstract.name, abstract.module
        others: list[FunctionDef] = []
        for scope in (entry.module, module):
            # one that the declaring file sees itself would hide those of all that include it
            seen = [f for f in self._visible(scope, name)
                    if not f.abstract and f.module not in self._includes(declarer)]
            if found := [f for f in seen if _fits(f, abstract)]: return found
            others += seen

        if not complete: return []
        if others: raise _mismatch(others[0], abstract)
        if module == declarer:
            raise TlangAttributeError(
                f"'{entry.name}' needs '{name}', which is [abstract]. Move its [program(...)] or "
                f"kernel to a file that includes '{declarer}' and defines '{name}'",
                _location(abstract))
        raise TlangAttributeError(
            f"'{module}' includes '{declarer}' but doesn't define '{name}', which '{entry.name}' "
            f"needs. Add '{_header(abstract)} {{ ... }}', as {_location(abstract)} declares it",
            SourceLocation(module))

    def _called_by(self, func: FunctionDef) -> list[FunctionDef]:
        if (found := self._callees.get(func)) is not None: return found
        found = self._callees[func] = []
        for name in sorted(self._names(func)): found += self._visible(func.module, name)
        return found

    def _visible(self, module: str, name: str) -> list[FunctionDef]:
        """The functions that `name` is in `module`, its own first."""
        *included, own = self._includes(module)
        mine = self._helpers[own].get(name, [])
        # an include's is hidden by one of the module's own
        hidden = {param_type_signature(f.params) for f in mine} - {None}
        return [*mine, *(f for dep in included for f in self._helpers[dep].get(name, ())
                         if param_type_signature(f.params) not in hidden)]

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

    def _check(self, funcs: list[FunctionDef], abstracts: list[FunctionDef]) -> None:
        for abstract in abstracts:
            types = param_type_signature(abstract.params)
            for f in funcs:
                if f.name != abstract.name or param_type_signature(f.params) != types: continue
                if _passing(f) != _passing(abstract): raise _mismatch(f, abstract)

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
