# -------------------------------------------------------------
# @file          shader_processor.py
# @author        Priyangkar Ghosh
# @created       2025-06-10
# @description   Reads a module: its functions, attributes, constants, programs and interfaces.
# @license       MIT
# -------------------------------------------------------------

import bisect
import difflib
import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from itertools import zip_longest
from typing import Any

from tlang.compiler.enums import EnumScope, declare_enums, declared_names
from tlang.compiler.extern_structs import module_structs, struct_literal, struct_values
from tlang.compiler.extern_types import ExternStruct, extern_enums
from tlang.compiler.struct_args import StructScope, check_function_structs, declare_structs
from tlang.frontend.attribute import Attribute
from tlang.frontend.attribute_handlers import REGISTRY
from tlang.frontend.attribute_manager import AttributeManager
from tlang.frontend.attribute_registry import Diagnostics, FuncCtx, StageConfig, bind_params
from tlang.draw_state import DRAW_CHOICES, DrawState
from tlang.errors import SourceLocation, TlangAttributeError, TlangSyntaxError
from tlang.frontend.function_manager import FunctionDef, FunctionManager, InterfaceRef
from tlang.frontend.interface_registry import (
    EXTERN_TYPES,
    ExternConst,
    InterfaceDecl,
    InterfaceKind,
    InterfaceMember,
    InterfaceTable,
    check_extern_value,
    emit_glsl,
    extern_literal,
    is_arrayed,
)
from tlang.shader_source_line import ShaderSourceLine, line_directive
from tlang.shader_stages import ShaderStage
from tlang.shader_utils import EXTENSION_GROUPS, mask_comments_and_strings

logger = logging.getLogger(__name__)


@dataclass(slots=True, frozen=True)
class PipelineDef:
    """A `[program(...)]` that has been checked."""
    name: str
    stages: dict[ShaderStage, FunctionDef]
    location: SourceLocation | None = None
    state: DrawState = DrawState()


# a compute shader is a kernel, not part of a program
_RASTER_STAGES: frozenset[ShaderStage] = frozenset({
    ShaderStage.VERT, ShaderStage.FRAG, ShaderStage.GEOM, ShaderStage.TESC, ShaderStage.TESE,
})


def _did_you_mean(name: str, candidates: list[str]) -> str:
    matches = difflib.get_close_matches(name, candidates, n=1)
    return f" Did you mean '{matches[0]}'?" if matches else ""


def first_difference(a: InterfaceDecl, b: InterfaceDecl) -> tuple[str, str]:
    """The first member of each that the other doesn't have there."""
    def render(m: InterfaceMember | None) -> str:
        return ' '.join([*m.qualifiers, m.type_name, m.name + m.array]) if m else '<nothing>'

    members = ((render(x), render(y)) for x, y in zip_longest(a.members, b.members))
    return next((pair for pair in members if pair[0] != pair[1]), ('', ''))


# those that tlang has another way to say
_DIRECTIVES = {'version': "tlang writes the #version, so remove it", 'include': 'write [include(module)]'}
_DIRECTIVE = re.compile(r'^[ \t]*#[ \t]*(version|include)\b', re.MULTILINE)


class ShaderProcessor:
    def __init__(self, name: str, src: str, strict: bool = True) -> None:
        self.name, self.src, self.strict = name, src, strict
        self.src_map: dict[int, ShaderSourceLine] = {
            index: ShaderSourceLine(name, line)
            for index, line in enumerate(re.findall(r'[^\n]*\n|[^\n]+', src), start=1)
        }

        for m in _DIRECTIVE.finditer(mask_comments_and_strings(src)):
            line = SourceLocation(name, src.count('\n', 0, m.start()) + 1)
            Diagnostics(strict).fail(f'#{m.group(1)}: {_DIRECTIVES[m.group(1)]}', line, TlangSyntaxError)

        self.dps: set[str] = set()
        self.include_lines: dict[str, int | None] = {}
        self.ext: set[str] = set()
        self.programs: dict[str, PipelineDef] = {}
        self._program_attrs: list[Attribute] = []
        self.resolved_interfaces = InterfaceTable()
        self.diagnostics = Diagnostics(strict=strict)

        self.funcs = FunctionManager.extract_funcs(self.name, self.src, self.src_map)
        self.glob_attrs = AttributeManager.process_attrs(self.name, self.src_map, self.funcs, strict=strict)
        self.enums = self._keeping_externs(lambda: declare_enums(self.src_map))
        self.structs = self._keeping_externs(lambda: declare_structs(self.src_map))
        for func in self.funcs.items: check_function_structs(func)
        self.extern_enums = extern_enums(self.enums, self.funcs.extern_types)
        # the planner reads them, as their members may be the structs of the module's includes
        self.extern_structs: dict[str, ExternStruct] = {}

        self._process_function_attrs()
        self._process_global_attrs()

    @property
    def interfaces(self) -> InterfaceTable:
        """The interfaces this module declares itself."""
        return self.funcs.interfaces

    @property
    def externs(self) -> dict[str, ExternConst]:
        """The module's `[extern]` constants by name, with values once `resolve_externs` has run."""
        return {e.name: e for e in self.funcs.externs}

    def _keeping_externs[T](self, rewrite: Callable[[], T]) -> T:
        """Runs a pass that writes the module's text again.

        An [extern] that has no value yet is written from what follows it on its line, which the
        pass may change.
        """
        externs = [e for e in self.funcs.externs if not e.resolved]
        before = {e.line: self.src_map[e.line].data for e in externs}
        result = rewrite()
        for extern in externs:
            if (now := self.src_map[extern.line].data) != before[extern.line]: extern.trailing = now
        return result

    def hidden(self) -> dict[str, dict[str, int]]:
        """What it declares without `[extern]`, which Python can't read: the line of each, by kind."""
        marked = {(decl.kind, decl.name) for decl in self.funcs.extern_types}
        return {
            'enum': {e.name: e.line for e in self.enums if ('enum', e.name) not in marked},
            'struct': {s.name: s.line for s in self.structs if ('struct', s.name) not in marked},
            'constant': {d.name: d.line for d in self.funcs.decls
                         if d.kind == 'const' and d.name not in self.externs},
        }

    def declared_names(self) -> dict[str, tuple[str, SourceLocation]]:
        """What the module declares but its enums, by name: what it is, and where."""
        return declared_names(self.name, self.src_map, self.funcs, self.interfaces)

    def lower_enums(self, scope: EnumScope) -> None:
        """Writes the enums the module sees as GLSL: in its text, functions, interfaces and defaults."""
        self._keeping_externs(lambda: scope.lower_lines(self.src_map))
        for func in (*self.funcs.items, *self.funcs.abstracts): scope.lower_function(func)
        for decl in list(self.interfaces):
            members = tuple(replace(m, type_name=scope.type_of(m.type_name)) for m in decl.members)
            if members != decl.members: self.interfaces.replace(replace(decl, members=members))
        self.structs = tuple(struct.lowered(scope.lower) for struct in self.structs)

    def lower_constructors(self, scope: StructScope) -> None:
        """Writes the calls of the structs the module sees as GLSL's, in its text and functions."""
        self._keeping_externs(lambda: scope.lower_lines(self.src_map))
        for func in self.funcs.items: scope.lower_function(func)

    def _report(self, problems: list[str]) -> None:
        problems = list(dict.fromkeys(problems))  # stages may share a struct
        if problems and self.strict: raise TlangAttributeError('\n'.join(problems))
        for line in problems: logger.warning("%s (continuing: strict=False)", line)

    def resolve_externs(self, constants: dict[str, Any]) -> None:
        """Gives each `[extern]` its value, or raises with every one it can't.

        Must run before `DependencyManager.register`, which copies the text.
        """
        problems: list[str] = []
        structs = None
        for decl in self.funcs.externs:
            if decl.precompile: continue  # each value makes a variant
            if decl.type_name not in EXTERN_TYPES:
                structs = structs or self._structs_before()
            of = None if decl.type_name in EXTERN_TYPES else structs
            try: decl.value, decl.literal = self._extern_value(decl, constants, of)
            except ValueError as exc:
                problems.append(f"{decl.location}: [extern] {decl.type_name} {decl.name}{exc}")
                continue
            decl.resolved = True
            # `trailing` ends in the newline
            self.src_map[decl.line].data = \
                f'const {decl.type_name} {decl.name} = {decl.literal};{decl.trailing}'

        self._report(problems)

    def _extern_value(
        self, decl: ExternConst, constants: dict[str, Any],
        structs: dict[str, tuple[int, Any]] | None,
    ) -> tuple[Any, str]:
        """The constant's value, a struct's as a dict of its members, and the value in GLSL.

        Raises ValueError with the end of a message.
        """
        name, kind = decl.name, decl.type_name
        if structs is not None and (kind not in structs or structs[kind][0] >= decl.line):
            raise ValueError(
                f": '{kind}' is not a struct declared earlier in this module (an [extern] takes "
                f"{', '.join(sorted(EXTERN_TYPES))} or such a struct)")
        if name not in constants and not decl.has_default:
            members = f"<{kind}'s members, as a mapping or an object>"
            value = f'<{kind}>' if structs is None else members
            default = '' if structs is not None else \
                f", or give it a default: '[extern] {kind} {name} = ...;'"
            raise ValueError(
                f" is required but '{name}' was not supplied -- add constants={{'{name}': {value}, "
                f"...}} to ShaderManager(...){default}")

        value = constants.get(name, decl.default_value)
        if structs is not None:
            known = {n: s for n, (_, s) in structs.items()}
            try: values = struct_values(kind, value, known, name)
            except ValueError as exc: raise ValueError(f': {exc}') from None
            return values, struct_literal(kind, values, known)
        if bad := check_extern_value(kind, value): raise ValueError(f' expects {bad}')
        return value, extern_literal(kind, value)

    def _structs_before(self) -> dict[str, tuple[int, Any]]:
        """The module's structs, with the line each starts on."""
        lines = sorted(self.src_map)
        starts, offset = [], 0
        for i in lines:
            starts.append(offset)
            offset += len(self.src_map[i].data)
        found = module_structs(''.join(self.src_map[i].data for i in lines))
        return {name: (lines[bisect.bisect(starts, struct.offset) - 1], struct)
                for name, struct in found.items()}

    def _process_global_attrs(self) -> None:
        # all are checked before any raises
        problems: list[str] = []
        for attr in self.glob_attrs:
            if attr.name != 'program' and (attr.kwargs or not attr.args):
                problems.append(f"{attr.location}: [{attr.name}] takes names, as in {REGISTRY.get(attr.name).example}")
            match attr.name:
                case 'program':
                    self._program_attrs.append(attr)

                case 'include':
                    self.dps.update(attr.args)
                    self.include_lines.update((dep, attr.location.line) for dep in attr.args if attr.location)

                case 'extend':
                    for name in attr.args:
                        if name not in EXTENSION_GROUPS and not name.startswith('GL_'):
                            problems.append(f"{attr.location}: [extend]: '{name}' is neither a GL_ extension nor one "
                                            f"of {', '.join(EXTENSION_GROUPS)}.{_did_you_mean(name, list(EXTENSION_GROUPS))}")
                        self.ext.update(f'{ext} : enable' for ext in EXTENSION_GROUPS.get(name, [name]))

        self._report(problems)
        if not self.dps: self.link_programs()  # others wait for their includes

    def link_programs(self, included: Iterable['ShaderProcessor'] = ()) -> None:
        """Finds each program's stages, here or in the included modules."""
        problems: list[str] = []
        program_locs: dict[str, SourceLocation | None] = {}
        theirs: dict[str, list[FunctionDef]] = {}
        for module in included:
            for func in module.funcs.items:
                if func.stage is not None: theirs.setdefault(func.name, []).append(func)

        for attr in self._program_attrs: self._process_program_attr(attr, program_locs, theirs, problems)
        self._program_attrs = []
        self._report(problems)

    def _process_program_attr(
        self, attr: Attribute, program_locs: dict[str, SourceLocation | None],
        theirs: dict[str, list[FunctionDef]], problems: list[str],
    ) -> None:
        """Checks a `[program(...)]`, recording it or adding what is wrong to `problems`."""
        loc = attr.location
        stage_args = dict(attr.kwargs)
        name, *unnamed = attr.args or [stage_args.pop('name')]
        wrong = len(problems)
        for arg in unnamed:
            problems.append(f"{loc}: Program '{name}': '{arg}' needs its stage's name, as in vertex='{arg}'")

        if (prev := program_locs.get(name)) is not None:
            problems.append(f"{loc}: Program '{name}' is already defined (first defined at {prev})")
            return
        program_locs[name] = loc
        if any(f.stage is ShaderStage.COMP for f in self.funcs.keyed_items.get(name, ())):
            problems.append(f"{loc}: Program '{name}' has the name of a kernel. Rename one.")
            return

        stages: dict[ShaderStage, FunctionDef] = {}
        state: dict[str, str] = {}
        valid = sorted([*(s.value for s in _RASTER_STAGES), *DRAW_CHOICES])

        def problem(text: str) -> None: problems.append(f"{loc}: Program '{name}'{text}")

        for token, value in stage_args.items():
            if token not in valid:
                problem(f": unknown stage or setting '{token}' (valid: {', '.join(valid)})."
                        f"{_did_you_mean(token, valid)}")
                continue
            if (choices := DRAW_CHOICES.get(token)) is not None:
                state[token] = value
                if value not in choices:
                    problem(f": {token} is {' or '.join(choices)}, not '{value}'."
                            f"{_did_you_mean(value, choices)}")
                continue

            # one of its own hides an include's
            overloads = self.funcs.keyed_items.get(value) or theirs.get(value, [])
            stage = overloads[0].stage if overloads else None
            if not overloads:
                problem(f": {token}='{value}' -- no such function."
                        f"{_did_you_mean(value, sorted([*self.funcs.keyed_items, *theirs]))}")
            elif len(overloads) > 1:
                where = ' and '.join(str(SourceLocation(f.module, f.line_start)) for f in overloads)
                problem(f": {token}='{value}' is ambiguous, as there is one at {where}")
            elif stage is None: problem(f": {token}='{value}' has no stage, such as [vertex]")
            elif stage != token:
                problem(f": {token}='{value}' is in the {token} slot, but '{value}' is "
                        f"[{stage.value}], not [{token}]")
            else: stages[stage] = overloads[0]

        if 'vertex' not in stage_args and not unnamed:
            problem(' requires a vertex stage entry point (vertex=...); none was given')
        # the other way round is legal: its patch size is from glPatchParameteri
        if ShaderStage.TESC in stages and ShaderStage.TESE not in stages:
            problem(' has a tess_control stage but no tess_eval stage, which it needs')

        if len(problems) > wrong: return
        self.programs[name] = PipelineDef(name, stages, loc, DrawState(**state))

    def warn_unused_stages(self, used: set[FunctionDef]) -> None:
        """Warns of each raster stage that no program uses."""
        for func in self.funcs.items:
            if func.stage not in _RASTER_STAGES or func in used: continue
            logger.warning(
                "%s: function '%s' has stage '%s' but is not referenced by any [program(...)] -- likely a typo or a stale entry point",
                SourceLocation(self.name, func.line_start), func.name, func.stage.value,
            )

    def _process_function_attrs(self) -> None:
        stages: dict[str, FunctionDef] = {}
        for func in self.funcs.items:
            self._resolve_func(func)
            if func.stage is None or (other := stages.setdefault(func.name, func)) is func: continue
            first, second = (SourceLocation(self.name, f.line_start) for f in (other, func))
            self.diagnostics.fail(f"'{func.name}' is two stages, at {first} and at {second}. Rename one, or put any "
                                  f"#if inside it.", second)
        if not stages: self._warn_of_main()

    def _warn_of_main(self) -> None:
        main = next((f for f in self.funcs.items if f.name == 'main'), None)
        if main is None: return
        logger.warning(
            "%s: 'main' is not an entry point, so this file has nothing to run. Put [compute(8)] above it, in place "
            "of a layout(local_size_x = 8) in; or [vertex] or [fragment] for a stage that draws",
            SourceLocation(self.name, main.line_start),
        )

    def _resolve_func(self, func: FunctionDef) -> None:
        if not func.attrs: return
        config = StageConfig()
        others: list[Attribute] = []
        location = func.attrs[0].location
        for attr in func.attrs:
            spec = REGISTRY.get(attr.name)
            if spec.stage is None:
                others.append(attr)
                continue
            if func.stage:
                self.diagnostics.fail(f"'{func.name}' is already a {func.stage.value} stage", attr.location)
                continue

            func.stage, location = spec.stage, attr.location
            args = bind_params(spec.params, attr)
            for p in spec.params:
                if (token := p.render(args[p.name])) is not None:
                    config.set_layout(p.direction, dict([token]), f'[{attr.name}] at {attr.location}')

        if func.stage is None:
            self.diagnostics.fail(f"[{others[0].name}] goes on a stage, such as a [compute] function, "
                                  f"which '{func.name}' isn't", location)

        for attr in others:
            spec = REGISTRY.get(attr.name)
            spec.handler(FuncCtx(self.name, attr, func, config), bind_params(spec.params, attr))

        func.config = config.emit(location)

    _PIPELINE_ORDER: tuple[ShaderStage, ...] = (
        ShaderStage.VERT, ShaderStage.TESC, ShaderStage.TESE, ShaderStage.GEOM, ShaderStage.FRAG,
    )

    def resolve_interfaces(self, table: InterfaceTable) -> None:
        """Writes the GLSL of each `[in(...)]` and `[out(...)]`, or raises with every one that is wrong."""
        self.resolved_interfaces = table
        problems: list[str] = []
        quiet = Diagnostics(strict=False)

        for func in self.funcs.items:
            self._resolve_func_iface_refs(func, table, quiet, problems)
        for pdef in self.programs.values():
            self._validate_program_interfaces(pdef, table, quiet, problems)

        self._report(problems)

    def _resolve_func_iface_refs(
        self, func: FunctionDef, table: InterfaceTable, quiet: Diagnostics, problems: list[str],
    ) -> None:
        seen: dict[str, InterfaceRef] = {}
        named: set[str] = set()
        for ref in func.iface_refs:
            if (existing := seen.get(ref.direction)) is not None:
                problems.append(
                    f"{ref.location}: [{ref.direction}({ref.name})]: function '{func.name}' "
                    f"already declares an '{ref.direction}' interface ('{existing.name}' at {existing.location}); "
                    f"a stage may reference one interface per direction"
                )
                continue
            seen[ref.direction] = ref

            if func.stage is ShaderStage.COMP:
                problems.append(
                    f"{ref.location}: [{ref.direction}({ref.name})]: function '{func.name}' is a compute stage; "
                    f"compute has no stage interface direction to attach '{ref.name}' to"
                )
                continue

            if (decl := table.resolve(ref.name, ref.location, quiet)) is None:
                suggestion = _did_you_mean(ref.name, sorted(d.name for d in table))
                if not ref.name.isidentifier(): suggestion = f" For GLSL, write [glsl({ref.direction} {ref.name};)]."
                problems.append(
                    f"{ref.location}: [{ref.direction}({ref.name})]: no interface named '{ref.name}' is declared "
                    f"or included.{suggestion}"
                )
                continue

            if decl.kind is not InterfaceKind.VARYINGS:
                problems.append(
                    f"{ref.location}: [{ref.direction}({ref.name})]: '{ref.name}' is a {decl.kind.value} interface "
                    f"(declared {decl.location}), not varyings; only a [varyings] declaration can be "
                    f"referenced with [{ref.direction}(...)]"
                )
                continue

            if both := ', '.join(f"'{m.name}'" for m in decl.members if m.name in named):
                problems.append(f"{ref.location}: '{func.name}' has {both} in its [in(...)] and its [out(...)], "
                                f"which need different names")
                continue
            named |= {m.name for m in decl.members}

            arrayed = func.stage is not None and is_arrayed(func.stage, ref.direction)
            try:
                lines = emit_glsl(decl, direction=ref.direction, arrayed=arrayed)
            except (TlangSyntaxError, TlangAttributeError) as e:
                problems.append(str(e))  # has its location
                continue

            at = line_directive(ref.location.line, ref.location.module)
            func.config += (text for line in lines for text in (at, line))

    def _validate_program_interfaces(
        self, pdef: PipelineDef, table: InterfaceTable, quiet: Diagnostics, problems: list[str],
    ) -> None:
        """Checks that the varyings of a program's neighbouring stages match.

        Skips a stage with neither an `[in]` nor an `[out]`, as it may declare its own in GLSL.
        """
        present = [s for s in self._PIPELINE_ORDER if s in pdef.stages]
        for stage_a, stage_b in zip(present, present[1:]):
            fn_a, fn_b = pdef.stages[stage_a], pdef.stages[stage_b]
            out_ref = next((r for r in fn_a.iface_refs if r.direction == 'out'), None)
            in_ref = next((r for r in fn_b.iface_refs if r.direction == 'in'), None)
            if out_ref is None or in_ref is None: continue

            if out_ref.name != in_ref.name:
                decl_a = table.resolve(out_ref.name, out_ref.location, quiet)
                declared_at = decl_a.location if decl_a else out_ref.location
                suggestion = _did_you_mean(in_ref.name, sorted(d.name for d in table))
                problems.append(
                    f"{self.name}: program '{pdef.name}': {stage_a.value} stage '{fn_a.name}' writes "
                    f"interface '{out_ref.name}' (declared {declared_at}) but {stage_b.value} stage "
                    f"'{fn_b.name}' reads '{in_ref.name}' (used at {in_ref.location}).{suggestion}"
                )
                continue

            decl_a = table.resolve(out_ref.name, out_ref.location, quiet)
            decl_b = table.resolve(in_ref.name, in_ref.location, quiet)
            if decl_a is None or decl_b is None or decl_a.signature == decl_b.signature: continue

            a_txt, b_txt = first_difference(decl_a, decl_b)
            problems.append(
                f"{self.name}: program '{pdef.name}': '{out_ref.name}' is declared differently in two "
                f"modules: {decl_a.location} has '{a_txt}' but {decl_b.location} has '{b_txt}'"
            )
