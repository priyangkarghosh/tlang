# -------------------------------------------------------------
# @file          shader_processor.py
# @author        Priyangkar Ghosh
# @created       2025-06-10
# @description   Reads a module: its functions, attributes, constants, programs and interfaces.
# @license       MIT
# -------------------------------------------------------------

import logging
logger = logging.getLogger(__name__)

import difflib
import re
from dataclasses import dataclass
from typing import Any

from tlang.compiler.extern_structs import module_structs, struct_literal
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
    InterfaceTable,
    check_extern_value,
    emit_glsl,
    extern_literal,
    is_arrayed,
)
from tlang.shader_source_line import ShaderSourceLine, line_directive
from tlang.shader_stages import ShaderStage
from tlang.shader_utils import EXTENSION_GROUPS, mask_comments_and_strings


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
        self.resolved_interfaces = InterfaceTable()
        self.diagnostics = Diagnostics(strict=strict)

        self.funcs = FunctionManager.extract_funcs(self.name, self.src, self.src_map)
        self.glob_attrs = AttributeManager.process_attrs(self.name, self.src_map, self.funcs, strict=strict)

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

    def resolve_externs(self, constants: dict[str, Any]) -> None:
        """Gives each `[extern]` its value, or raises with every one it can't.

        Must run before `DependencyManager.register`, which copies the text.
        """
        problems: list[str] = []
        structs = None
        for decl in self.funcs.externs:
            if decl.precompile:
                continue  # each value makes a variant

            if decl.type_name not in EXTERN_TYPES:
                structs = structs if structs is not None else self._structs_before()
                literal = self._resolve_struct_extern(decl, constants, structs, problems)
                if literal is not None:
                    decl.value, decl.literal, decl.resolved = constants[decl.name], literal, True
                    self.src_map[decl.line].data = f'const {decl.type_name} {decl.name} = {literal};' + decl.trailing
                continue

            if decl.name in constants:
                value = constants[decl.name]
            elif decl.has_default:
                value = decl.default_value
            else:
                problems.append(
                    f"{decl.location}: [extern] {decl.type_name} {decl.name} is required but "
                    f"'{decl.name}' was not supplied -- add constants={{'{decl.name}': <{decl.type_name}>, "
                    f"...}} to ShaderManager(...), or give it a default: "
                    f"'[extern] {decl.type_name} {decl.name} = ...;'"
                )
                continue

            if (bad := check_extern_value(decl.type_name, value)) is not None:
                problems.append(
                    f"{decl.location}: [extern] {decl.type_name} {decl.name} expects {bad}"
                )
                continue

            decl.value = value
            decl.literal = extern_literal(decl.type_name, value)
            decl.resolved = True
            # `trailing` ends in the newline
            self.src_map[decl.line].data = f'const {decl.type_name} {decl.name} = {decl.literal};' + decl.trailing

        if problems:
            message = '\n'.join(problems)
            if self.strict: raise TlangAttributeError(message)
            for line in problems: logger.warning("%s (continuing: strict=False)", line)

    def _structs_before(self) -> dict[str, tuple[int, Any]]:
        """The module's structs, with the line each starts on."""
        lines = sorted(self.src_map)
        text = ''.join(self.src_map[i].data for i in lines)
        starts, offset = [], 0
        for i in lines:
            starts.append((offset, i))
            offset += len(self.src_map[i].data)
        found = {}
        for name, struct in module_structs(text).items():
            line = next(i for start, i in reversed(starts) if start <= struct.offset)
            found[name] = (line, struct)
        return found

    def _resolve_struct_extern(self, decl, constants: dict[str, Any], structs: dict[str, tuple[int, Any]],
                               problems: list[str]) -> str | None:
        if decl.type_name not in structs or structs[decl.type_name][0] >= decl.line:
            problems.append(f"{decl.location}: [extern] {decl.type_name} {decl.name}: '{decl.type_name}' is not a "
                            f"struct declared earlier in this module (an [extern] takes "
                            f"{', '.join(sorted(EXTERN_TYPES))} or such a struct)")
            return None
        if decl.name not in constants:
            problems.append(f"{decl.location}: [extern] {decl.type_name} {decl.name} is required but '{decl.name}' "
                            f"was not supplied -- add constants={{'{decl.name}': <a mapping of "
                            f"{decl.type_name}'s members>, ...}} to ShaderManager(...)")
            return None
        try:
            return struct_literal(decl.type_name, constants[decl.name], {n: s for n, (_, s) in structs.items()},
                                  decl.name)
        except ValueError as exc:
            problems.append(f"{decl.location}: [extern] {decl.type_name} {decl.name}: {exc}")
            return None

    def _process_global_attrs(self) -> None:
        # all are checked before any raises
        problems: list[str] = []
        program_locs: dict[str, SourceLocation | None] = {}
        referenced: set[str] = set()

        for attr in self.glob_attrs:
            if attr.name != 'program' and (attr.kwargs or not attr.args):
                problems.append(f"{attr.location}: [{attr.name}] takes names, as in {REGISTRY.get(attr.name).example}")
            match attr.name:
                case 'program':
                    self._process_program_attr(attr, program_locs, referenced, problems)

                case 'include':
                    self.dps.update(attr.args)
                    self.include_lines.update((dep, attr.location.line) for dep in attr.args if attr.location)

                case 'extend':
                    for name in attr.args:
                        if name not in EXTENSION_GROUPS and not name.startswith('GL_'):
                            problems.append(f"{attr.location}: [extend]: '{name}' is neither a GL_ extension nor one "
                                            f"of {', '.join(EXTENSION_GROUPS)}.{_did_you_mean(name, list(EXTENSION_GROUPS))}")
                        self.ext.update(f'{ext} : enable' for ext in EXTENSION_GROUPS.get(name, [name]))

        self._warn_orphan_stage_functions(referenced)

        if problems:
            message = '\n'.join(problems)
            if self.strict: raise TlangAttributeError(message)
            for line in problems: logger.warning("%s (continuing: strict=False)", line)

    def _process_program_attr(
        self, attr: Attribute, program_locs: dict[str, SourceLocation | None],
        referenced: set[str], problems: list[str],
    ) -> None:
        """Checks a `[program(...)]`, recording it or adding what is wrong to `problems`."""
        loc = attr.location
        stage_args = dict(attr.kwargs)
        name, *unnamed = attr.args or [stage_args.pop('name')]
        for arg in unnamed:
            problems.append(f"{loc}: Program '{name}': '{arg}' needs its stage's name, as in vertex='{arg}'")

        if (prev := program_locs.get(name)) is not None:
            problems.append(f"{loc}: Program '{name}' is already defined (first defined at {prev})")
            return
        program_locs[name] = loc
        if any(f.stage is ShaderStage.COMP for f in self.funcs.keyed_items.get(name, ())):
            problems.append(f"{loc}: Program '{name}' has the name of a kernel. Rename one.")
            return

        ok = not unnamed
        stages: dict[ShaderStage, FunctionDef] = {}
        state: dict[str, str] = {}
        for token, entry_name in stage_args.items():
            if (choices := DRAW_CHOICES.get(token)) is not None:
                state[token] = entry_name
                if entry_name in choices: continue
                suggestion = _did_you_mean(entry_name, choices)
                problems.append(f"{loc}: Program '{name}': {token} is {' or '.join(choices)}, not '{entry_name}'.{suggestion}")
                ok = False
                continue
            if token not in (valid := sorted([*(s.value for s in _RASTER_STAGES), *DRAW_CHOICES])):
                suggestion = _did_you_mean(token, valid)
                problems.append(f"{loc}: Program '{name}': unknown stage or setting '{token}' (valid: {', '.join(valid)}).{suggestion}")
                ok = False
                continue
            stage = ShaderStage(token)

            if not (candidates := self.funcs.keyed_items.get(entry_name)):
                suggestion = _did_you_mean(entry_name, sorted(self.funcs.keyed_items))
                problems.append(f"{loc}: Program '{name}': {token}='{entry_name}' -- no such function.{suggestion}")
                ok = False
                continue
            if len(candidates) > 1:
                problems.append(f"{loc}: Program '{name}': {token}='{entry_name}' is ambiguous ({len(candidates)} overloads of '{entry_name}' exist)")
                ok = False
                continue
            fn = candidates[0]

            if fn.stage is None:
                problems.append(f"{loc}: Program '{name}': {token}='{entry_name}' has no stage, such as [vertex]")
                ok = False
                continue

            if fn.stage != stage:
                problems.append(
                    f"{loc}: Program '{name}': {token}='{entry_name}' is in the {stage.value} slot, "
                    f"but '{entry_name}' is [{fn.stage.value}], not [{stage.value}]"
                )
                ok = False
                continue

            stages[stage] = fn

        if ShaderStage.VERT.value not in stage_args and not unnamed:
            problems.append(f"{loc}: Program '{name}' requires a vertex stage entry point (vertex=...); none was given")
            ok = False
        if ShaderStage.TESC in stages and ShaderStage.TESE not in stages:
            problems.append(f"{loc}: Program '{name}' has a tess_control stage but no tess_eval stage, which it needs")
            ok = False
        # TESE without TESC is legal: its patch size is from glPatchParameteri

        if not ok: return
        referenced.update(fn.name for fn in stages.values())
        self.programs[name] = PipelineDef(name, stages, loc, DrawState(**state))

    def _warn_orphan_stage_functions(self, referenced: set[str]) -> None:
        """Warns of a raster stage that no program uses."""
        for func in self.funcs.items:
            if func.stage is None or func.stage not in _RASTER_STAGES or func.name in referenced: continue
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

        if problems:
            problems = list(dict.fromkeys(problems))  # stages may share a struct
            if self.strict: raise TlangAttributeError('\n'.join(problems))
            for line in problems: logger.warning("%s (continuing: strict=False)", line)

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

            a_txt, b_txt = self._first_signature_diff(decl_a, decl_b)
            problems.append(
                f"{self.name}: program '{pdef.name}': '{out_ref.name}' is declared differently in two "
                f"modules: {decl_a.location} has '{a_txt}' but {decl_b.location} has '{b_txt}'"
            )

    @staticmethod
    def _first_signature_diff(decl_a: InterfaceDecl, decl_b: InterfaceDecl) -> tuple[str, str]:
        def render(m) -> str:
            return ' '.join(f"{' '.join(m.qualifiers)} {m.type_name} {m.name}{m.array}".split())

        a_members, b_members = decl_a.members, decl_b.members
        for i in range(max(len(a_members), len(b_members))):
            a_txt = render(a_members[i]) if i < len(a_members) else '<nothing>'
            b_txt = render(b_members[i]) if i < len(b_members) else '<nothing>'
            if a_txt != b_txt: return a_txt, b_txt
        return '', ''
