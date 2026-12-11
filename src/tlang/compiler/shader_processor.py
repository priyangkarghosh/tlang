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
from tlang.frontend.attribute_registry import AttrCtx, AttrSpec, Diagnostics, StageConfig, USE_ARG, bind_params, bind_update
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
from tlang.shader_source_line import ShaderSourceLine
from tlang.shader_stages import ShaderStage, _SHADER_STAGE_ALIASES
from tlang.shader_utils import EXTENSION_GROUPS, mask_comments_and_strings


@dataclass(slots=True, frozen=True)
class PipelineDef:
    """A `[program(...)]` that has been checked."""
    name: str
    stages: dict[ShaderStage, FunctionDef]
    location: SourceLocation | None = None


# a compute shader is a kernel, not part of a program
_RASTER_STAGES: frozenset[ShaderStage] = frozenset({
    ShaderStage.VERT, ShaderStage.FRAG, ShaderStage.GEOM, ShaderStage.TESC, ShaderStage.TESE,
})


def _did_you_mean(name: str, candidates: list[str]) -> str:
    matches = difflib.get_close_matches(name, candidates, n=1)
    return f" Did you mean '{matches[0]}'?" if matches else ""


class ShaderProcessor:
    def __init__(self, name: str, src: str, strict: bool = True) -> None:
        self.name, self.src, self.strict = name, src, strict
        self.src_map: dict[int, ShaderSourceLine] = {
            index: ShaderSourceLine(name, line)
            for index, line in enumerate(re.findall(r'[^\n]*\n|[^\n]+', src), start=1)
        }

        self.dps: set[str] = set()
        self.include_lines: dict[str, int | None] = {}
        self.ext: set[str] = set()
        self.programs: dict[str, PipelineDef] = {}
        self.resolved_interfaces = InterfaceTable()
        self.diagnostics = Diagnostics(strict=strict)

        self.funcs = FunctionManager.extract_funcs(self.name, self.src, self.src_map)
        self.glob_attrs = AttributeManager.process_attrs(self.name, self.src_map, self.funcs, strict=strict)

        self.module: dict[int, ShaderSourceLine] = {}
        self._process_function_attrs()
        self._process_global_attrs()
        self._create_module()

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

    # what an including module gets: all but the functions it doesn't export
    def _create_module(self) -> None:
        # the same line objects, so that a change to one shows in both
        self.module = self.src_map.copy()
        for func in self.funcs.items:
            if not func.stage and func.exported:
                for index, line in func.line_body.items():
                    here = self.module.get(index)
                    if here and mask_comments_and_strings(here.data).strip():
                        # another function's, or what comes after this one
                        parts = [line.data, here.data] if here is self.src_map.get(index) else [here.data, line.data]
                        line = ShaderSourceLine(line.vctx, ''.join(parts))
                    self.module[index] = line

    def _process_global_attrs(self) -> None:
        # all are checked before any raises
        problems: list[str] = []
        program_locs: dict[str, SourceLocation | None] = {}
        referenced: set[str] = set()

        for attr in self.glob_attrs:
            match attr.name:
                case 'program':
                    self._process_program_attr(attr, program_locs, referenced, problems)

                case 'include':
                    self.dps.update(attr.args)
                    self.include_lines.update((dep, attr.location.line) for dep in attr.args if attr.location)

                case 'extend':
                    for token in attr.args:
                        mapped = EXTENSION_GROUPS.get(token)
                        if mapped: self.ext.update([ext + ' : enable' for ext in mapped])
                        else: self.ext.add(token + ' : enable')

                case 'extend!' | 'require':
                    for token in attr.args:
                        mapped = EXTENSION_GROUPS.get(token)
                        if mapped: self.ext.update([ext + ' : require' for ext in mapped])
                        else: self.ext.add(token + ' : require')

                case _:
                    continue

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
        if not attr.args:
            problems.append(f"{loc}: Missing program name in [program(...)]")
            return
        name = attr.args[0]

        if (prev := program_locs.get(name)) is not None:
            problems.append(f"{loc}: Program '{name}' is already defined (first defined at {prev})")
            return
        program_locs[name] = loc

        ok = True
        by_stage: dict[ShaderStage, list[tuple[str, str]]] = {}
        for token, entry_name in attr.kwargs.items():
            if (stage := _SHADER_STAGE_ALIASES.get(token)) is None:
                valid = ', '.join(sorted(_SHADER_STAGE_ALIASES))
                suggestion = _did_you_mean(token, sorted(_SHADER_STAGE_ALIASES))
                problems.append(f"{loc}: Program '{name}': unknown stage kwarg '{token}' (valid: {valid}).{suggestion}")
                ok = False
                continue
            by_stage.setdefault(stage, []).append((token, entry_name))

        stages: dict[ShaderStage, FunctionDef] = {}
        for stage, entries in by_stage.items():
            if len(entries) > 1:
                shown = ', '.join(f"{k}='{v}'" for k, v in entries)
                problems.append(f"{loc}: Program '{name}': multiple aliases target the {stage.value} stage ({shown}); use only one")
                ok = False
                continue
            (alias, entry_name), = entries

            if stage not in _RASTER_STAGES:
                problems.append(f"{loc}: Program '{name}': {alias}='{entry_name}' -- compute shaders are dispatched as kernels, not linked into a [program(...)]")
                ok = False
                continue

            if not (candidates := self.funcs.keyed_items.get(entry_name)):
                suggestion = _did_you_mean(entry_name, sorted(self.funcs.keyed_items))
                problems.append(f"{loc}: Program '{name}': {alias}='{entry_name}' -- no such function.{suggestion}")
                ok = False
                continue
            if len(candidates) > 1:
                problems.append(f"{loc}: Program '{name}': {alias}='{entry_name}' is ambiguous ({len(candidates)} overloads of '{entry_name}' exist)")
                ok = False
                continue
            fn = candidates[0]

            if fn.stage is None:
                problems.append(f"{loc}: Program '{name}': {alias}='{entry_name}' names a plain helper function with no [shader(...)] stage")
                ok = False
                continue

            if fn.stage != stage:
                problems.append(
                    f"{loc}: Program '{name}': {alias}='{entry_name}' is in the {stage.value} slot, "
                    f"but '{entry_name}' is declared [shader('{fn.stage.value}')], not {stage.value}"
                )
                ok = False
                continue

            stages[stage] = fn

        if ShaderStage.VERT not in by_stage:
            problems.append(f"{loc}: Program '{name}' requires a vertex stage entry point (vert=...); none was given")
            ok = False
        if ShaderStage.TESC in stages and ShaderStage.TESE not in stages:
            problems.append(f"{loc}: Program '{name}' declares a tesc stage without a tese stage; GL requires both or neither (tese alone is fine, tesc alone is a link error)")
            ok = False
        # TESE without TESC is legal: its patch size is from glPatchParameteri

        if not ok: return
        referenced.update(fn.name for fn in stages.values())
        self.programs[name] = PipelineDef(name, stages, loc)

    def _warn_orphan_stage_functions(self, referenced: set[str]) -> None:
        """Warns of a raster stage that no program uses."""
        for func in self.funcs.items:
            if func.stage is None or func.stage not in _RASTER_STAGES or func.name in referenced: continue
            logger.warning(
                "%s: function '%s' has stage '%s' but is not referenced by any [program(...)] -- likely a typo or a stale entry point",
                SourceLocation(self.name, func.line_start), func.name, func.stage.value,
            )

    # the attribute of a stage's settings
    _META_NAMES: dict[ShaderStage, str] = {
        ShaderStage.FRAG: 'frag', ShaderStage.GEOM: 'geom',
        ShaderStage.TESC: 'tesc', ShaderStage.TESE: 'tese',
    }

    def _meta_spec(self, stage: ShaderStage | None) -> AttrSpec | None:
        if stage is None or (name := self._META_NAMES.get(stage)) is None: return None
        for spec in REGISTRY.rows(name):
            if spec.stages and stage in spec.stages: return spec
        return None

    def _process_function_attrs(self) -> None:
        for func in self.funcs.items:
            self._resolve_func(func)

    def _resolve_func(self, func: FunctionDef) -> None:
        stage_config = StageConfig()
        meta_spec = self._meta_spec(func.stage)
        settings: dict[str, Any] = {p.name: p.default for p in meta_spec.params} if meta_spec else {}

        for attr in func.attrs:
            canonical = REGISTRY.canonical(attr.name)

            # what it doesn't give keeps its value
            if meta_spec and canonical == meta_spec.name:
                settings.update(bind_update(meta_spec.params, attr, REGISTRY.canonical))
                continue

            spec = REGISTRY.resolve_stage(canonical, func.stage, attr.location, self.diagnostics)
            if spec is None: continue  # already in the diagnostics

            if spec.handler is not None:
                bound = bind_params(spec.params, attr, REGISTRY.canonical, spec.variadic)
                ctx = AttrCtx(shader_name=self.name, diagnostics=self.diagnostics, attr=attr, func=func, stage_config=stage_config)
                spec.handler(ctx, bound)
                continue

            if spec.sets is not None:
                slot, value = spec.sets
                if value is USE_ARG:
                    bound = bind_params(spec.params, attr, REGISTRY.canonical)
                    value = bound['value']
                settings[slot] = value
                continue

            logger.warning("Attribute '%s' resolved but has neither a handler nor `sets` -- ignoring", attr.name)

        # after all of them, so that the last of `[quads][triangles]` wins
        if meta_spec:
            by_direction: dict[str, dict[str, str | None]] = {}
            for p in meta_spec.params:
                if p.direction is None or p.render is None: continue
                if (tok := p.render(settings[p.name])) is None: continue
                by_direction.setdefault(p.direction, {})[tok[0]] = tok[1]
            for direction, tokens in by_direction.items():
                stage_config.set_layout(
                    direction, tokens, origin=f"stage defaults for '{func.stage.value}'" if func.stage else 'stage defaults',
                )

        func.config = stage_config.emit(func.name)

    _PIPELINE_ORDER: tuple[ShaderStage, ...] = (
        ShaderStage.VERT, ShaderStage.TESC, ShaderStage.TESE, ShaderStage.GEOM, ShaderStage.FRAG,
    )

    def resolve_interfaces(self, table: InterfaceTable) -> None:
        """Writes the GLSL of each `[uses(...)]`, or raises with every one that is wrong."""
        self.resolved_interfaces = table
        problems: list[str] = []
        quiet = Diagnostics(strict=False)

        for func in self.funcs.items:
            self._resolve_func_iface_refs(func, table, quiet, problems)
        for pdef in self.programs.values():
            self._validate_program_interfaces(pdef, table, quiet, problems)

        if problems:
            message = '\n'.join(problems)
            if self.strict: raise TlangAttributeError(message)
            for line in problems: logger.warning("%s (continuing: strict=False)", line)

    def _resolve_func_iface_refs(
        self, func: FunctionDef, table: InterfaceTable, quiet: Diagnostics, problems: list[str],
    ) -> None:
        seen: dict[str, InterfaceRef] = {}
        for ref in func.iface_refs:
            if (existing := seen.get(ref.direction)) is not None:
                problems.append(
                    f"{ref.location}: [uses('{ref.name}', dir='{ref.direction}')]: function '{func.name}' "
                    f"already declares an '{ref.direction}' interface ('{existing.name}' at {existing.location}); "
                    f"a stage may reference one interface per direction"
                )
                continue
            seen[ref.direction] = ref

            if func.stage is ShaderStage.COMP:
                problems.append(
                    f"{ref.location}: [uses('{ref.name}')]: function '{func.name}' is a compute stage; "
                    f"compute has no stage interface direction to attach '{ref.name}' to"
                )
                continue

            if (decl := table.resolve(ref.name, ref.location, quiet)) is None:
                suggestion = _did_you_mean(ref.name, sorted(d.name for d in table))
                problems.append(
                    f"{ref.location}: [uses('{ref.name}')]: no interface named '{ref.name}' is declared "
                    f"or included.{suggestion}"
                )
                continue

            if decl.kind is not InterfaceKind.VARYINGS:
                problems.append(
                    f"{ref.location}: [uses('{ref.name}')]: '{ref.name}' is a {decl.kind.value} interface "
                    f"(declared {decl.location}), not varyings; only a [varyings] declaration can be "
                    f"referenced with [uses(...)]"
                )
                continue

            arrayed = func.stage is not None and is_arrayed(func.stage, ref.direction)
            try:
                lines = emit_glsl(decl, direction=ref.direction, arrayed=arrayed)
            except (TlangSyntaxError, TlangAttributeError) as e:
                problems.append(str(e))  # has its location
                continue

            func.config.extend(lines)

    def _validate_program_interfaces(
        self, pdef: PipelineDef, table: InterfaceTable, quiet: Diagnostics, problems: list[str],
    ) -> None:
        """Checks that the varyings of a program's neighbouring stages match.

        Skips a stage that `[uses]` none, as it may declare its own in GLSL.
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
            layout = f'layout({m.layout})' if m.layout else ''
            return ' '.join(f"{layout} {' '.join(m.qualifiers)} {m.type_name} {m.name}{m.array}".split())

        a_members, b_members = decl_a.members, decl_b.members
        for i in range(max(len(a_members), len(b_members))):
            a_txt = render(a_members[i]) if i < len(a_members) else '<nothing>'
            b_txt = render(b_members[i]) if i < len(b_members) else '<nothing>'
            if a_txt != b_txt: return a_txt, b_txt
        return '', ''
