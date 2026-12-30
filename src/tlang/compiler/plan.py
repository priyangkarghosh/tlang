# -------------------------------------------------------------
# @file          plan.py
# @author        Priyangkar Ghosh
# @created       2026-12-11
# @description   Plans a module: the GLSL and the bindings of each kernel and program to link.
# @license       MIT
# -------------------------------------------------------------

import logging
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Iterator, Mapping

import regex as re
from moderngl import Context

from tlang.compiler.access_scan import Writes, merge_writes, scan_writes
from tlang.compiler.binding_registry import Bindings, allocate
from tlang.compiler.call_graph import CallGraph
from tlang.compiler.dead_code import remove_dead_blocks, remove_dead_functions, remove_dead_globals
from tlang.compiler.declarations import list_uniforms, normalize_declarations, resolve_bindings
from tlang.compiler.entry_store import Stage, StageStore, hashed
from tlang.compiler.extern_structs import inline_extern_structs
from tlang.compiler.extern_types import ExternEnum, ExternStruct
from tlang.compiler.glsl_scan import (
    code_only, macro_bodies, mask, redeclared, source_location, used_macros,
)
from tlang.compiler.list_counts import rewrite_list_counts
from tlang.compiler.own_names import OwnNames
from tlang.compiler.printf_glsl import render_printf_module, rewrite_printf_calls
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.compiler.struct_blocks import expand_struct_buffers
from tlang.compiler.texel_access import rewrite_texels
from tlang.draw_state import DrawState
from tlang.errors import TlangAttributeError, TlangDependencyError, TlangError
from tlang.frontend.function_manager import FunctionDef
from tlang.frontend.interface_registry import BLOCK_KINDS, ExternConst, InterfaceDecl, InterfaceKind
from tlang.runtime.printf_log import DEFAULT_LOG_CAPACITY, PrintfLog, PrintfTable
from tlang.shader_source_line import number_modules, source_text
from tlang.shader_stages import ShaderStage
from tlang.shader_utils import mask_comments_and_strings, subgroup_extensions

logger = logging.getLogger(__name__)

# core GLSL takes only a number after a #line, and this takes a name
NAMED_LINES = 'GL_ARB_shading_language_include'

# a value for each `[extern(precompile=[...])]`, as `(('FLAG', True),)`
VariantKey = tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class BuildOptions:
    """What a whole tree is built with."""
    version: str
    strict: bool = True
    keep_sources: bool = False
    debug: bool = False
    printf_table: PrintfTable = field(default_factory=PrintfTable)
    printf_log: PrintfLog | None = None
    subgroup_size: int | None = None  # the card's, if it has subgroups
    named_lines: bool = True  # whether a #line may name its module
    own_names: OwnNames = OwnNames()


@dataclass(frozen=True)
class ArtifactPlan:
    """A kernel or a program to link."""
    name: str
    sources: dict[ShaderStage, str]
    entries: dict[ShaderStage, str]  # the function that each stage is
    bindings: Bindings
    code: str  # a hash of its GLSL, the same if only comments or line numbers differ
    writes: Writes
    state: DrawState = DrawState()
    modules: tuple[str, ...] = ()  # those that a #line has the number of, from 1

    @property
    def is_kernel(self) -> bool:
        return ShaderStage.COMP in self.sources


@dataclass(frozen=True)
class ShaderPlan:
    """A module to link. The cache keeps these."""
    name: str
    interfaces: dict[str, InterfaceDecl]
    externs: dict[str, ExternConst]
    handles: dict[str, str]  # the names Python binds by, where the GLSL has others
    artifacts: tuple[ArtifactPlan, ...] = ()
    sources: dict[str, str] = field(default_factory=dict)  # of stages that are in no artifact
    errors: tuple[Exception, ...] = ()  # only if not strict
    # if it has any, they are all that can be linked
    variants: dict[VariantKey, 'ShaderPlan'] = field(default_factory=dict)
    enums: dict[str, ExternEnum] = field(default_factory=dict)  # its `[extern] enum`s
    structs: dict[str, ExternStruct] = field(default_factory=dict)  # its `[extern] struct`s
    hidden: dict[str, dict[str, int]] = field(default_factory=dict)  # see `ShaderProcessor.hidden`
    uniforms: dict[str, str] = field(default_factory=dict)  # their types

    def all_artifacts(self) -> Iterator[ArtifactPlan]:
        yield from self.artifacts
        for variant in self.variants.values(): yield from variant.all_artifacts()


def describe_module(process: ShaderProcessor, externs: Mapping[str, ExternConst]) -> ShaderPlan:
    """A plan with nothing to link."""
    decls = process.resolved_interfaces
    return ShaderPlan(
        process.name, {d.name: d for d in decls}, {n: replace(e) for n, e in externs.items()},
        # a `[buffer] vec2 name[];` has another name in the GLSL
        {d.emitted_name: d.name for d in decls if d.kind in BLOCK_KINDS},
        enums=dict(process.extern_enums), structs=dict(process.extern_structs),
        hidden=process.hidden(),
    )


class Planner:
    """Plans one module."""

    def __init__(
        self, ctx: Context, options: BuildOptions, process: ShaderProcessor, text: str,
        rank: dict[str, int], calls: CallGraph, unpicked: Mapping[str, ExternConst],
        stages: StageStore | None = None,
    ) -> None:
        """`text` is the module's, with its includes'. `unpicked` are their precompiled constants."""
        self._unpicked, self._stages = unpicked, stages
        self._ctx, self._options, self._process = ctx, options, process
        self._rank, self._calls = rank, calls
        self._handles: dict[str, str] = {}
        self._writes: dict[str, Writes] = {}  # by stage
        self._modules: list[str] = []  # those that a #line has the number of

        text, self._prints = rewrite_printf_calls(text, process.name, options.printf_table)
        if self._prints: text = self._printf_module() + text  # stripped where nothing calls it
        self._shared = text

    def plan(self, externs: Mapping[str, ExternConst]) -> ShaderPlan:
        """The module's plan. `externs` are the values of its constants."""
        strict, keep = self._options.strict, self._options.keep_sources
        errors: list[Exception] = []

        def failed(message: str, error: TlangError) -> None:
            if strict: raise error
            logger.error('%s: %s', message, error)
            errors.append(error)

        # every stage's source first, without what it doesn't use
        sources: dict[str, str] = {}
        stages = [f for f in self._process.funcs.items if f.stage is not None]
        drawn = {f: None for program in self._process.programs.values()
                 for f in program.stages.values()}
        theirs = [f for f in drawn if f.module != self._process.name]
        for func in (*stages, *theirs):
            linked = func.stage is ShaderStage.COMP or func in drawn
            try: sources[func.name] = self._source(func, linked)
            except TlangError as e: failed(f"'{func.name}' failed to build", e)

        to_link = [(f.name, {f.stage: f.name}, DrawState()) for f in stages if f.stage == ShaderStage.COMP]
        to_link += [(name, {stage: f.name for stage, f in program.stages.items()}, program.state)
                    for name, program in self._process.programs.items()]

        artifacts: list[ArtifactPlan] = []
        unbound: set[str] = set()  # the stages whose bindings couldn't be chosen
        for name, entries, state in to_link:
            if not sources.keys() >= set(entries.values()): continue
            try:
                # all stages of a program at once, so that they share bindings
                shared = {s: sources[e] for s, e in entries.items()}
                bound, bindings = allocate(self._ctx, f'{self._process.name}.{name}', shared, self._rank)
            except TlangError as e:
                unbound.update(entries.values())
                failed(f"'{name}' failed to build", e)
            else:
                modules = tuple(self._modules)
                texts = sorted((stage.value, code_only(src)) for stage, src in bound.items())
                code = hashed(*(part for pair in texts for part in pair))
                writes = merge_writes(self._writes[entry] for entry in entries.values())
                artifacts.append(
                    ArtifactPlan(name, bound, entries, bindings, code, writes, state, modules))

        used = {entry for artifact in artifacts for entry in artifact.entries.values()}
        module = describe_module(self._process, externs)
        return replace(
            module, handles=module.handles | self._handles, artifacts=tuple(artifacts),
            sources={e: s for e, s in sources.items() if e in unbound or keep and e not in used},
            errors=tuple(errors), uniforms=list_uniforms(self._shared),
        )

    def _printf_module(self) -> str:
        log = self._options.printf_log
        capacity = log.capacity if log is not None else DEFAULT_LOG_CAPACITY
        return render_printf_module(debug=self._options.debug, capacity=capacity, used=True)

    def _source(self, func: FunctionDef, linked: bool) -> str:
        """The GLSL of a stage, but for its bindings. `linked` is whether an artifact has it."""
        name = self._process.name
        src = self._shared + ''.join(f'{line}\n' for line in func.config)

        # `line_body`, as `body` still has its attributes
        body = ''.join(map(_text, self._calls.linked(func, name, complete=linked)))
        body += _header(func).sub('void main(', source_text(func.line_body), count=1)

        # above the body, as GLSL wants a function before its calls
        body, prints = rewrite_printf_calls(body, name, self._options.printf_table)
        if prints and not self._prints: src += self._printf_module()
        src += body

        lists = [d.name for d in self._process.resolved_interfaces if d.kind is InterfaceKind.LIST]
        reduce = partial(_reduced, src, name, lists, self._unpicked)
        if self._stages is None: stage = reduce()
        else:
            key = hashed(src, name, *lists, 'unpicked', *sorted(self._unpicked))
            stage = self._stages.reduced(key, reduce)
        src, needed, images, self._writes[func.name] = stage
        self._handles |= images

        wanted = self._process.ext | {f'{ext} : enable' for ext in subgroup_extensions(src)}
        if self._options.named_lines: wanted.add(f'{NAMED_LINES} : enable')
        extensions = ''.join(f'#extension {ext}\n' for ext in sorted(wanted))
        size = self._options.subgroup_size
        if not size: _check_no_subgroup_size(src, name)
        constants = f'const int SUBGROUP_SIZE = {size};\n' if size else ''
        if not self._options.named_lines: src = number_modules(src, self._modules)
        return f'#version {self._options.version}\n{extensions}{constants}{needed}{src}'


def _reduced(
    src: str, module: str, lists: list[str], unpicked: Mapping[str, ExternConst],
) -> Stage:
    """A stage as GLSL, without what it doesn't use. Only its arguments may decide it."""
    # before anything looks for blocks
    src = normalize_declarations(resolve_bindings(src, module))
    src = expand_struct_buffers(src)
    src = inline_extern_structs(src)
    src = rewrite_list_counts(src, lists)

    # before the blocks, as functions that go may use some
    src = remove_dead_functions(src)
    src = remove_dead_blocks(src)

    # a sampler that is only written goes with the rest
    src, needed, images = rewrite_texels(src, module)
    src = remove_dead_globals(src)
    _check_no_unpicked(src, module, unpicked)
    return Stage(src, needed, images, scan_writes(needed + src))


def _check_no_subgroup_size(src: str, module: str) -> None:
    masked = mask(src)
    if 'SUBGROUP_SIZE' in macro_bodies(src): return  # the shader's own
    if not re.search(r'\bSUBGROUP_SIZE\b', masked + used_macros(src, masked)): return
    use = re.search(r'\bSUBGROUP_SIZE\b', mask_comments_and_strings(src))
    raise TlangAttributeError(
        "this driver has no subgroups, so there is no SUBGROUP_SIZE: use an [extern] int of your own",
        source_location(src, use.start(), module),
    )


def _check_no_unpicked(src: str, module: str, unpicked: Mapping[str, ExternConst]) -> None:
    """Raises on a precompiled constant of an include, which only the variants of its module have."""
    if not unpicked: return
    masked = mask(src)
    declared = {name for name, _ in redeclared(masked, unpicked)} | macro_bodies(src).keys()
    for name in unpicked.keys() - declared:
        used = re.compile(rf'(?<![\w.]){name}\b')
        if not used.search(masked + used_macros(src, masked)): continue
        extern, use = unpicked[name], used.search(mask_comments_and_strings(src))
        raise TlangDependencyError(
            f"'{name}' has no value here: it is precompiled at {extern.location}, and only the variants of "
            f"that module have one. Move its [extern] line to '{module}', or pass it to a function",
            source_location(src, use.start(), module),
        )


def _text(func: FunctionDef) -> str:
    text = source_text(func.line_body)
    return f'#ifdef {func.guard}\n{text}#endif\n' if func.guard else text


def _header(func: FunctionDef) -> re.Pattern:
    returns = r'\s+'.join(re.escape(word) for word in func.return_type.split())
    return re.compile(rf'\b{returns}\s+{re.escape(func.name)}\s*\(', re.MULTILINE)
