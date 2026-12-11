# -------------------------------------------------------------
# @file          plan.py
# @author        Priyangkar Ghosh
# @created       2026-12-11
# @description   Plans a module: the GLSL and the bindings of each kernel and program to link.
# @license       MIT
# -------------------------------------------------------------

import logging
from dataclasses import dataclass, field, replace
from typing import Any, Iterator, Mapping

import regex as re
from moderngl import Context

from tlang.compiler.binding_registry import BindingRegistry
from tlang.compiler.call_graph import CallGraph
from tlang.compiler.dead_code import (
    find_missing_export_calls, remove_dead_blocks, remove_dead_functions, remove_dead_opaque,
)
from tlang.compiler.declarations import normalize_declarations, resolve_bindings
from tlang.compiler.extern_structs import inline_extern_structs
from tlang.compiler.printf_glsl import render_printf_module, rewrite_printf_calls
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.compiler.struct_blocks import expand_struct_buffers
from tlang.errors import SourceLocation, TlangAttributeError, TlangError
from tlang.frontend.function_manager import FunctionDef
from tlang.frontend.interface_registry import ExternConst, InterfaceDecl, InterfaceKind
from tlang.runtime.printf_log import DEFAULT_LOG_CAPACITY, PrintfLog, PrintfTable
from tlang.shader_source_line import source_text
from tlang.shader_stages import ShaderStage
from tlang.shader_utils import GLSL_FUNCTIONS

logger = logging.getLogger(__name__)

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


@dataclass(frozen=True)
class ArtifactPlan:
    """A kernel or a program to link: its GLSL, and the bindings in it."""
    name: str
    sources: dict[ShaderStage, str]
    entries: dict[ShaderStage, str]  # the function that each stage is
    buffers: dict[str, int]
    uniform_blocks: dict[str, int]
    texture_units: dict[str, int]
    image_units: dict[str, int]
    counters: dict[str, tuple[int, int]]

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
    entry_lines: dict[str, int] = field(default_factory=dict)
    artifacts: tuple[ArtifactPlan, ...] = ()
    sources: dict[str, str] = field(default_factory=dict)  # of stages that are in no artifact
    errors: tuple[Exception, ...] = ()  # only if not strict
    # if it has any, they are all that can be linked
    variants: dict[VariantKey, 'ShaderPlan'] = field(default_factory=dict)

    def all_artifacts(self) -> Iterator[ArtifactPlan]:
        yield from self.artifacts
        for variant in self.variants.values(): yield from variant.all_artifacts()


def describe_module(process: ShaderProcessor, externs: Mapping[str, ExternConst]) -> ShaderPlan:
    """A plan with nothing to link."""
    decls = process.resolved_interfaces
    return ShaderPlan(
        process.name, {d.name: d for d in decls}, {n: replace(e) for n, e in externs.items()},
        # a `[buffer] vec2 name[];` has another name in the GLSL
        {d.emitted_name: d.name for d in decls if d.kind is InterfaceKind.BUFFER},
    )


class Planner:
    """Plans one module."""

    def __init__(
        self, ctx: Context, options: BuildOptions, process: ShaderProcessor, text: str,
        rank: Mapping[str, int], private: Mapping[str, str],
    ) -> None:
        """`text` is the module's, with its includes'. `private` is what those don't export."""
        self._ctx, self._options, self._process = ctx, options, process
        self._rank, self._private = rank, private

        text, self._prints = rewrite_printf_calls(text, process.name, options.printf_table)
        if self._prints: text = self._printf_module() + text  # stripped where nothing calls it
        self._calls = CallGraph(process.name, process.funcs.items, text)
        extensions = [f'#extension {ext}' for ext in sorted(process.ext)]
        self._shared = '\n'.join(['#line 1 "VCTX_EXTENSION_LIST"', *extensions, text]) + '\n'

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
        for func in stages:
            try: sources[func.name] = self._source(func)
            except TlangError as e: failed(f"'{func.name}' failed to build", e)

        to_link = [(f.name, {f.stage: f.name}) for f in stages if f.stage == ShaderStage.COMP]
        to_link += [(name, {stage: f.name for stage, f in program.stages.items()})
                    for name, program in self._process.programs.items()]

        artifacts: list[ArtifactPlan] = []
        unbound: set[str] = set()  # the stages whose bindings couldn't be chosen
        for name, entries in to_link:
            if not sources.keys() >= set(entries.values()): continue
            try:
                artifacts.append(self._artifact(name, entries, {s: sources[e] for s, e in entries.items()}))
            except TlangError as e:
                unbound.update(entries.values())
                failed(f"'{name}' failed to build", e)

        used = {entry for artifact in artifacts for entry in artifact.entries.values()}
        return replace(
            describe_module(self._process, externs),
            entry_lines={f.name: f.line_start for f in stages}, artifacts=tuple(artifacts),
            sources={e: s for e, s in sources.items() if e in unbound or keep and e not in used},
            errors=tuple(errors),
        )

    def _artifact(self, name: str, entries: dict[ShaderStage, str], sources: dict[ShaderStage, str]) -> ArtifactPlan:
        # all stages of a program at once, so that they share bindings
        sources, buffers, uniform_blocks = BindingRegistry.allocate_artifact(self._ctx, name, sources, self._rank)
        textures, images = BindingRegistry.allocate_opaque_units(self._ctx, name, sources)
        sources, counters = BindingRegistry.allocate_atomic_counters(self._ctx, name, sources)
        return ArtifactPlan(name, sources, entries, buffers, uniform_blocks, textures, images, counters)

    def _printf_module(self) -> str:
        log = self._options.printf_log
        capacity = log.capacity if log is not None else DEFAULT_LOG_CAPACITY
        return render_printf_module(debug=self._options.debug, capacity=capacity, used=True)

    def _source(self, func: FunctionDef) -> str:
        """The GLSL of a stage, but for its bindings."""
        name = self._process.name
        config = '\n'.join(func.config)
        src = f'#version {self._options.version}\n{self._shared}#line 1 "FUNC_CONFIG({func.name})"\n{config}\n'

        # `line_body`, as `body` still has its attributes
        body = ''.join(source_text(f.line_body) for f in self._calls.linked(func))
        body += _header(func).sub('void main(', source_text(func.line_body), count=1)

        # above the body, as GLSL wants a function before its calls
        body, prints = rewrite_printf_calls(body, name, self._options.printf_table)
        if prints and not self._prints: src += self._printf_module()
        src += body
        if func.stage == ShaderStage.COMP and 'local_size' not in src:
            raise TlangAttributeError(f"compute shader '{func.name}' has no [numthreads(...)]",
                                      SourceLocation(name, func.line_start))

        # before anything looks for blocks
        src = normalize_declarations(resolve_bindings(src, name))
        src = expand_struct_buffers(src)
        src = inline_extern_structs(src)

        # before the calls are removed with the functions that make them
        if (missing := find_missing_export_calls(src)): self._raise_missing_export(func, missing)

        # before the blocks, as functions that go may use some
        src = remove_dead_functions(src)
        src = remove_dead_blocks(src)
        return remove_dead_opaque(src)

    def _raise_missing_export(self, func: FunctionDef, missing: set[str]) -> None:
        """Raises if a name in `missing` is a function that needs an [export()]."""
        module = self._process.name
        for name in sorted(missing):
            if (helper := self._calls.helper(name)) is not None:
                raise TlangAttributeError(
                    f"'{name}' is called from outside a function. Add [export()] to '{name}'.",
                    SourceLocation(module, helper.line_start),
                )

            # GLSL's own, as the include's isn't visible here
            if name in GLSL_FUNCTIONS: continue
            if (owner := self._private.get(name)) is not None:
                raise TlangAttributeError(
                    f"'{func.name}' calls '{name}', which the included module '{owner}' doesn't "
                    f"export. Add [export()] to '{name}' in '{owner}'.",
                    SourceLocation(module, func.line_start),
                )

        # any other name is a typo or one of GLSL's, which the driver knows


def _header(func: FunctionDef) -> re.Pattern:
    returns = r'\s+'.join(re.escape(word) for word in func.return_type.split())
    return re.compile(rf'\b{returns}\s+{re.escape(func.name)}\s*\(', re.MULTILINE)
