# -------------------------------------------------------------
# @file          tree.py
# @author        Priyangkar Ghosh
# @created       2026-12-11
# @description   Plans every module of a tree, from its source to what there is to link.
# @license       MIT
# -------------------------------------------------------------

import itertools
import logging
import re
from dataclasses import replace
from typing import Any, Mapping

from moderngl import Context

from tlang.compiler.binding_registry import rank_buffers
from tlang.compiler.call_graph import CallGraph
from tlang.compiler.dependency_manager import DependencyManager
from tlang.compiler.entry_store import StageStore
from tlang.compiler.enums import EnumScope
from tlang.compiler.extern_types import extern_structs
from tlang.compiler.struct_args import StructScope
from tlang.compiler.plan import BuildOptions, Planner, ShaderPlan, VariantKey, describe_module
from tlang.compiler.shader_processor import ShaderProcessor, first_difference
from tlang.errors import SourceLocation, TlangAttributeError, TlangDependencyError, TlangError
from tlang.frontend.interface_registry import InterfaceTable, extern_literal
from tlang.shader_source_line import source_text
from tlang.shader_stages import ShaderStage

logger = logging.getLogger(__name__)

_IF = re.compile(r'\s*#\s*(?:el)?if\b(.*)')


class TreePlanner:
    """Plans a tree. A module that fails leaves the rest to build."""

    def __init__(
        self, ctx: Context, options: BuildOptions, constants: dict[str, Any],
        stages: StageStore | None = None,
    ) -> None:
        self.failures: dict[str, list[Exception]] = {}
        self.blocked: set[str] = set()  # those that failed only because one they include did

        self._ctx, self._options, self._constants = ctx, options, constants
        self._stages = stages
        self._includes = DependencyManager(constants)
        self._modules: dict[str, ShaderProcessor] = {}

    def plan(self, sources: Mapping[str, str]) -> dict[str, ShaderPlan]:
        """The plans of the modules that didn't fail."""
        self._parse(sources)
        self._drop_failed()
        self._link_programs()
        self._check_names()
        self._drop_failed()
        # before the interfaces, as a member of one may be an enum
        self._resolve_enums()
        self._drop_failed()
        # after the enums, which a default may name
        self._resolve_constructors()
        self._drop_failed()
        # before the constants are filled in, as the sizes of an interface's arrays may be some
        self._resolve_interfaces()
        self._drop_failed()
        self._check_duplicates()
        self._drop_failed()
        texts = self._fill_in_constants()
        self._drop_failed()
        # once the text is rendered, as a `{{ N }}` may size an array
        self._read_extern_structs(texts)
        self._drop_failed()
        return self._plan_all({name: text for name, text in texts.items() if name in self._modules})

    def _fail(self, name: str, error: Exception, doing: str) -> None:
        logger.error("Shader module '%s' failed while %s: %s", name, doing, error)
        self.failures.setdefault(name, []).append(error)

    def _fail_or_warn(self, name: str, problems: list[str], doing: str) -> None:
        if not problems: return
        if self._options.strict:
            self._fail(name, TlangAttributeError('\n'.join(problems)), doing)
            return
        for line in problems: logger.warning("%s (continuing: strict=False)", line)

    def _drop_failed(self) -> None:
        """Drops the modules that failed, and those with an include that failed or isn't there."""
        failed = set(self.failures)
        for name in list(self._modules):
            if name not in failed:
                try:
                    if (bad := self._failed_include(name, failed)) is not None:
                        self.blocked.add(name)
                        raise TlangDependencyError(
                            f"[include({bad})] failed to build, so '{name}' cannot either (see '{bad}' for the cause)",
                            SourceLocation(module=name),
                        )
                    self._includes.resolve_dependencies(name)
                except TlangDependencyError as e:
                    self._fail(name, e, 'resolving its includes')
            if name in self.failures: del self._modules[name]

    def _failed_include(self, name: str, failed: set[str]) -> str | None:
        """The nearest failed module that `name` includes, or None."""
        seen, queue = {name}, [name]
        while queue:
            node = queue.pop(0)
            for dep in sorted(self._includes.dps_graph.get(node, ())):
                if dep in failed: return dep
                if dep in seen: continue
                seen.add(dep)
                queue.append(dep)
        return None

    def _parse(self, sources: Mapping[str, str]) -> None:
        for name, text in sources.items():
            try:
                process = ShaderProcessor(name, text, strict=self._options.strict)
                # before it is registered, which copies the text
                process.resolve_externs(self._constants)
            except Exception as e:
                self._fail(name, e, 'processing its source')
                continue
            self._modules[name] = process
            self._includes.register(process)

    def _link_programs(self) -> None:
        # a stage may be an include's
        for name, process in self._modules.items():
            *included, _ = self._includes.resolve_dependencies(name)
            if not included: continue
            try: process.link_programs(self._modules[d] for d in included)
            except Exception as e: self._fail(name, e, 'linking its programs')

        used = {f for process in self._modules.values() for program in process.programs.values()
                for f in program.stages.values()}
        for process in self._modules.values(): process.warn_unused_stages(used)

    def _check_names(self) -> None:
        own = self._options.own_names
        for name, process in self._modules.items():
            entries = [('kernel', f.name, f.line_start) for f in process.funcs.items if f.stage is ShaderStage.COMP]
            entries += [('program', p.name, p.location.line) for p in process.programs.values()]
            entries = [(kind, entry, SourceLocation(name, line)) for kind, entry, line in entries]
            for entry in entries:
                if (warning := own.half_hiding(*entry)): logger.warning(warning)
            problems = [own.hiding_module(name), *(own.hiding(*entry) for entry in entries)]
            self._fail_or_warn(name, [p for p in problems if p], 'checking its names')

    def _resolve_enums(self) -> None:
        # what each module declares, once a module that sees an enum needs it
        declared: dict[str, dict[str, tuple[str, SourceLocation]]] = {}
        for name, process in self._modules.items():
            try:
                included = [self._modules[d] for d in self._includes.resolve_dependencies(name)]
                scope = EnumScope(enum for dep in included for enum in dep.enums)
                if scope:
                    seen: dict[str, tuple[str, SourceLocation]] = {}
                    for dep in included:
                        if dep.name not in declared: declared[dep.name] = dep.declared_names()
                        seen = declared[dep.name] | seen
                    scope.check_names(seen)
                process.lower_enums(scope)
            except Exception as e:
                self._fail(name, e, 'resolving its enums')
                continue
            if scope: self._includes.refresh(process)

    def _resolve_constructors(self) -> None:
        for name, process in self._modules.items():
            try:
                included = [self._modules[d] for d in self._includes.resolve_dependencies(name)]
                scope = StructScope(struct for dep in included for struct in dep.structs)
                process.lower_constructors(scope)
            except Exception as e:
                self._fail(name, e, 'resolving its constructors')
                continue
            if scope: self._includes.refresh(process)

    def _resolve_interfaces(self) -> None:
        for name, process in self._modules.items():
            problems: list[str] = []
            merged = InterfaceTable()
            for dep in self._includes.resolve_dependencies(name):
                declared = {decl.name: decl for decl in merged}
                for decl in self._modules[dep].interfaces:
                    if (existing := declared.get(decl.name)) is None: continue
                    if existing.signature == decl.signature: continue
                    a_txt, b_txt = first_difference(existing, decl)
                    problems.append(
                        f"{name}: '{decl.name}' is declared differently in two modules: "
                        f"{existing.location} has '{a_txt}' but {decl.location} has '{b_txt}'"
                    )
                merged = self._modules[dep].interfaces.merged_with(merged)
            self._fail_or_warn(name, problems, 'resolving its interfaces')
            if name in self.failures: continue
            try: process.resolve_interfaces(merged)
            except Exception as e: self._fail(name, e, 'resolving its interfaces')

    def _check_duplicates(self) -> None:
        """Fails each module that has something declared twice among its includes.

        The driver would report a redefinition, in the generated GLSL.
        """
        warned: set[str] = set()
        for name in self._modules:
            problems = self._duplicates(name) + self._unseen_constants(name)
            if not self._options.strict:
                problems = [p for p in problems if p not in warned]
                warned.update(problems)
            self._fail_or_warn(name, problems, 'checking its include closure')

    def _duplicates(self, name: str) -> list[str]:
        problems: list[str] = []
        first: dict[tuple[bool, str], SourceLocation] = {}

        def declare(kind: str, shown: str, at: SourceLocation) -> None:
            if (other := first.setdefault((kind == 'const', shown), at)) is at: return
            a, b = sorted((other, at), key=lambda l: (l.module or '', l.line or 0))
            problems.append(f"{kind} '{shown}' is declared twice: at {a} and at {b}")

        for dep in self._includes.resolve_dependencies(name):
            for decl in self._modules[dep].funcs.decls:
                declare('const' if decl.kind == 'const' else f'{decl.kind} block', decl.name, SourceLocation(dep, decl.line))
        return list(dict.fromkeys(problems))

    def _unseen_constants(self, name: str) -> list[str]:
        """The `[extern]` constants that an #if of the module names, where they read as 0."""
        externs = {e for dep in self._includes.resolve_dependencies(name) for e in self._modules[dep].externs}
        if not externs: return []
        process = self._modules[name]
        lines = [*process.src_map.items(), *(line for f in process.funcs.items for line in f.line_body.items())]
        return [f"{name}:{index}: an #if can't see [extern] '{extern}', which isn't a macro. Use an if statement."
                for index, line in lines if (m := _IF.match(line.data))
                for extern in sorted(externs & set(re.findall(r'\w+', m.group(1))))]

    def _fill_in_constants(self) -> dict[str, str]:
        """Each module's text, after that of its includes."""
        includes = self._includes
        for name, process in self._modules.items():
            try:
                # the text that others include leaves out the functions' bodies
                for func in process.funcs.items:
                    for index, line in func.line_body.items():
                        line.data = includes.render(line.data, name, line=index)
                    func.config = [includes.render(cfg, name, line=func.line_start) for cfg in func.config]
            except Exception as e:
                self._fail(name, e, 'substituting constants')

        texts: dict[str, str] = {}
        for name in self._modules:
            if name in self.failures: continue
            try: texts[name] = includes.build(name)
            except Exception as e:
                # the module at fault may be one it includes
                at_fault = e.location.module if isinstance(e, TlangError) and e.location else name
                if at_fault not in self.failures: self._fail(at_fault, e, 'substituting constants')
        return texts

    def _read_extern_structs(self, texts: Mapping[str, str]) -> None:
        for name, process in self._modules.items():
            if name not in texts: continue
            marked = process.funcs.extern_types
            try: process.extern_structs = extern_structs(texts[name], marked, name)
            except Exception as e: self._fail(name, e, 'reading its [extern] structs')

    def _plan_all(self, texts: dict[str, str]) -> dict[str, ShaderPlan]:
        # ranked over the whole tree, so that a block has the same binding in every kernel
        rank = rank_buffers(texts.values())
        calls = CallGraph(
            {name: [*process.funcs.items, *process.funcs.abstracts]
             for name, process in self._modules.items()},
            {name: self._includes.text(name) for name in self._modules}, self._includes.resolve_dependencies,
        )

        plans: dict[str, ShaderPlan] = {}
        for name, text in texts.items():
            try: plans[name] = self._plan_module(self._modules[name], text, rank, calls)
            except Exception as e: self._fail(name, e, 'building')
        return plans

    def _plan_module(self, process: ShaderProcessor, text: str, rank: dict[str, int], calls: CallGraph) -> ShaderPlan:
        *included, name = self._includes.resolve_dependencies(process.name)
        for dep in included: process.ext.update(self._modules[dep].ext)

        unpicked = {n: e for dep in included for n, e in self._modules[dep].externs.items() if e.precompile}

        def plan(text: str, externs: Mapping) -> ShaderPlan:
            planner = Planner(
                self._ctx, self._options, process, text, rank, calls, unpicked, self._stages)
            return planner.plan(externs)

        axes = [e for e in process.externs.values() if e.precompile]
        if not axes: return plan(text, process.externs)

        # only its variants can be built, as each kernel needs every value
        variants: dict[VariantKey, ShaderPlan] = {}
        for values in itertools.product(*(e.precompile for e in axes)):
            lines, externs = dict(process.src_map), process.externs
            for extern, value in zip(axes, values):
                literal = extern_literal(extern.type_name, value)
                externs[extern.name] = replace(extern, value=value, literal=literal, resolved=True)
                declared = f'const {extern.type_name} {extern.name} = {literal};{extern.trailing}'
                lines[extern.line] = replace(lines[extern.line], data=declared)

            key = tuple(sorted((e.name, value) for e, value in zip(axes, values)))
            variants[key] = plan(self._includes.build(name, source_text(lines)), externs)
        return replace(describe_module(process, process.externs), variants=variants)
