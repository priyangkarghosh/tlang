# -------------------------------------------------------------
# @file          tree.py
# @author        Priyangkar Ghosh
# @created       2026-12-11
# @description   Plans every module of a tree, from its source to what there is to link.
# @license       MIT
# -------------------------------------------------------------

import itertools
import logging
from dataclasses import replace
from typing import Any, Mapping

from moderngl import Context

from tlang.compiler.binding_registry import BindingRegistry
from tlang.compiler.declarations import normalize_declarations
from tlang.compiler.dependency_manager import DependencyManager
from tlang.compiler.plan import BuildOptions, Planner, ShaderPlan, VariantKey, describe_module
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.errors import SourceLocation, TlangAttributeError, TlangDependencyError, TlangError
from tlang.frontend.function_manager import param_type_signature
from tlang.frontend.interface_registry import InterfaceTable, extern_literal
from tlang.shader_source_line import source_text

logger = logging.getLogger(__name__)


class TreePlanner:
    """Plans a tree. A module that fails leaves the rest to build."""

    def __init__(self, ctx: Context, options: BuildOptions, constants: dict[str, Any]) -> None:
        self.failures: dict[str, list[Exception]] = {}
        self.blocked: set[str] = set()  # those that failed only because one they include did

        self._ctx, self._options, self._constants = ctx, options, constants
        self._includes = DependencyManager(constants)
        self._modules: dict[str, ShaderProcessor] = {}

    def plan(self, sources: Mapping[str, str]) -> dict[str, ShaderPlan]:
        """The plans of the modules that didn't fail."""
        self._parse(sources)
        self._drop_failed()
        # before the constants are filled in, as the sizes of an interface's arrays may be some
        self._resolve_interfaces()
        self._drop_failed()
        self._check_duplicates()
        self._drop_failed()
        texts = self._fill_in_constants()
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

    def _resolve_interfaces(self) -> None:
        for name, process in self._modules.items():
            problems: list[str] = []
            merged = InterfaceTable()
            for dep in self._includes.resolve_dependencies(name):
                declared = {decl.name: decl for decl in merged}
                for decl in self._modules[dep].interfaces:
                    if (existing := declared.get(decl.name)) is None: continue
                    if existing.signature == decl.signature: continue
                    a_txt, b_txt = ShaderProcessor._first_signature_diff(existing, decl)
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
            problems = self._duplicates(name)
            if not self._options.strict:
                problems = [p for p in problems if p not in warned]
                warned.update(problems)
            self._fail_or_warn(name, problems, 'checking its include closure')

    def _duplicates(self, name: str) -> list[str]:
        problems: list[str] = []
        first: dict[tuple, SourceLocation] = {}

        def declare(kind: str, key: tuple, shown: str, at: SourceLocation) -> None:
            if (other := first.setdefault(key, at)) is at: return
            a, b = sorted((other, at), key=lambda l: (l.module or '', l.line or 0))
            problems.append(f"{kind} '{shown}' is declared twice across the include closure (first at {a}, again at {b})")

        for dep in self._includes.resolve_dependencies(name):
            funcs = self._modules[dep].funcs
            for fn in funcs.items:
                if fn.stage is not None or not fn.exported or fn.conditional: continue
                if (types := param_type_signature(fn.params)) is None: continue  # unreadable
                declare('function', (fn.name, types), f"{fn.name}({', '.join(types)})", SourceLocation(dep, fn.line_start))
            for decl in funcs.decls:
                constant = decl.kind == 'const'
                declare('const' if constant else f'{decl.kind} block', (constant, decl.name), decl.name,
                        SourceLocation(dep, decl.line))
        return list(dict.fromkeys(problems))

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

    def _plan_all(self, texts: dict[str, str]) -> dict[str, ShaderPlan]:
        # ranked over the whole tree, so that a block has the same binding in every kernel
        usage = BindingRegistry.compute_usage({name: normalize_declarations(text) for name, text in texts.items()})
        rank = BindingRegistry.preference_rank(usage)

        plans: dict[str, ShaderPlan] = {}
        for name, text in texts.items():
            try: plans[name] = self._plan_module(self._modules[name], text, rank)
            except Exception as e: self._fail(name, e, 'building')
        return plans

    def _plan_module(self, process: ShaderProcessor, text: str, rank: dict[str, int]) -> ShaderPlan:
        *included, name = self._includes.resolve_dependencies(process.name)
        private: dict[str, str] = {}
        for dep in included:
            process.ext.update(self._modules[dep].ext)
            for fn in self._modules[dep].funcs.items:
                if fn.stage is None: private.setdefault(fn.name, dep)

        def plan(text: str, externs: Mapping) -> ShaderPlan:
            return Planner(self._ctx, self._options, process, text, rank, private).plan(externs)

        axes = [e for e in process.externs.values() if e.precompile]
        if not axes: return plan(text, process.externs)

        # only its variants can be built, as each kernel needs every value
        variants: dict[VariantKey, ShaderPlan] = {}
        for values in itertools.product(*(e.precompile for e in axes)):
            lines, externs = dict(process.module), process.externs
            for extern, value in zip(axes, values):
                literal = extern_literal(extern.type_name, value)
                externs[extern.name] = replace(extern, value=value, literal=literal, resolved=True)
                declared = f'const {extern.type_name} {extern.name} = {literal};{extern.trailing}'
                lines[extern.line] = replace(lines[extern.line], data=declared)

            key = tuple(sorted((e.name, value) for e, value in zip(axes, values)))
            variants[key] = plan(self._includes.build(name, source_text(lines)), externs)
        return replace(describe_module(process, process.externs), variants=variants)
