# -------------------------------------------------------------
# @file          dependency_manager.py
# @author        Priyangkar Ghosh
# @created       2025-07-13
# @description   Resolves module dependencies and renders Jinja-templated GLSL text.
# @license       MIT
# -------------------------------------------------------------

import logging
logger = logging.getLogger(__name__)

import difflib
import re
from jinja2 import DictLoader, Environment, StrictUndefined, Template, TemplateSyntaxError, UndefinedError
from tlang.errors import SourceLocation, TlangDependencyError
from tlang.compiler.shader import Shader
from tlang.compiler.shader_processor import ShaderProcessor

# Jinja's own delimiters (block, variable, comment); text without any of them renders as itself, newlines normalized
_DELIMITERS = ('{%', '{{', '{#')
_NEWLINES = re.compile(r'(\r\n|\r|\n)')   # as jinja2.lexer.newline_re

_LINE_DIRECTIVE = re.compile(r'#line (\d+) "')


def _template_line(error: UndefinedError) -> int | None:
    """The line of the template that raised `error`."""
    trace = error.__traceback__
    while trace is not None and trace.tb_frame.f_code.co_filename != '<template>': trace = trace.tb_next
    return trace.tb_lineno if trace is not None else None


def _source_line(text: str, line: int | None) -> int | None:
    """The .tlang line behind line `line` of a module's text."""
    if line is None: return None
    for back, above in enumerate(reversed(text.split('\n')[:line])):
        if (m := _LINE_DIRECTIVE.match(above)): return int(m.group(1)) + back - 1
    return line


class DependencyManager:
    def __init__(self, constants) -> None:
        self.modules: dict[str, str] = {}
        self.dps_graph: dict[str, set[str]] = {}
        self._include_lines: dict[str, dict[str, int | None]] = {}
        self.constants = constants
        self._env: Environment | None = None
        self._resolved: dict[str, list[str]] = {}  # memoized resolve_dependencies() results, keyed by module name
        self._rendered: dict[str, tuple[str, str]] = {}  # module -> its text, and that rendered
        self._templates: dict[str, Template] = {}  # compiled render() snippets, keyed by their text

    def register(self, sp: ShaderProcessor) -> None:
        if sp.name in self.modules:
            raise TlangDependencyError(f"Shader processor '{sp.name}' already exists", SourceLocation(module=sp.name))
        self.modules[sp.name] = Shader.build_map(sp.module)
        self.dps_graph[sp.name] = sp.dps.copy()
        self._include_lines[sp.name] = sp.include_lines

    def build(self, name: str) -> str:
        """One module's rendered text: its [include] closure, then its own module text."""
        return self._build(name)

    def resolve_dependencies(self, name: str) -> list[str]:
        """Return `name`'s full transitive dependency list (name included) in topological order.

        Raises `TlangDependencyError` on a circular or missing dependency. Results are memoized per module name.
        """
        if (cached := self._resolved.get(name)) is not None: return cached

        ret, visited, tree = [], set(), set()
        def dfs(node: str):
            if node in visited: return
            if node in tree: raise TlangDependencyError(f"Circular dependency detected at '{node}'", SourceLocation(module=node))

            tree.add(node)
            for dep in sorted(self.dps_graph.get(node, set())):
                if dep not in self.modules:
                    close = difflib.get_close_matches(dep, self.modules, n=1)
                    raise TlangDependencyError(
                        f"Missing dependency: '{dep}'" + (f". Did you mean '{close[0]}'?" if close else ''),
                        SourceLocation(node, self._include_lines[node].get(dep)),
                    )
                dfs(dep)

            tree.remove(node)
            visited.add(node)
            ret.append(node)

        dfs(name)
        self._resolved[name] = ret
        return ret

    def _create_environment(self) -> None:
        self._env = Environment(
            loader=DictLoader(self.modules),
            autoescape=False,
            trim_blocks=False,
            lstrip_blocks=False,
            # render() runs per source line; stripping the trailing newline would merge lines and
            # break line-anchored directives (e.g. #pragma, #define).
            keep_trailing_newline=True,
            # An unknown {{ NAME }} raises immediately instead of rendering as the literal name.
            undefined=StrictUndefined,
        )

    def render(self, text: str, module: str, line: int | None = None) -> str:
        """Render one snippet of GLSL text against the project constants, substituting `{{ NAME }}`.

        Raises `TlangDependencyError` (naming `module`/`line`) instead of letting a
        `jinja2.UndefinedError`/`TemplateSyntaxError` escape.

        Note: raw GLSL is rendered directly through Jinja, so GLSL that itself contains `{{ }}`/`{% %}`
        syntax (e.g. `mat2({{1.0, 0.0}, {0.0, 1.0}})`) will fail to parse here.
        """
        if self._env is None: self._create_environment()
        assert self._env is not None

        # plain text (most source lines) renders as itself; Jinja would only normalize its newlines
        if not any(d in text for d in _DELIMITERS):
            return _NEWLINES.sub(self._env.newline_sequence, text)
        try:
            tmpl = self._templates.get(text)
            if tmpl is None:
                tmpl = self._templates[text] = self._env.from_string(text)
            return tmpl.render(**self.constants)
        except TemplateSyntaxError as e:
            raise TlangDependencyError(
                f"Template syntax error while rendering '{module}': {e.message}",
                SourceLocation(module, line or _source_line(text, e.lineno)),
            ) from e
        except UndefinedError as e:
            raise TlangDependencyError(
                f"Undefined template constant in '{module}': {e.message}",
                SourceLocation(module, line or _source_line(text, _template_line(e))),
            ) from e

    def _build(self, name: str) -> str:
        return '\n'.join(self._render_module(dep) for dep in self.resolve_dependencies(name))

    def _render_module(self, name: str) -> str:
        text = self.modules[name]
        if self._rendered.get(name, ('', ''))[0] != text: self._rendered[name] = text, self.render(text, name)
        return self._rendered.get(name, ('', ''))[1]
