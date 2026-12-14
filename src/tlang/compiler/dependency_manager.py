# -------------------------------------------------------------
# @file          dependency_manager.py
# @author        Priyangkar Ghosh
# @created       2025-07-13
# @description   Orders each module's includes and fills in its `{{ CONSTANT }}`s.
# @license       MIT
# -------------------------------------------------------------

import difflib
import re
from jinja2 import DictLoader, Environment, StrictUndefined, Template, TemplateSyntaxError, UndefinedError
from tlang.errors import SourceLocation, TlangDependencyError
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.shader_source_line import source_text

_DELIMITERS = ('{%', '{{', '{#')
_NEWLINES = re.compile(r'(\r\n|\r|\n)')   # as jinja2.lexer.newline_re

_LINE_DIRECTIVE = re.compile(r'#line (\d+) "')


def _template_line(error: Exception) -> int | None:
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
        self._resolved: dict[str, list[str]] = {}
        self._rendered: dict[str, tuple[str, str]] = {}  # module -> its text, and that rendered
        self._templates: dict[str, Template] = {}

    def register(self, sp: ShaderProcessor) -> None:
        if sp.name in self.modules:
            raise TlangDependencyError(f"Shader processor '{sp.name}' already exists", SourceLocation(module=sp.name))
        self.modules[sp.name] = source_text(sp.src_map)
        self.dps_graph[sp.name] = sp.dps.copy()
        self._include_lines[sp.name] = sp.include_lines

    def refresh(self, sp: ShaderProcessor) -> None:
        """Copies the text of a registered module again, after a pass that changed it."""
        self.modules[sp.name] = source_text(sp.src_map)

    def build(self, name: str, own: str | None = None) -> str:
        """A module's text after that of its includes. `own` goes in place of its own."""
        *included, _ = self.resolve_dependencies(name)
        texts = [self.text(dep) for dep in included]
        texts.append(self.text(name) if own is None else self.render(own, name))
        return '\n'.join(texts)

    def resolve_dependencies(self, name: str) -> list[str]:
        """A module's includes, each after its own, and last the module.

        Raises `TlangDependencyError` on one that is missing or includes itself.
        """
        if (cached := self._resolved.get(name)) is not None: return cached

        ret, visited, tree = [], set(), []
        def dfs(node: str):
            if node in visited: return
            if node in tree:
                chain = [*tree[tree.index(node):], node]
                raise TlangDependencyError(f"Circular [include]: {' -> '.join(chain)}",
                                           SourceLocation(chain[0], self._include_lines[chain[0]].get(chain[1])))

            tree.append(node)
            for dep in sorted(self.dps_graph.get(node, set())):
                if dep not in self.modules:
                    close = difflib.get_close_matches(dep.removesuffix('.tlang').replace('/', '.'), self.modules, n=1)
                    raise TlangDependencyError(
                        f"Missing dependency: '{dep}'" + (f". Did you mean '{close[0]}'?" if close else ''),
                        SourceLocation(node, self._include_lines[node].get(dep)),
                    )
                dfs(dep)

            tree.pop()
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
            # without it, rendering a line would join it to the next
            keep_trailing_newline=True,
            undefined=StrictUndefined,
        )

    def render(self, text: str, module: str, line: int | None = None) -> str:
        """`text` with its constants. GLSL with `{{` or `{%` of its own fails."""
        if self._env is None: self._create_environment()
        assert self._env is not None

        # most lines have none, and Jinja is slow
        if not any(d in text for d in _DELIMITERS):
            return _NEWLINES.sub(self._env.newline_sequence, text)
        try:
            tmpl = self._templates.get(text)
            if tmpl is None:
                tmpl = self._templates[text] = self._env.from_string(text)
            return tmpl.render(**self.constants)
        except TemplateSyntaxError as e:
            raise TlangDependencyError(
                f"Template syntax error while rendering '{module}': {e.message}. If it is GLSL, put a space "
                f"inside '{{{{', '{{%' or '{{#'.",
                SourceLocation(module, line or _source_line(text, e.lineno)),
            ) from e
        except Exception as e:
            what = 'Undefined template constant' if isinstance(e, UndefinedError) else 'Template error'
            raise TlangDependencyError(
                f"{what} in '{module}': {e}",
                SourceLocation(module, line or _source_line(text, _template_line(e))),
            ) from e

    def text(self, name: str) -> str:
        """A module's own text, without its functions."""
        text = self.modules[name]
        if self._rendered.get(name, ('', ''))[0] != text: self._rendered[name] = text, self.render(text, name)
        return self._rendered.get(name, ('', ''))[1]
