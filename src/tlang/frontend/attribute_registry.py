# -------------------------------------------------------------
# @file          attribute_registry.py
# @author        Priyangkar Ghosh
# @created       2026-09-08
# @description   What an attribute may be given and where, and the table of them.
# @license       MIT
# -------------------------------------------------------------

from __future__ import annotations

import logging
logger = logging.getLogger(__name__)

import difflib
import regex as re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Literal, cast

from tlang.frontend.attribute import Attribute
from tlang.errors import SourceLocation, TlangAttributeError, TlangError
from tlang.shader_source_line import ShaderSourceLine, line_directive
from tlang.shader_stages import ShaderStage


# not given, where None is a value
_MISSING = object()

Direction = Literal['in', 'out']


_BOOLS = {'true': True, 'false': False}

def _coerce_bool(raw: str, ctx: str, loc: SourceLocation | None) -> bool:
    if (value := _BOOLS.get(raw)) is not None: return value
    raise TlangAttributeError(f"{ctx}: expected true or false, got '{raw}'", loc)

def _coerce_int(raw: str, ctx: str, loc: SourceLocation | None) -> int:
    try: return int(raw.strip())
    except ValueError:
        raise TlangAttributeError(f"{ctx}: expected an integer, got '{raw}'", loc) from None

def _coerce_str(raw: str, ctx: str, loc: SourceLocation | None) -> str: return raw

_COERCERS: dict[type, Callable[[str, str, SourceLocation | None], Any]] = {
    bool: _coerce_bool,
    int: _coerce_int,
    str: _coerce_str,
}


@dataclass(frozen=True, slots=True)
class Param:
    """An argument of an attribute.

    `direction` is the layout qualifier it goes in, as `render` writes it, or not if that is None.
    """
    name: str
    type: type
    choices: tuple[str, ...] = ()
    default: Any = _MISSING
    positional: int | None = None
    direction: Direction | None = None
    render: Callable[[Any], tuple[str, str | None] | None] | None = None


@dataclass(frozen=True, slots=True)
class AttrSpec:
    """An attribute. ShaderProcessor takes care of those without a `handler`."""
    name: str
    params: tuple[Param, ...] = ()
    handler: Callable[[Any, dict[str, Any]], None] | None = None  # given an AttrCtx, or a FuncCtx
    stage: ShaderStage | None = None  # what its function is
    deferred: bool = False       # runs once the function's stage is known
    variadic: bool = False       # takes any keyword, as [program] does
    raw: bool = False            # its argument is GLSL
    summary: str = ""
    example: str = ""


@dataclass(slots=True)
class LayoutQualifier:
    direction: Direction
    tokens: dict[str, str | None] = field(default_factory=dict)
    origin: str = ''
    exclusive: bool = False                       # a [glsl] layout claimed this direction
    _origins: dict[str, str] = field(default_factory=dict)  # token -> where it is from


@dataclass(slots=True)
class RawDecl:
    text: str
    location: SourceLocation


@dataclass(slots=True)
class StageConfig:
    """The GLSL above a stage's function: its declarations, and its layouts merged."""
    layouts: dict[str, LayoutQualifier] = field(default_factory=dict)
    decls: list[RawDecl] = field(default_factory=list)

    def set_layout(
        self, direction: Direction, tokens: dict[str, str | None], origin: str,
        *, exclusive: bool = False, loc: SourceLocation | None = None,
    ) -> None:
        if not tokens: return
        existing = self.layouts.get(direction)
        if existing and existing.origin != origin and (exclusive or existing.exclusive):
            raise TlangAttributeError(
                f"Conflicting layout({direction}) declarations for this function: "
                f"'{origin}' collides with '{existing.origin}', which already claimed layout({direction})",
                loc,
            )
        q = existing or self.layouts.setdefault(direction, LayoutQualifier(direction))
        for key, val in tokens.items():
            if key in q._origins and q._origins[key] != origin and q.tokens.get(key) != val:
                raise TlangAttributeError(
                    f"Layout qualifier '{key}' for '{direction}' is set twice: "
                    f"first by '{q._origins[key]}', again by '{origin}'",
                    loc,
                )
            q.tokens[key] = val
            q._origins[key] = origin
        q.origin = origin
        if exclusive: q.exclusive = True

    def add_decl(self, text: str, location: SourceLocation) -> None:
        if text.strip(): self.decls.append(RawDecl(text, location))

    def emit(self, location: SourceLocation) -> list[str]:
        """The lines of `FunctionDef.config`, for the stage whose attribute is at `location`."""
        stage_line = line_directive(location.line, location.module)
        lines: list[str] = []
        for d in self.decls:
            lines += line_directive(d.location.line, d.location.module), d.text
        for direction in ('in', 'out'):
            if not (q := self.layouts.get(direction)) or not q.tokens: continue
            parts = [k if v is None else f'{k} = {v}' for k, v in q.tokens.items()]
            lines += stage_line, f"layout({', '.join(parts)}) {direction};"
        return lines


@dataclass(slots=True)
class AttrCtx:
    """What a handler is given."""
    shader_name: str
    diagnostics: 'Diagnostics'
    attr: Attribute
    funcs: Any      # a FunctionList: typed Any, as it imports this module

    # the lines of the module, and those the attribute starts and ends on
    src_map: dict[int, ShaderSourceLine]
    index: int
    end_index: int

    # what follows the attribute on its line, if it is the last one there
    line_tail: str = ''
    # set by the handler: what replaces the attribute, and whether that includes `line_tail`
    result: str = ''
    tail_consumed: bool = False


@dataclass(slots=True)
class FuncCtx:
    """What the handler of a deferred attribute is given."""
    shader_name: str
    attr: Attribute
    func: Any       # a FunctionDef
    config: StageConfig


@dataclass(slots=True)
class Diagnostics:
    """Raises an attribute's problem if `strict`, or logs it."""
    strict: bool = True

    def fail(
        self, message: str, loc: SourceLocation | None,
        error_type: type[TlangError] = TlangAttributeError,
    ) -> None:
        err = error_type(message, loc)
        if self.strict: raise err
        logger.error("%s (continuing: strict=False)", err)


def _label(attr: Attribute) -> str: return f"[{attr.name}]"

def _coerce_param(p: Param, raw: str, label: str, loc: SourceLocation | None) -> Any:
    if p.choices and raw not in p.choices:
        raise TlangAttributeError(f"{label}: '{p.name}' must be one of {{{', '.join(p.choices)}}} (got '{raw}')", loc)
    return _COERCERS[p.type](raw, f"{label}({p.name}=...)", loc)

def _check_positional(params: tuple[Param, ...], attr: Attribute) -> None:
    takes = [p.name for p in params if p.positional is not None]
    if len(attr.args) <= len(takes): return
    named = [f'{p.name}=...' for p in params if p.positional is None]
    raise TlangAttributeError(
        f"{_label(attr)}: unexpected argument '{attr.args[len(takes)]}' "
        f"(expected: {', '.join(takes + named) or '(none)'})", attr.location,
    )

def bind_params(params: tuple[Param, ...], attr: Attribute, variadic: bool = False) -> dict[str, Any]:
    """The value of every parameter. `variadic` allows arguments that are none of them."""
    label, loc = _label(attr), attr.location
    if not variadic:
        _check_positional(params, attr)
        names = [p.name for p in params]
        if unknown := next((k for k in attr.kwargs if k not in names), None):
            raise TlangAttributeError(f"{label}: unknown argument '{unknown}' (expected: {', '.join(names) or '(none)'})", loc)

    bound: dict[str, Any] = {}
    for p in params:
        if p.name in attr.kwargs and p.positional is not None and p.positional < len(attr.args):
            raise TlangAttributeError(f"{label}: '{p.name}' is given twice", loc)
        if p.name in attr.kwargs: raw = attr.kwargs[p.name]
        elif p.positional is not None and p.positional < len(attr.args): raw = attr.args[p.positional]
        elif p.default is _MISSING:
            raise TlangAttributeError(f"{label}: missing required argument '{p.name}'", loc)
        else:
            bound[p.name] = p.default
            continue
        bound[p.name] = _coerce_param(p, raw, label, loc)
    return bound


_LAYOUT_LINE_RE = re.compile(r'^[ \t]*layout\s*\(([^)]*)\)\s*(in|out)\s*;[ \t]*$', re.MULTILINE)

def parse_glsl_block(raw: str) -> tuple[dict[Direction, dict[str, str | None]], str]:
    claims: dict[Direction, dict[str, str | None]] = {}

    def repl(m: re.Match) -> str:
        tokens: dict[str, str | None] = {}
        for part in m.group(1).split(','):
            if not (part := part.strip()): continue
            if '=' in part:
                key, val = part.split('=', 1)
                tokens[key.strip()] = val.strip()
            else:
                tokens[part] = None
        claims.setdefault(cast(Direction, m.group(2)), {}).update(tokens)
        return ''

    remainder = _LAYOUT_LINE_RE.sub(repl, raw)
    return claims, remainder


# what to write instead of what isn't an attribute
_INSTEAD = {
    'uniforms': "Write each uniform as GLSL, at module scope: 'uniform int count;', or "
                "'layout(std140) uniform Frame { ... };' for a block.",
    'shared': "Write shared memory as GLSL, at module scope: 'shared uint total;'.",
    'shader': 'Write the stage itself: [compute(8, 8)], [vertex], [fragment] or the like.',
    'numthreads': 'Write [compute(8, 8, 1)].',
    'kernel': 'Write [compute(8, 8)].',
    'uses': 'Write [in(Name)] or [out(Name)].',
    'export': 'A function needs none to be included.',
    'link': 'A function needs none to call those that its module includes.',
    'import': 'Write [include(module)].',
}


class AttrRegistry:
    def __init__(self, specs: list[AttrSpec]) -> None:
        self._specs = {spec.name: spec for spec in sorted(specs, key=lambda s: s.name)}

    def __iter__(self) -> Iterator[AttrSpec]:
        return iter(self._specs.values())

    def get(self, name: str) -> AttrSpec | None:
        return self._specs.get(name)

    def find(self, attr: Attribute, diagnostics: Diagnostics) -> AttrSpec | None:
        """The attribute's row, or None once it is reported as unknown."""
        if (spec := self.get(attr.name)) is not None: return spec
        close = difflib.get_close_matches(attr.name, self._specs, n=1)
        hint = f"Did you mean '{close[0]}'?" if close else ''
        hint = _INSTEAD.get(attr.name, hint)
        diagnostics.fail(f"Unknown attribute '{attr.name}'. {hint}".strip(), attr.location)
        return None


def _cell(text: str) -> str:
    """Text for a Markdown table's cell."""
    return re.sub(r'\s*\n\s*', ' ', text).replace('|', r'\|')


def generate_docs(registry: AttrRegistry) -> str:
    """The registry as a Markdown table."""
    lines = [
        "| Name | Params | Summary | Example |",
        "|---|---|---|---|",
    ]
    for spec in registry:
        params = 'raw GLSL (verbatim, not parsed as arguments)' if spec.raw else '; '.join(
            f"{p.name}: {p.type.__name__}"
            + (f" ∈ {{{','.join(p.choices)}}}" if p.choices else "")
            + (f" = {p.default!r}" if p.default is not _MISSING else "")
            for p in spec.params
        ) or '—'
        summary = _cell(spec.summary) or '—'
        example = '<br>'.join(f"`{line}`" for line in spec.example.splitlines()) or '—'
        lines.append(f"| `{spec.name}` | {params} | {summary} | {example} |")
    return '\n'.join(lines)


__all__ = [
    'Direction', 'Param', 'AttrSpec', 'LayoutQualifier', 'RawDecl', 'StageConfig', 'AttrCtx', 'FuncCtx',
    'Diagnostics', 'AttrRegistry', 'bind_params', 'parse_glsl_block', 'generate_docs',
]
