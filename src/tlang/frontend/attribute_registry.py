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
from enum import Flag, auto
from typing import Any, Callable, Literal, cast

from tlang.frontend.attribute import Attribute
from tlang.errors import SourceLocation, TlangAttributeError, TlangError
from tlang.shader_stages import ShaderStage


class Scope(Flag):
    """Where in a .tlang file an attribute may be written."""
    GLOBAL = auto()     # on a function, or on the file
    FUNCBODY = auto()   # a pragma written *inside* a function body
    ANY = GLOBAL | FUNCBODY


# not given, where None is a value
_MISSING = object()

# in a marker's `sets`, as [max_verts(3)]'s: the argument it was given
USE_ARG = object()

Direction = Literal['in', 'out']


_BOOL_TRUE = {'true', '1', 'on', 'yes'}
_BOOL_FALSE = {'false', '0', 'off', 'no'}

def _coerce_bool(raw: str, ctx: str, loc: SourceLocation | None) -> bool:
    if (low := raw.strip().lower()) in _BOOL_TRUE: return True
    if low in _BOOL_FALSE: return False
    raise TlangAttributeError(f"{ctx}: expected a boolean (true/false/1/0/on/off), got '{raw}'", loc)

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
    """An argument of an attribute. `choices` is checked once its alias is resolved.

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
    """An attribute, for some stages. One name may have several rows, as `triangles` does."""
    name: str
    scope: Scope
    stages: frozenset[ShaderStage] | None = None   # None: any or none
    params: tuple[Param, ...] = ()
    aliases: tuple[str, ...] = ()
    handler: Callable[['AttrCtx', dict[str, Any]], None] | None = None
    deferred: bool = False       # runs once the function's stage is known
    literal: str | None = None   # what it is replaced by, as for unroll
    sets: tuple[str, Any] | None = None  # a marker's setting, and its value or USE_ARG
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
    origin: str
    location: SourceLocation | None = None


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

    def add_decl(self, text: str, origin: str, location: SourceLocation | None = None) -> None:
        if text.strip(): self.decls.append(RawDecl(text, origin, location))

    def emit(self, name: str) -> list[str]:
        """The lines of `FunctionDef.config`, for the function `name`."""
        lines: list[str] = []
        for d in self.decls:
            if d.location: lines.append(f'#line {d.location.line} "{d.location.module}"')
            lines.append(d.text)
            if d.location: lines.append(f'#line 1 "FUNC_CONFIG({name})"')
        for direction in ('in', 'out'):
            if not (q := self.layouts.get(direction)) or not q.tokens: continue
            parts = [k if v is None else f'{k} = {v}' for k, v in q.tokens.items()]
            lines.append(f"layout({', '.join(parts)}) {direction};")
        return lines


@dataclass(slots=True)
class AttrCtx:
    """What a handler is given. `func` and `stage_config` are only for a deferred attribute."""
    shader_name: str
    diagnostics: 'Diagnostics'
    attr: Attribute
    funcs: Any = None                 # a FunctionList: typed Any, as it imports this module
    index: int | None = None
    glob_attachments: list[Attribute] | None = None
    func: Any = None                  # FunctionDef | None
    stage_config: StageConfig | None = None

    # the lines of the module and the last one the attribute is on, for one that takes what follows
    src_map: Any = None               # dict[int, ShaderSourceLine] | None
    end_index: int | None = None

    # what follows the attribute on its line, if it is the last one there
    line_tail: str = ''
    # set by the handler: what replaces the attribute, and whether that includes `line_tail`
    result: str | None = None
    tail_consumed: bool = False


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

def _coerce_param(p: Param, raw: str, resolve_alias: Callable[[str], str], label: str, loc: SourceLocation | None) -> Any:
    if p.choices:
        raw = resolve_alias(raw)
        if raw not in p.choices:
            raise TlangAttributeError(f"{label}: '{p.name}' must be one of {{{', '.join(p.choices)}}} (got '{raw}')", loc)
    return _COERCERS[p.type](raw, f"{label}({p.name}=...)", loc)

def _check_positional(params: tuple[Param, ...], attr: Attribute) -> None:
    takes = [p.name for p in params if p.positional is not None]
    if len(attr.args) <= len(takes): return
    named = [f'{p.name}=...' for p in params if p.positional is None]
    raise TlangAttributeError(
        f"{_label(attr)}: unexpected argument '{attr.args[len(takes)]}' "
        f"(expected: {', '.join(takes + named)})", attr.location,
    )

def bind_params(
    params: tuple[Param, ...], attr: Attribute, resolve_alias: Callable[[str], str], variadic: bool = False,
) -> dict[str, Any]:
    """Every parameter's value. `variadic` allows arguments that aren't a parameter."""
    label, loc = _label(attr), attr.location
    by_name = {p.name: p for p in params}
    bound: dict[str, Any] = {}
    for p in params:
        if p.positional is not None and p.positional < len(attr.args):
            bound[p.name] = _coerce_param(p, attr.args[p.positional], resolve_alias, label, loc)
        elif p.name in attr.kwargs:
            bound[p.name] = _coerce_param(p, attr.kwargs[p.name], resolve_alias, label, loc)
        elif p.default is not _MISSING:
            bound[p.name] = p.default
        else:
            raise TlangAttributeError(f"{label}: missing required argument '{p.name}'", loc)
    if not variadic:
        if params: _check_positional(params, attr)
        for k in attr.kwargs:
            if k not in by_name:
                raise TlangAttributeError(f"{label}: unknown argument '{k}' (expected: {', '.join(by_name) or '(none)'})", loc)
    return bound

def bind_update(
    params: tuple[Param, ...], attr: Attribute, resolve_alias: Callable[[str], str],
) -> dict[str, Any]:
    """The values of the parameters that were given."""
    label, loc = _label(attr), attr.location
    by_name = {p.name: p for p in params}
    _check_positional(params, attr)
    out: dict[str, Any] = {}
    for k, raw in attr.kwargs.items():
        if (p := by_name.get(k)) is None:
            raise TlangAttributeError(f"{label}: unknown argument '{k}' (expected: {', '.join(by_name) or '(none)'})", loc)
        out[p.name] = _coerce_param(p, raw, resolve_alias, label, loc)
    for p in params:
        if p.positional is not None and p.name not in out and p.positional < len(attr.args):
            out[p.name] = _coerce_param(p, attr.args[p.positional], resolve_alias, label, loc)
    return out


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


class AttrRegistry:
    def __init__(self, specs: list[AttrSpec]) -> None:
        self._by_name: dict[str, list[AttrSpec]] = {}
        self._alias_to_name: dict[str, str] = {}
        for spec in specs:
            self._by_name.setdefault(spec.name, []).append(spec)
            for alias in spec.aliases:
                if (existing := self._alias_to_name.get(alias)) and existing != spec.name:
                    raise ValueError(f"attribute alias '{alias}' is claimed by both '{existing}' and '{spec.name}'")
                self._alias_to_name[alias] = spec.name

        # whether to defer an attribute is decided before the stage picks its row
        for name, rows in self._by_name.items():
            if len({r.raw for r in rows}) > 1:
                raise ValueError(f"attribute '{name}' has rows disagreeing on raw-ness")
            if any(r.raw and (r.params or r.variadic) for r in rows):
                raise ValueError(f"attribute '{name}' is raw, so it cannot declare params")
            if len({r.scope for r in rows}) > 1:
                raise ValueError(f"attribute '{name}' has rows disagreeing on scope")
            if len({r.deferred for r in rows}) > 1:
                raise ValueError(f"attribute '{name}' has rows disagreeing on deferred-ness")

        self.all_names: list[str] = sorted(self._by_name)

    def canonical(self, raw_name: str) -> str:
        return self._alias_to_name.get(raw_name, raw_name)

    def rows(self, name: str) -> list[AttrSpec]:
        return self._by_name.get(self.canonical(name), [])

    def is_raw(self, name: str) -> bool:
        """Whether `name` takes its arguments as GLSL."""
        return any(r.raw for r in self.rows(name))

    def _suggest(self, name: str) -> str:
        matches = difflib.get_close_matches(name, self.all_names, n=1)
        return f" Did you mean '{matches[0]}'?" if matches else ""

    def resolve_scope(self, raw_name: str, scope: Scope, loc: SourceLocation | None, diagnostics: Diagnostics) -> list[AttrSpec] | None:
        """The rows of `name`, or None once it is reported as unknown or misplaced."""
        if not (rows := self.rows(raw_name)):
            diagnostics.fail(f"Unknown attribute '{raw_name}'.{self._suggest(raw_name)}", loc)
            return None
        if not (matching := [r for r in rows if r.scope & scope]):
            other = 'a function-body pragma' if rows[0].scope == Scope.FUNCBODY else 'a global/file-level attribute'
            diagnostics.fail(f"'{raw_name}' is {other}; it cannot be used here", loc)
            return None
        return matching

    def resolve_stage(self, raw_name: str, stage: ShaderStage | None, loc: SourceLocation | None, diagnostics: Diagnostics) -> AttrSpec | None:
        """The row of `name` for `stage`, or None once reported."""
        if not (rows := self.rows(raw_name)):
            diagnostics.fail(f"Unknown attribute '{raw_name}'.{self._suggest(raw_name)}", loc)
            return None
        candidates = [r for r in rows if r.stages is None or stage in r.stages]
        if not candidates:
            valid = sorted({s.value for r in rows for s in (r.stages or ())})
            where = stage.value if stage else '<unassigned stage>'
            diagnostics.fail(
                f"'{raw_name}' is not valid on a {where} function (valid on: {', '.join(valid) or 'nothing'})", loc,
            )
            return None
        return candidates[0]


def _cell(text: str) -> str:
    """Text for a Markdown table's cell."""
    return re.sub(r'\s*\n\s*', ' ', text).replace('|', r'\|')


def generate_docs(registry: AttrRegistry) -> str:
    """The registry as a Markdown table."""
    lines = [
        "| Name | Scope | Stages | Params | Aliases | Summary | Example |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in registry.all_names:
        for spec in registry.rows(name):
            stages = ', '.join(s.value for s in sorted(spec.stages, key=lambda s: s.value)) if spec.stages else 'any'
            params = 'raw GLSL (verbatim, not parsed as arguments)' if spec.raw else '; '.join(
                f"{p.name}: {p.type.__name__}"
                + (f" ∈ {{{','.join(p.choices)}}}" if p.choices else "")
                + (f" = {p.default!r}" if p.default is not _MISSING else "")
                for p in spec.params
            ) or '—'
            aliases = ', '.join(spec.aliases) or '—'
            scope = 'global' if spec.scope == Scope.GLOBAL else 'function-body'
            summary = _cell(spec.summary) or '—'
            example = '<br>'.join(f"`{line}`" for line in spec.example.splitlines()) or '—'
            lines.append(f"| `{spec.name}` | {scope} | {stages} | {params} | {aliases} | {summary} | {example} |")
    return '\n'.join(lines)


__all__ = [
    'Scope', 'Direction', 'Param', 'AttrSpec', 'LayoutQualifier', 'RawDecl', 'StageConfig',
    'AttrCtx', 'Diagnostics', 'AttrRegistry', 'USE_ARG',
    'bind_params', 'bind_update', 'parse_glsl_block', 'generate_docs',
]
