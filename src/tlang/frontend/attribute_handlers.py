# -------------------------------------------------------------
# @file          attribute_handlers.py
# @author        Priyangkar Ghosh
# @created       2025-06-17
# @description   The attributes: a row of REGISTRY each, and a handler for those that need one.
# @license       MIT
# -------------------------------------------------------------

import regex as re
from dataclasses import replace
from typing import Any

from tlang.frontend.attribute_registry import (
    AttrCtx,
    AttrRegistry,
    AttrSpec,
    FuncCtx,
    Param,
    parse_glsl_block,
)
from tlang.errors import SourceLocation, TlangAttributeError, TlangError
from tlang.frontend.function_manager import (
    PROTOTYPE_PATTERN, FunctionDef, InterfaceRef, TopLevelDecl, param_type_signature,
)
from tlang.frontend.interface_registry import (
    BLOCK_KINDS,
    EXTERN_TYPES,
    ExternConst,
    InterfaceDecl,
    InterfaceKind,
    emit_glsl,
    parse_declarator_at,
    parse_extern_default,
    parse_extern_precompile_list,
    parse_struct_at,
)
from tlang.shader_stages import ShaderStage
from tlang.shader_utils import mask_comments_and_strings


# what each of these goes before
_DECLARATIONS = {
    'abstract': "a function with no body, 'Type name(...);',",
    'varyings': "'struct Name { ... };'",
    'buffer': "'struct Name { ... };' or 'Type name[...];'",
    'list': "'Type name[];'",
    'extern': "'Type NAME;', 'enum Name { ... };' or 'struct Name { ... };'",
}
_EXTERN_TYPE = re.compile(r'(enum|struct)\b\s*([A-Za-z_]\w*)?')


def _expected(ctx: AttrCtx, found: str) -> TlangAttributeError:
    name, found = ctx.attr.name, found.strip().partition('\n')[0]
    return TlangAttributeError(
        f"[{name}]: expected {_DECLARATIONS[name]} after it, found '{found}'", ctx.attr.location,
    )


def _next_line(ctx: AttrCtx) -> int:
    """The first line after the attribute's that has code."""
    ends = [fn.line_end for fn in ctx.funcs.items]
    for line in range(ctx.end_index + 1, max([*ctx.src_map, *ends]) + 1):
        if fn := ctx.funcs.find_within(line):
            raise _expected(ctx, fn.line_body[fn.line_start].data)
        if line in ctx.src_map and mask_comments_and_strings(ctx.src_map[line].data).strip():
            return line
    raise _expected(ctx, '<end of file>')


def _parse(
    ctx: AttrCtx, text: str, kind: InterfaceKind, opts: dict[str, Any],
) -> tuple[InterfaceDecl, int] | None:
    """The declaration `text` starts with, and where it ends."""
    code = mask_comments_and_strings(text).lstrip()
    if kind is InterfaceKind.LIST and re.match(r'struct\b', code): return None
    if kind is not InterfaceKind.EXTERN and re.match(r'struct\b', code):
        return parse_struct_at(text, 0, ctx.shader_name, kind, **opts)
    if kind is InterfaceKind.VARYINGS: return None
    if kind is InterfaceKind.BUFFER and code.startswith('{'):
        raise TlangAttributeError(
            "[buffer]: this block has no name. Write '[buffer] struct Name { ... };', or for a "
            "single member '[buffer] Type name[];'", SourceLocation(ctx.shader_name, 1),
        )
    return parse_declarator_at(text, 0, ctx.shader_name, kind, block_name=opts.get('name'), **opts)


def _declare(ctx: AttrCtx, kind: InterfaceKind, **opts: Any) -> tuple[InterfaceDecl, str]:
    """Parses the declaration after the attribute, and puts its GLSL in its place.

    Also returns the rest of the line it starts on.
    """
    same_line = bool(mask_comments_and_strings(ctx.line_tail).strip())
    start = ctx.end_index if same_line else _next_line(ctx)
    text = ctx.line_tail if same_line else ''
    text += ''.join(ctx.src_map[n].data for n in sorted(ctx.src_map) if n >= start + same_line)

    try: parsed = _parse(ctx, text, kind, opts)
    except TlangError as exc:
        # its location counts from the start of `text`
        location = SourceLocation(ctx.shader_name, exc.location.line + start - 1)
        raise type(exc)(exc.message, location) from None
    if parsed is None: raise _expected(ctx, text)

    decl, end = parsed
    members = tuple(replace(m, line=m.line + start - 1) for m in decl.members)
    decl = replace(decl, line=decl.line + start - 1, members=members)

    last = start + text.count('\n', 0, end)
    glsl = '\n'.join(emit_glsl(decl)) if kind in BLOCK_KINDS else ''
    after = text[end:].partition('\n')[0] + '\n'
    for n in range(start + 1, last): ctx.src_map[n].data = '\n'
    if last > start: ctx.src_map[last].data, after = after, '\n'
    if same_line: ctx.line_tail = glsl + after
    else: ctx.src_map[start].data = glsl + after
    return decl, after


def _glsl(ctx: FuncCtx, args: dict[str, Any]) -> None:
    claims, remainder = parse_glsl_block(ctx.attr.raw_args)
    origin = f"[glsl] at {ctx.attr.location}"
    for direction, tokens in claims.items():
        ctx.config.set_layout(direction, tokens, origin, exclusive=True, loc=ctx.attr.location)
    text = remainder.lstrip('\n')
    line = (ctx.attr.args_line or 0) + len(remainder) - len(text)
    ctx.config.add_decl(text.rstrip('\n'), SourceLocation(ctx.shader_name, line))


def _varyings(ctx: AttrCtx, args: dict[str, Any]) -> None:
    decl, _ = _declare(ctx, InterfaceKind.VARYINGS, locations=args['locations'])
    ctx.funcs.interfaces.add(decl)


def _buffer(ctx: AttrCtx, args: dict[str, Any]) -> None:
    name = args['name']
    if name is not None and not name.isidentifier():
        raise TlangAttributeError(
            f"[buffer(name=...)]: '{name}' is not a valid handle -- give a valid identifier",
            ctx.attr.location,
        )
    decl, _ = _declare(ctx, InterfaceKind.BUFFER, layout=args['layout'], name=name)
    ctx.funcs.interfaces.add(decl)


def _list(ctx: AttrCtx, args: dict[str, Any]) -> None:
    decl, _ = _declare(ctx, InterfaceKind.LIST)
    ctx.funcs.interfaces.add(decl)


def _extern_type(ctx: AttrCtx) -> TopLevelDecl | None:
    """The enum or the struct that follows the attribute, if one does. Its text stays as it is."""
    same_line = bool(mask_comments_and_strings(ctx.line_tail).strip())
    line = ctx.end_index if same_line else _next_line(ctx)
    text = ctx.line_tail if same_line else ctx.src_map[line].data
    if not (found := _EXTERN_TYPE.match(mask_comments_and_strings(text).lstrip())): return None
    if found.group(2) is None: raise _expected(ctx, text)
    return TopLevelDecl(kind=found.group(1), name=found.group(2), line=line)


def _extern(ctx: AttrCtx, args: dict[str, Any]) -> None:
    if (named := _extern_type(ctx)) is not None:
        if args['precompile'] is not None:
            raise TlangAttributeError(f"[extern] {named.kind} {named.name}: only a constant takes "
                                      f"precompile=[...]", ctx.attr.location)
        ctx.funcs.extern_types.append(named)
        return

    # `resolve_externs` fills in the constant's line
    decl, after = _declare(ctx, InterfaceKind.EXTERN, allow_default=True)
    (member,), precompile = decl.members, args['precompile']
    name, kind = member.name, member.type_name

    def error(problem: object) -> TlangAttributeError:
        return TlangAttributeError(f"[extern] {kind} {name}: {problem}", decl.location)

    if member.array: raise error("it can't be an array")
    if kind not in EXTERN_TYPES and (member.default or precompile is not None):
        raise error(f"a struct takes no '= default' and no precompile=[...] "
                    f"(only {', '.join(sorted(EXTERN_TYPES))} do)")
    if member.default and precompile is not None:
        raise error("precompile=[...] lists its values, so it takes no '= default'")
    for other in ctx.funcs.decls:
        if other.kind == 'const' and other.name == name:
            at = SourceLocation(ctx.shader_name, other.line)
            raise error(f"this module already has a const of that name (at {at})")

    try:
        default = parse_extern_default(kind, member.default) if member.default else None
        values = () if precompile is None else parse_extern_precompile_list(kind, precompile)
    except ValueError as exc:
        raise error(exc) from None

    ctx.funcs.externs.append(ExternConst(
        name=name, type_name=kind, module=ctx.shader_name, line=decl.line,
        has_default=bool(member.default), default_value=default, trailing=after, precompile=values,
    ))
    ctx.funcs.decls.append(TopLevelDecl(kind='const', name=name, line=decl.line))


def _abstract(ctx: AttrCtx, args: dict[str, Any]) -> None:
    same_line = bool(mask_comments_and_strings(ctx.line_tail).strip())
    if not same_line and (fn := ctx.funcs.find_within(ctx.end_index)):
        raise _expected(ctx, fn.line_body[fn.line_start].data)
    line = ctx.end_index if same_line else _next_line(ctx)
    text = ctx.line_tail if same_line else ''
    text += ''.join(ctx.src_map[n].data for n in sorted(ctx.src_map) if n >= line + same_line)
    if (found := PROTOTYPE_PATTERN.match(mask_comments_and_strings(text))) is None:
        raise _expected(ctx, text)

    # the text keeps it, as GLSL wants it before the calls that come above its definition
    name, params = found['name'], found['params'].strip()
    ctx.funcs.abstracts.append(FunctionDef(
        module=ctx.shader_name, name=name, return_type=found['ret_type'].strip(), params=params,
        stage=None, body='', line_start=line, line_end=line + found.group().count('\n'),
        line_body={}, abstract=True,
    ))
    for fn in ctx.funcs.keyed_items.get(name, ()):
        if param_type_signature(fn.params) != param_type_signature(params): continue
        raise TlangAttributeError(
            f"[abstract]: '{name}' is defined in this file too, at "
            f"{SourceLocation(ctx.shader_name, fn.line_start)}. Remove one: the files that include "
            f"this one define an abstract function", ctx.attr.location)


def _reference(ctx: FuncCtx, args: dict[str, Any]) -> None:
    ctx.func.iface_refs.append(InterfaceRef(args['name'], ctx.attr.name, ctx.attr.location))


def _token(value: str) -> tuple[str, None]:
    return value, None


SPECS: list[AttrSpec] = [
    AttrSpec(
        name='compute', stage=ShaderStage.COMP, deferred=True,
        # text, as one may be a macro's name
        params=tuple(
            Param(axis, str, positional=i, default='1', direction='in',
                  render=lambda v, axis=axis: (f'local_size_{axis}', v))
            for i, axis in enumerate('xyz')
        ),
        summary="Makes the next function a compute kernel, with work groups of this size.",
        example="[compute(16, 16)]",
    ),
    AttrSpec(
        name='vertex', stage=ShaderStage.VERT, deferred=True,
        summary="Makes the next function a vertex stage.", example="[vertex]",
    ),
    AttrSpec(
        name='fragment', stage=ShaderStage.FRAG, deferred=True,
        params=(
            Param('early_tests', bool, default=False, direction='in',
                  render=lambda v: ('early_fragment_tests', None) if v else None),
        ),
        summary="Makes the next function a fragment stage.", example="[fragment(early_tests=true)]",
    ),
    AttrSpec(
        name='geometry', stage=ShaderStage.GEOM, deferred=True,
        params=(
            Param('in', str, default='triangles', direction='in', render=_token, choices=(
                'points', 'lines', 'triangles', 'lines_adjacency', 'triangles_adjacency')),
            Param('out', str, choices=('points', 'line_strip', 'triangle_strip'),
                  default='triangle_strip', direction='out', render=_token),
            Param('max_verts', int, default=3, direction='out',
                  render=lambda v: ('max_vertices', str(v))),
            Param('stream', int, default=None, direction='out',
                  render=lambda v: ('stream', str(v)) if v is not None else None),
        ),
        summary="Makes the next function a geometry stage.",
        example="[geometry(in='points', out='triangle_strip', max_verts=6)]",
    ),
    AttrSpec(
        name='tess_control', stage=ShaderStage.TESC, deferred=True,
        params=(
            Param('vertices', int, default=0, direction='out',
                  render=lambda v: ('vertices', str(v)) if v else None),
        ),
        summary="Makes the next function a tessellation control stage.",
        example="[tess_control(vertices=3)]",
    ),
    AttrSpec(
        name='tess_eval', stage=ShaderStage.TESE, deferred=True,
        params=(
            Param('in', str, choices=('triangles', 'quads', 'isolines'), default='triangles',
                  direction='in', render=_token),
            Param('spacing', str, default='equal_spacing', direction='in', render=_token, choices=(
                'equal_spacing', 'fractional_even_spacing', 'fractional_odd_spacing')),
            Param('order', str, choices=('cw', 'ccw'), default='ccw', direction='in',
                  render=_token),
            Param('point_mode', bool, default=False, direction='in',
                  render=lambda v: ('point_mode', None) if v else None),
        ),
        summary="Makes the next function a tessellation evaluation stage.",
        example="[tess_eval(in='quads', spacing='fractional_odd_spacing')]",
    ),

    AttrSpec(
        name='program', params=(Param('name', str, positional=0),), variadic=True,
        summary="Declares a program of the functions given: vertex, fragment, geometry, "
                "tess_control, tess_eval. They may be an included module's. shape, blend and depth "
                "are how it draws.",
        example="[program('glow', vertex='vs_main', fragment='fs_main', blend='add')]",
    ),
    AttrSpec(
        name='include', variadic=True,
        summary="Pulls another module's declarations and functions into this one.",
        example="[include(math)]",
    ),
    AttrSpec(
        name='abstract', handler=_abstract,
        summary="Declares a function without a body, which each file that includes this one "
                "defines.",
        example="[abstract] vec4 shown(vec4 before);",
    ),
    AttrSpec(
        name='extend', variadic=True,
        summary="Enables a GLSL extension, or one of tlang's groups of them.",
        example="[extend(int64)]",
    ),

    AttrSpec(
        name='glsl', deferred=True, raw=True, handler=_glsl,
        summary="Puts raw GLSL just above the next function.",
        example="[glsl(out vec4 fragColor;)]",
    ),

    AttrSpec(
        name='varyings',
        params=(Param('locations', bool, default=True),),
        handler=_varyings,
        summary="Makes the following struct what one stage hands the next, which take it with "
                "[out(...)] and [in(...)].",
        example="[varyings]\nstruct VertexOut { vec3 color; vec2 uv; };",
    ),
    AttrSpec(
        name='buffer',
        params=(
            Param('layout', str, choices=('std430', 'std140'), default='std430', positional=0),
            Param('name', str, default=None),
        ),
        handler=_buffer,
        summary="Declares a buffer: the following struct, or a single member, that Python binds by "
                "its name, or by name='...'.",
        example="[buffer(std430)]\nstruct Particles { vec4 pos[]; };\n[buffer] vec2 positions[];",
    ),
    AttrSpec(
        name='list',
        handler=_list,
        summary="Declares a buffer of items and a count, name[i] and name.count, which Python makes "
                "with List and a Graph grows to hold the count.",
        example="[list] Light lights[];",
    ),
    AttrSpec(
        name='extern', params=(Param('precompile', str, default=None),), handler=_extern,
        summary="Declares a constant that Python gives in ShaderManager(constants={...}): an int, "
                "uint, float, bool or struct. precompile=[...] builds the module once for each "
                "value listed, to be picked with shaders.module[value]. Before an enum or a "
                "struct, it lets Python read it, with shaders.enum('Name') or shaders.struct('Name').",
        example="[extern] int BLOCK_SIZE;\n[extern] float WARP_SCALE = 1.0;\n"
                "[extern(precompile=[1, 2, 4])] int mode;\n"
                "[extern] enum Held { SPANS, MEDIUM };",
    ),

    AttrSpec(
        name='in', deferred=True, params=(Param('name', str, positional=0),),
        handler=_reference,
        summary="Gives the next function, a stage, the members of a varyings struct as inputs.",
        example="[in(VertexOut)]",
    ),
    AttrSpec(
        name='out', deferred=True, params=(Param('name', str, positional=0),),
        handler=_reference,
        summary="Gives the next function, a stage, the members of a varyings struct as outputs.",
        example="[out(VertexOut)]",
    ),
]

REGISTRY = AttrRegistry(SPECS)

__all__ = ['SPECS', 'REGISTRY']
