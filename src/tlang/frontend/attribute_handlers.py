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
from tlang.frontend.function_manager import InterfaceRef, TopLevelDecl
from tlang.frontend.interface_registry import (
    EXTERN_TYPES,
    ExternConst,
    InterfaceKind,
    emit_glsl,
    parse_declarator_at,
    parse_extern_default,
    parse_extern_precompile_list,
    parse_struct_at,
)
from tlang.shader_stages import ShaderStage
from tlang.shader_utils import mask_comments_and_strings


class AttributeHandlers:
    """What the attributes do that a row of REGISTRY can't say."""

    @staticmethod
    def shader(ctx: AttrCtx, args: dict[str, Any]) -> None:
        if not (fn := ctx.funcs.find_next(ctx.index)):
            ctx.diagnostics.fail("[shader]: no function follows it", ctx.attr.location)
            return
        if fn.stage: raise TlangAttributeError(f"Function '{fn.name}' already has a stage set.", ctx.attr.location)
        try: fn.stage = ShaderStage.from_token(args['stage'])
        except ValueError as exc: raise TlangAttributeError(f"[shader]: {exc}", ctx.attr.location) from None

    @staticmethod
    def export(ctx: AttrCtx, args: dict[str, Any]) -> None:
        if fn := ctx.funcs.find_next(ctx.index): fn.exported = True
        else: ctx.diagnostics.fail("[export]: no function follows it", ctx.attr.location)

    @staticmethod
    def numthreads(ctx: FuncCtx, args: dict[str, Any]) -> None:
        """The sizes stay text, as one may be a macro's name."""
        tokens = {'local_size_x': args['x'], 'local_size_y': args['y'], 'local_size_z': args['z']}
        origin = f"[numthreads({ctx.attr.raw_args})] at {ctx.attr.location}"
        ctx.config.set_layout('in', tokens, origin, loc=ctx.attr.location)

    @staticmethod
    def glsl(ctx: FuncCtx, args: dict[str, Any]) -> None:
        claims, remainder = parse_glsl_block(ctx.attr.raw_args)
        origin = f"[glsl] at {ctx.attr.location}"
        for direction, tokens in claims.items():
            ctx.config.set_layout(direction, tokens, origin, exclusive=True, loc=ctx.attr.location)
        text = remainder.lstrip('\n')
        line = (ctx.attr.args_line or 0) + len(remainder) - len(text)
        location = SourceLocation(ctx.shader_name, line) if ctx.attr.args_line else None
        ctx.config.add_decl(text.rstrip('\n'), origin, location)

    _SHARED_RE = re.compile(r'^\s*(\w+)\s+(\w+\s*(?:\[[^\]]*\])?(?:\s*,\s*\w+\s*(?:\[[^\]]*\])?)*)\s*;?\s*$')

    @staticmethod
    def shared(ctx: FuncCtx, args: dict[str, Any]) -> None:
        if (stage := ctx.func.stage) not in (None, ShaderStage.COMP):
            raise TlangAttributeError(f"[shared]: shared memory is only for compute kernels (this one is {stage.value})", ctx.attr.location)
        text = mask_comments_and_strings(ctx.attr.raw_args)
        if not (m := AttributeHandlers._SHARED_RE.match(text)):
            raise TlangAttributeError(
                f"[shared]: expected 'Type name' (or 'Type a, b[N]'), found '{ctx.attr.raw_args.strip()}'",
                ctx.attr.location,
            )
        ctx.config.add_decl(f'shared {m.group(1)} {m.group(2).strip()};', f"[shared] at {ctx.attr.location}")

    @staticmethod
    def _expected_after_desc(ctx: AttrCtx) -> str:
        if ctx.attr.name == 'buffer':
            return "a 'struct Name { ... };' declaration or a single 'Type name[...];' declarator"
        if ctx.attr.name == 'extern':
            return "a 'Type NAME;' or 'Type NAME = default;' declaration"
        return "a 'struct Name { ... };' declaration"

    @staticmethod
    def _find_struct_start(ctx: AttrCtx) -> int:
        """The first line after this attribute that says something."""
        funcs, src_map = ctx.funcs, ctx.src_map
        expected = AttributeHandlers._expected_after_desc(ctx)

        hi = max(src_map, default=0)
        if funcs.items:
            hi = max(hi, max(fn.line_end for fn in funcs.items))

        line = ctx.end_index + 1
        while line <= hi:
            if (fn := funcs.find_within(line)) is not None:
                found = fn.line_body[fn.line_start].data.strip()
                raise TlangAttributeError(
                    f"[{ctx.attr.name}]: expected {expected} on the following line, found '{found}'",
                    ctx.attr.location,
                )
            if line in src_map and mask_comments_and_strings(src_map[line].data).strip():
                return line
            line += 1

        raise TlangAttributeError(
            f"[{ctx.attr.name}]: expected {expected} on the following line, found '<end of file>'",
            ctx.attr.location,
        )

    @staticmethod
    def _reject_unnamed_block(ctx: AttrCtx, text: str, loc: SourceLocation) -> None:
        """Raises on `[buffer] { ... }`, whose block has no name."""
        if not text.lstrip().startswith('{'): return
        raise TlangAttributeError(
            f"[{ctx.attr.name}]: this block has no name. Write "
            f"'[{ctx.attr.name}] struct Name {{ ... }};', or for a single member "
            f"'[{ctx.attr.name}] Type name[];' (found '{text.strip()[:60]}')",
            loc,
        )

    @staticmethod
    def _declare_struct_same_line(ctx: AttrCtx, kind: InterfaceKind, opts: dict[str, Any]) -> None:
        """`[varyings] struct Name {`, whose lines may run on past the attribute's."""
        start = ctx.end_index
        loc = SourceLocation(ctx.shader_name, start)
        opts.pop('name', None)

        following = sorted(n for n in ctx.src_map if n > start)
        joined = ctx.line_tail + ''.join(ctx.src_map[n].data for n in following)

        try:
            result = parse_struct_at(joined, 0, ctx.shader_name, kind, **opts)
        except TlangError as exc:
            raise type(exc)(exc.message, loc) from None
        if result is None:
            raise TlangAttributeError(
                f"[{ctx.attr.name}]: expected {AttributeHandlers._expected_after_desc(ctx)}, "
                f"found '{ctx.line_tail.strip()}'",
                loc,
            )

        decl, end_offset = result
        rebase = start - 1
        decl = replace(decl, line=decl.line + rebase, members=tuple(
            replace(m, line=m.line + rebase) for m in decl.members
        ))
        ctx.funcs.interfaces.add(decl)

        emitted = [] if kind is InterfaceKind.VARYINGS else emit_glsl(decl)
        ctx.result = ('\n'.join(emitted) + '\n') if emitted else '\n'
        ctx.tail_consumed = True
        for n in following[:joined.count('\n', 0, end_offset)]:
            ctx.src_map[n].data = '\n'

    @staticmethod
    def _declare_buffer_same_line(ctx: AttrCtx, opts: dict[str, Any]) -> None:
        """`[buffer] vec2 name[];`."""
        block_name = opts.pop('name', None)
        loc = SourceLocation(ctx.shader_name, ctx.end_index)

        try:
            result = parse_declarator_at(
                ctx.line_tail, 0, ctx.shader_name, InterfaceKind.BUFFER, block_name=block_name, **opts,
            )
        except TlangError as exc:
            raise type(exc)(exc.message, loc) from None

        if result is None:
            raise TlangAttributeError(
                f"[buffer]: expected {AttributeHandlers._expected_after_desc(ctx)}, "
                f"found '{ctx.line_tail.strip()}'",
                loc,
            )
        decl, end_offset = result
        decl = replace(decl, line=ctx.end_index, members=tuple(replace(m, line=ctx.end_index) for m in decl.members))

        ctx.funcs.interfaces.add(decl)
        lines = emit_glsl(decl)
        ctx.result = ('\n'.join(lines) if lines else '') + ctx.line_tail[end_offset:]
        ctx.tail_consumed = True

    @staticmethod
    def _declare_interface(ctx: AttrCtx, kind: InterfaceKind, opts: dict[str, Any]) -> None:
        tail_masked = mask_comments_and_strings(ctx.line_tail)
        if tail_masked.strip():
            if re.match(r'\s*struct\b', tail_masked):
                AttributeHandlers._declare_struct_same_line(ctx, kind, opts)
                return
            if kind is not InterfaceKind.BUFFER:
                raise TlangAttributeError(
                    f"[{ctx.attr.name}]: expected {AttributeHandlers._expected_after_desc(ctx)} on the "
                    f"following line, not on the same line as the attribute (found "
                    f"'{ctx.line_tail.strip()}')",
                    ctx.attr.location,
                )
            AttributeHandlers._reject_unnamed_block(
                ctx, ctx.line_tail, SourceLocation(ctx.shader_name, ctx.end_index))
            AttributeHandlers._declare_buffer_same_line(ctx, opts)
            return

        start = AttributeHandlers._find_struct_start(ctx)
        indices = sorted(i for i in ctx.src_map if i >= start)
        joined = ''.join(ctx.src_map[i].data for i in indices)
        is_struct = bool(re.match(r'\s*struct\b', mask_comments_and_strings(ctx.src_map[start].data)))
        rebase = start - 1

        if not is_struct and kind is InterfaceKind.BUFFER:
            # not in the try below, as its location is already the file's
            AttributeHandlers._reject_unnamed_block(
                ctx, ctx.src_map[start].data, SourceLocation(ctx.shader_name, start))

        try:
            if is_struct:
                result = parse_struct_at(joined, 0, ctx.shader_name, kind, **opts)
            elif kind is InterfaceKind.BUFFER:
                block_name = opts.pop('name', None)
                result = parse_declarator_at(joined, 0, ctx.shader_name, kind, block_name=block_name, **opts)
            else:
                result = None
        except TlangError as exc:
            # a location in `joined` counts from the line it starts at
            loc = exc.location
            if loc is not None and loc.line is not None:
                loc = SourceLocation(loc.module, loc.line + rebase)
            raise type(exc)(exc.message, loc) from None

        if result is None:
            raise TlangAttributeError(
                f"[{ctx.attr.name}]: expected {AttributeHandlers._expected_after_desc(ctx)} on the "
                f"following line, found '{ctx.src_map[start].data.strip()}'",
                ctx.attr.location,
            )
        decl, end_offset = result

        decl = replace(decl, line=decl.line + rebase, members=tuple(
            replace(m, line=m.line + rebase) for m in decl.members
        ))
        end_line = start + joined.count('\n', 0, end_offset)

        ctx.funcs.interfaces.add(decl)

        if kind is InterfaceKind.VARYINGS:
            ctx.src_map[start].data = '\n'
        else:
            lines = emit_glsl(decl)
            ctx.src_map[start].data = '\n'.join(lines) + '\n' if lines else '\n'
        for i in range(start + 1, end_line + 1):
            if i in ctx.src_map: ctx.src_map[i].data = '\n'

    @staticmethod
    def varyings(ctx: AttrCtx, args: dict[str, Any]) -> None:
        AttributeHandlers._declare_interface(ctx, InterfaceKind.VARYINGS, {'locations': args['locations']})

    @staticmethod
    def uniforms(ctx: AttrCtx, args: dict[str, Any]) -> None:
        layout = args['layout']
        AttributeHandlers._declare_interface(ctx, InterfaceKind.UNIFORMS, {'layout': layout, 'block': layout == 'std140'})

    @staticmethod
    def buffer(ctx: AttrCtx, args: dict[str, Any]) -> None:
        name = args.get('name')
        if name is not None and not name.isidentifier():
            raise TlangAttributeError(
                f"[buffer(name=...)]: '{name}' is not a valid handle -- give a valid identifier",
                ctx.attr.location,
            )
        AttributeHandlers._declare_interface(ctx, InterfaceKind.BUFFER, {'layout': args['layout'], 'name': name})

    @staticmethod
    def uses(ctx: FuncCtx, args: dict[str, Any]) -> None:
        ctx.func.iface_refs.append(InterfaceRef(args['name'], args['dir'], ctx.attr.location))

    @staticmethod
    def _parse_extern_flags(ctx: AttrCtx) -> str | None:
        """The flags of `[extern(...)]`, whose list no `Param` type can hold."""
        if ctx.attr.args:
            raise TlangAttributeError(
                f"[extern]: unknown argument '{ctx.attr.args[0]}' (expected: precompile)", ctx.attr.location,
            )
        precompile_raw = None
        for key, val in ctx.attr.kwargs.items():
            if key != 'precompile':
                raise TlangAttributeError(
                    f"[extern]: unknown argument '{key}' (expected: precompile)", ctx.attr.location,
                )
            precompile_raw = val
        return precompile_raw

    @staticmethod
    def _finish_extern_member(
        ctx: AttrCtx, member, loc: SourceLocation, trailing: str, precompile_raw: str | None,
    ) -> ExternConst:
        """Checks an `[extern]`'s member and records it."""
        name = member.name

        if member.array:
            raise TlangAttributeError(
                f"[extern]: '{name}' can't be an array -- [extern] declares a single scalar constant",
                loc,
            )
        if member.type_name not in EXTERN_TYPES and (member.default or precompile_raw is not None):
            raise TlangAttributeError(
                f"[extern]: '{name}' has struct type '{member.type_name}', which takes no '= default' "
                f"and no precompile=[...] (only {', '.join(sorted(EXTERN_TYPES))} do)",
                loc,
            )

        if (prev := next((d for d in ctx.funcs.decls if d.kind == 'const' and d.name == name), None)) is not None:
            raise TlangAttributeError(
                f"[extern] {member.type_name} {name}: '{name}' is already declared as a const "
                f"in this module (at {SourceLocation(ctx.shader_name, prev.line)})",
                loc,
            )

        has_default = bool(member.default)
        default_value = None
        if has_default:
            try:
                default_value = parse_extern_default(member.type_name, member.default)
            except ValueError as exc:
                raise TlangAttributeError(f"[extern] {member.type_name} {name}: {exc}", loc) from None

        precompile: tuple[Any, ...] = ()
        if precompile_raw is not None:
            if has_default:
                raise TlangAttributeError(
                    f"[extern(precompile=...)] {member.type_name} {name}: a precompiled "
                    f"constant can't also declare a '= default' -- 'precompile=[...]' is "
                    f"already what supplies every value it will ever take; a '= default' has "
                    f"nothing left to fall back to",
                    loc,
                )
            try:
                precompile = parse_extern_precompile_list(member.type_name, precompile_raw)
            except ValueError as exc:
                raise TlangAttributeError(f"[extern(precompile=...)] {member.type_name} {name}: {exc}", loc) from None

        decl = ExternConst(
            name=name, type_name=member.type_name, module=ctx.shader_name, line=loc.line or 0,
            has_default=has_default, default_value=default_value, trailing=trailing,
            precompile=precompile,
        )
        ctx.funcs.externs.append(decl)
        ctx.funcs.decls.append(TopLevelDecl(kind='const', name=name, line=loc.line or 0))
        return decl

    @staticmethod
    def _declare_extern_same_line(ctx: AttrCtx, precompile_raw: str | None) -> None:
        """`[extern] int NAME;`, which `resolve_externs` fills in."""
        loc = SourceLocation(ctx.shader_name, ctx.end_index)

        try:
            result = parse_declarator_at(
                ctx.line_tail, 0, ctx.shader_name, InterfaceKind.EXTERN, allow_default=True,
            )
        except TlangError as exc:
            raise type(exc)(exc.message, loc) from None

        if result is None:
            raise TlangAttributeError(
                f"[extern]: expected {AttributeHandlers._expected_after_desc(ctx)}, "
                f"found '{ctx.line_tail.strip()}'",
                loc,
            )
        decl, end_offset = result
        member = decl.members[0]
        AttributeHandlers._finish_extern_member(
            ctx, member, loc, ctx.line_tail[end_offset:], precompile_raw,
        )

        ctx.result = '\n'
        ctx.tail_consumed = True

    @staticmethod
    def extern(ctx: AttrCtx, args: dict[str, Any]) -> None:
        """A constant the host gives. With `precompile`, each of its values has a variant."""
        precompile_raw = AttributeHandlers._parse_extern_flags(ctx)

        tail_masked = mask_comments_and_strings(ctx.line_tail)
        if tail_masked.strip():
            AttributeHandlers._declare_extern_same_line(ctx, precompile_raw)
            return

        start = AttributeHandlers._find_struct_start(ctx)
        indices = sorted(i for i in ctx.src_map if i >= start)
        joined = ''.join(ctx.src_map[i].data for i in indices)
        loc = SourceLocation(ctx.shader_name, start)

        try:
            result = parse_declarator_at(joined, 0, ctx.shader_name, InterfaceKind.EXTERN, allow_default=True)
        except TlangError as exc:
            raise type(exc)(exc.message, loc) from None

        if result is None:
            raise TlangAttributeError(
                f"[extern]: expected {AttributeHandlers._expected_after_desc(ctx)} on the "
                f"following line, found '{ctx.src_map[start].data.strip()}'",
                ctx.attr.location,
            )
        decl, end_offset = result
        member = decl.members[0]
        # the line resolve_externs writes ends there
        AttributeHandlers._finish_extern_member(ctx, member, loc, '\n', precompile_raw)

        end_line = start + joined.count('\n', 0, end_offset)
        ctx.src_map[start].data = '\n'
        for i in range(start + 1, end_line + 1):
            if i in ctx.src_map: ctx.src_map[i].data = '\n'


def _token(value: str) -> tuple[str, None]:
    return value, None


# an attribute named like a stage holds that stage's settings
SPECS: list[AttrSpec] = [
    AttrSpec(
        name='shader', params=(Param('stage', str, positional=0),), handler=AttributeHandlers.shader,
        summary="Assigns the shader stage of the next function.",
        example="[shader('compute')]",
    ),
    AttrSpec(
        name='program', params=(Param('name', str, positional=0),), variadic=True,
        summary="Declares a linked program, mapping stage kwargs (vert=, frag=, ...) to entry points.",
        example="[program('default', vert='vs_main', frag='fs_main')]",
    ),
    AttrSpec(
        name='include', summary="Pulls another module's exported declarations into this one.",
        example="[include(math)]",
    ),
    AttrSpec(
        name='extend', summary="Enables a GLSL extension, or one of tlang's groups of them.",
        example="[extend(int64)]",
    ),
    AttrSpec(
        name='export', handler=AttributeHandlers.export,
        summary="Marks a non-stage function as part of this module's public (includable) surface.",
        example="[export]",
    ),

    AttrSpec(
        name='numthreads', deferred=True,
        params=(
            Param('x', str, positional=0, default='1'),
            Param('y', str, positional=1, default='1'),
            Param('z', str, positional=2, default='1'),
        ),
        handler=AttributeHandlers.numthreads,
        summary="Sets the compute work-group size (local_size_x/y/z).",
        example="[numthreads(64, 1, 1)]",
    ),
    AttrSpec(
        name='glsl', deferred=True, raw=True, handler=AttributeHandlers.glsl,
        summary="Escapes into raw GLSL: injects the text verbatim immediately before this function's body. "
                "The text is never parsed as attribute arguments, so 'layout(binding=0)' and commas are fine.",
        example="[glsl(out vec4 fragColor;)]",
    ),
    AttrSpec(
        name='shared', deferred=True, raw=True, handler=AttributeHandlers.shared,
        summary="Work-group shared memory for this compute kernel only: '[shared(Type name)]' emits "
                "'shared Type name;' before its body. Type may be a struct (read as name.member).",
        example="[shared(uint groupTotal)]\n[shared(Reduction reduction)]",
    ),

    AttrSpec(
        name='varyings',
        params=(Param('locations', bool, default=True),),
        handler=AttributeHandlers.varyings,
        summary="Declares a flat varying interface from the following struct; emits GLSL only per [uses(...)] reference, one direction per stage.",
        example="[varyings]\nstruct VertexOut { vec3 color; vec2 uv; };",
    ),
    AttrSpec(
        name='uniforms',
        params=(Param('layout', str, choices=('', 'std140'), default='', positional=0),),
        handler=AttributeHandlers.uniforms,
        summary="Declares loose uniforms (default), or a std140 UBO block, from the following struct.",
        example="[uniforms(std140)]\nstruct Frame { mat4 view; float time; };",
    ),
    AttrSpec(
        name='buffer',
        params=(
            Param('layout', str, choices=('std430', 'std140'), default='std430', positional=0),
            Param('name', str, default=None),
        ),
        handler=AttributeHandlers.buffer,
        summary="Declares an SSBO block from the following struct, or from a single declarator "
                "('[buffer] vec2 x[];'), which binds by the member's own name -- the emitted "
                "GLSL block name is synthesised and never binds to anything. Override the "
                "handle with name='...'.",
        example="[buffer(std430)]\nstruct Particles { vec4 pos[]; };\n[buffer] vec2 ptcPositions[];",
    ),
    AttrSpec(
        name='extern', handler=AttributeHandlers.extern, variadic=True,
        summary="Declares a host-supplied constant (int/uint/float/bool), emitted as a GLSL "
                "'const'; resolved from ShaderManager(constants={...}) or the declaration's own "
                "'= default'. Replaces the '#define X {{ X }}' idiom where a typed, reflectable, "
                "checked-before-the-driver constant is wanted. [extern(precompile=[...])] instead "
                "declares a variant axis with no default artifact at all: one fully compiled "
                "'const'-specialised Shader per listed value (Shader.get_kernel(name, X=value)), "
                "all at ordinary build time -- selecting a value is mandatory, and one outside "
                "the list is a build-time-shaped error, not an on-demand compile.",
        example="[extern] int BLOCK_SIZE;\n[extern] float WARP_SCALE = 1.0;\n"
                "[extern(precompile=[1, 2, 4])] int mode;\n[extern(precompile=[false, true])] bool stabilizing;",
    ),

    AttrSpec(
        name='uses', deferred=True,
        params=(
            Param('name', str, positional=0),
            Param('dir', str, choices=('in', 'out'), default='in'),
        ),
        handler=AttributeHandlers.uses,
        summary="References a declared varyings interface for this function's stage, in the given direction.",
        example="[uses(VertexOut, dir='out')]",
    ),

    AttrSpec(
        name='frag', stage=ShaderStage.FRAG, deferred=True,
        params=(
            Param('early_tests', bool, default=False, direction='in',
                  render=lambda v: ('early_fragment_tests', None) if v else None),
        ),
        summary="Fragment-stage settings.", example="[frag(early_tests=true)]",
    ),
    AttrSpec(
        name='geom', stage=ShaderStage.GEOM, deferred=True,
        params=(
            Param('in', str, choices=('points', 'lines', 'triangles', 'lines_adjacency', 'triangles_adjacency'),
                  default='triangles', direction='in', render=_token),
            Param('out', str, choices=('points', 'line_strip', 'triangle_strip'), default='triangle_strip',
                  direction='out', render=_token),
            Param('max_verts', int, default=3, direction='out', render=lambda v: ('max_vertices', str(v))),
            Param('stream', int, default=None, direction='out',
                  render=lambda v: ('stream', str(v)) if v is not None else None),
        ),
        summary="Geometry-stage settings.", example="[geom(in='points', out='triangle_strip', max_verts=6)]",
    ),
    AttrSpec(
        name='tesc', stage=ShaderStage.TESC, deferred=True,
        params=(
            Param('vertices', int, default=0, direction='out',
                  render=lambda v: ('vertices', str(v)) if v else None),
        ),
        summary="Tessellation-control-stage settings.", example="[tesc(vertices=3)]",
    ),
    AttrSpec(
        name='tese', stage=ShaderStage.TESE, deferred=True,
        params=(
            Param('in', str, choices=('triangles', 'quads', 'isolines'), default='triangles',
                  direction='in', render=_token),
            Param('spacing', str, choices=('equal_spacing', 'fractional_even_spacing', 'fractional_odd_spacing'),
                  default='equal_spacing', direction='in', render=_token),
            Param('order', str, choices=('cw', 'ccw'), default='ccw', direction='in', render=_token),
            Param('point_mode', bool, default=False, direction='in',
                  render=lambda v: ('point_mode', None) if v else None),
        ),
        summary="Tessellation-evaluation-stage settings.", example="[tese(in='quads', spacing='fractional_odd_spacing')]",
    ),
]

REGISTRY = AttrRegistry(SPECS)

__all__ = ['AttributeHandlers', 'SPECS', 'REGISTRY']
