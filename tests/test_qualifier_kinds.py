# -------------------------------------------------------------
# @file          test_qualifier_kinds.py
# @description   GLSL memory qualifiers (readonly/writeonly/coherent/volatile/
#                restrict) and interpolation/auxiliary qualifiers (flat/smooth/
#                noperspective/centroid/sample/patch) on interface members:
#                that they parse and emit on [buffer] (including the
#                single-declarator shorthand), and that placing a memory
#                qualifier on [uniforms]/[varyings] or an interpolation
#                qualifier on [buffer] is a tlang error naming the member,
#                the qualifier and the source location. GL-free except the
#                one @pytest.mark.gl test, which proves the driver accepts
#                the emitted GLSL for a real dispatch.
# -------------------------------------------------------------

import struct

import pytest

from tlang.errors import TlangAttributeError
from tlang.compiler.shader_processor import ShaderProcessor


def _processor(name: str, src: str, strict: bool = True) -> ShaderProcessor:
    return ShaderProcessor(name, src, strict=strict)


def _text(proc: ShaderProcessor) -> str:
    return ''.join(line.data for line in proc.src_map.values())


# ---------------------------------------------------------------------------
# memory qualifiers on the [buffer] single-declarator shorthand
# ---------------------------------------------------------------------------

def test_memory_qualifier_on_same_line_shorthand():
    proc = _processor('demo', "[buffer] coherent uint xs[];\n")
    text = _text(proc)
    assert 'buffer xs__blk {' in text
    assert '    coherent uint xs[];' in text
    decl = proc.interfaces.resolve('xs', None, proc.diagnostics)
    assert decl.name == 'xs'  # the handle is unchanged by the qualifier
    assert decl.members[0].qualifiers == ('coherent',)


def test_memory_qualifier_on_two_line_shorthand():
    proc = _processor('demo', "[buffer]\ncoherent uint xs[];\n")
    text = _text(proc)
    assert 'buffer xs__blk {' in text
    assert '    coherent uint xs[];' in text
    decl = proc.interfaces.resolve('xs', None, proc.diagnostics)
    assert decl.name == 'xs'
    assert decl.members[0].qualifiers == ('coherent',)


def test_multiple_memory_qualifiers_kept_in_source_order():
    proc = _processor('demo', "[buffer] readonly coherent uint xs[];\n")
    text = _text(proc)
    assert '    readonly coherent uint xs[];' in text
    decl = proc.interfaces.resolve('xs', None, proc.diagnostics)
    assert decl.members[0].qualifiers == ('readonly', 'coherent')


def test_struct_form_member_carries_a_memory_qualifier():
    proc = _processor('demo', "[buffer(std430)]\nstruct S { coherent uint a; float b[]; };\n")
    text = _text(proc)
    assert 'coherent uint a;' in text
    assert 'float b[];' in text
    decl = proc.interfaces.resolve('S', None, proc.diagnostics)
    assert decl.members[0].qualifiers == ('coherent',)
    assert decl.members[1].qualifiers == ()


def test_shorthand_handle_is_still_the_member_name_with_a_qualifier():
    """A memory qualifier on the shorthand's declarator must not disturb the
    handle-is-the-member's-own-name contract (test_buffer_shorthand.py)."""
    proc = _processor('demo', "[buffer] coherent float partials[];\n")
    decl = proc.interfaces.resolve('partials', None, proc.diagnostics)
    assert decl.name == 'partials'
    assert decl.members[0].name == 'partials'
    assert decl.source_member == 'partials'
    assert 'Partials' not in proc.interfaces


# ---------------------------------------------------------------------------
# validation by interface kind: a memory qualifier is only legal on [buffer]
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('qualifier', ['readonly', 'writeonly', 'coherent', 'volatile', 'restrict'])
def test_memory_qualifier_rejected_on_uniforms_struct_member(qualifier):
    src = (
        "[uniforms]\n"                      # line 1
        "struct Frame {\n"                  # line 2
        "    mat4 view;\n"                  # line 3
        f"    {qualifier} float time;\n"    # line 4 -- the offending member
        "};\n"                              # line 5
    )
    with pytest.raises(TlangAttributeError) as exc_info:
        _processor('demo', src)
    msg = str(exc_info.value)
    assert 'time' in msg
    assert qualifier in msg
    assert 'demo:4' in msg


@pytest.mark.parametrize('qualifier', ['readonly', 'writeonly', 'coherent', 'volatile', 'restrict'])
def test_memory_qualifier_rejected_on_varyings_struct_member(qualifier):
    src = (
        "[varyings]\n"                      # line 1
        "struct VertexOut {\n"              # line 2
        "    vec3 uv;\n"                    # line 3
        f"    {qualifier} vec3 color;\n"    # line 4 -- the offending member
        "};\n"                              # line 5
    )
    with pytest.raises(TlangAttributeError) as exc_info:
        _processor('demo', src)
    msg = str(exc_info.value)
    assert 'color' in msg
    assert qualifier in msg
    assert 'demo:4' in msg


# ---------------------------------------------------------------------------
# validation by interface kind: an interpolation/auxiliary qualifier is only
# legal on [varyings]
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('qualifier', ['flat', 'smooth', 'noperspective', 'centroid', 'sample', 'patch'])
def test_interpolation_qualifier_rejected_on_buffer_struct_member(qualifier):
    src = (
        "[buffer(std430)]\n"             # line 1
        "struct S {\n"                   # line 2
        f"    {qualifier} uint a;\n"     # line 3 -- the offending member
        "    float b[];\n"               # line 4
        "};\n"                           # line 5
    )
    with pytest.raises(TlangAttributeError) as exc_info:
        _processor('demo', src)
    msg = str(exc_info.value)
    assert 'a' in msg
    assert qualifier in msg
    assert 'demo:3' in msg


def test_interpolation_qualifier_rejected_on_buffer_shorthand():
    with pytest.raises(TlangAttributeError) as exc_info:
        _processor('demo', "[buffer] flat uint xs[];\n")
    msg = str(exc_info.value)
    assert 'xs' in msg
    assert 'flat' in msg
    assert 'demo:1' in msg


def test_memory_qualifier_error_names_source_location_across_lines():
    """The error must point at the physical line the offending member sits
    on, not line 1 of the struct's opening brace."""
    src = (
        "[uniforms]\n"          # line 1
        "struct Frame {\n"      # line 2
        "    mat4 view;\n"      # line 3
        "    coherent float k;\n"  # line 4
        "};\n"                  # line 5
    )
    with pytest.raises(TlangAttributeError) as exc_info:
        _processor('demo', src)
    msg = str(exc_info.value)
    assert 'demo:4' in msg
    assert 'k' in msg
    assert 'coherent' in msg


# ---------------------------------------------------------------------------
# GL: proves the driver accepts a member-level memory qualifier emitted by
# the [buffer] shorthand, reading and writing the same handle
# ---------------------------------------------------------------------------

COHERENT_BUFFER_SRC = """\
[buffer] coherent uint xs[];

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_go() {{
    xs[0] = xs[0] + 1u;
}}
"""


@pytest.mark.gl
def test_gl_coherent_buffer_member_builds_and_dispatches(gl_ctx, make_shader_dir):
    d = make_shader_dir({'demo.tlang': COHERENT_BUFFER_SRC.format()})
    from tlang import ShaderManager

    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), strict=True)
    sh = sm.get_shader('demo')
    kernel = sh.get_kernel('cs_go')

    assert 'xs' in kernel.bindings

    data = gl_ctx.buffer(struct.pack('I', 41))
    kernel.bind_ssbo('xs', data)
    kernel.dispatch(1, 1, 1)

    (result,) = struct.unpack('I', data.read())
    assert result == 42

    data.release()
