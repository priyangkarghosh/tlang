# -------------------------------------------------------------
# @file          test_raw_glsl_attribute.py
# @description   `[glsl(...)]` takes raw GLSL: its argument text is
#                never split into attribute args/kwargs, so GLSL such as
#                `layout(rgba16f, binding=0) uniform ... image2D x;` is accepted. A GL-free
#                tier checks parsing; a GL tier checks the block compiles, an explicit image
#                `binding = N` is honoured, and unpinned images are allocated around it.
# -------------------------------------------------------------

import pytest

from tlang.compiler.shader_processor import ShaderProcessor
from tlang.errors import TlangAttributeError
from tlang.frontend.attribute_manager import AttributeManager


DOWNSTREAM_SRC = """\
[compute(16, 16)]
[glsl(
    layout(rgba16f, binding=0) uniform writeonly image2D _mainTex;
    uniform sampler2D _mergeTex;
)]
void build_cascade() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    imageStore(_mainTex, p, texelFetch(_mergeTex, p, 0));
}
"""


# ---------------------------------------------------------------------------
# GL-free: parsing
# ---------------------------------------------------------------------------

def test_raw_attribute_yields_no_args_or_kwargs():
    attr = AttributeManager.match_attr("glsl(layout(rgba16f, binding=0) uniform image2D a; int b = 1, c = 2;)")
    assert attr is not None
    assert attr.args == [] and attr.kwargs == {}
    assert 'binding=0' in attr.raw_args and 'int b = 1, c = 2;' in attr.raw_args


def test_ordinary_attributes_still_split_their_arguments():
    attr = AttributeManager.match_attr("program('draw', vertex='vs', fragment='fs')")
    assert attr.args == ['draw'] and attr.kwargs == {'vertex': 'vs', 'fragment': 'fs'}


def test_glsl_with_binding_kwarg_shaped_glsl_processes():
    """`binding=0` inside the raw text is GLSL, not an attribute keyword argument."""
    proc = ShaderProcessor('lcomp', DOWNSTREAM_SRC)
    fn = proc.funcs.keyed_items['build_cascade'][0]
    text = '\n'.join(fn.config)
    assert 'layout(rgba16f, binding=0) uniform writeonly image2D _mainTex;' in text
    assert 'uniform sampler2D _mergeTex;' in text


def test_glsl_text_reaches_config_verbatim_including_commas_and_assignments():
    src = """\
[compute(1)]
[glsl(
    const int A = 1, B = 2;  // a comment, with = signs
    layout(std430, binding = 5) buffer Pinned { uint v[]; };
)]
void cs() { v[0] = uint(A + B); }
"""
    fn = ShaderProcessor('m', src).funcs.keyed_items['cs'][0]
    text = '\n'.join(fn.config)
    assert 'const int A = 1, B = 2;  // a comment, with = signs' in text
    assert 'layout(std430, binding = 5) buffer Pinned { uint v[]; };' in text


def test_the_lines_above_a_stage_have_those_of_its_attributes():
    src = """\
[varyings]
struct V { vec2 uv; };
[in(V)]
[fragment(early_tests=true)]
[glsl(
    out vec4 colour;
)]
void fs() { colour = vec4(uv, 0, 1); }
"""
    process = ShaderProcessor('m', src)
    process.resolve_interfaces(process.interfaces)
    config = '\n'.join(process.funcs.keyed_items['fs'][0].config)
    assert '#line 6 "m"\n    out vec4 colour;' in config
    assert '#line 4 "m"\nlayout(early_fragment_tests) in;' in config
    assert '#line 3 "m"\nlayout(location = 0) in vec2 uv;' in config


@pytest.mark.parametrize('attr', ['glsl(uniform float x;)', 'in(V)', 'out(V)'])
def test_a_function_that_is_no_stage_takes_no_stage_attribute(attr):
    with pytest.raises(TlangAttributeError, match=r"^m:1: \[\w+\] goes on a stage, such as a \[compute\] function, "
                                                  r"which 'h' isn't"):
        ShaderProcessor('m', f'[{attr}]\nfloat h() {{ return 1.0; }}\n')


def test_glsl_layout_in_line_is_still_conflict_checked():
    """Raw does not mean unexamined: a verbatim `layout(...) in;` still merges with the stage's
    generated layout, so it collides with [compute]."""
    src = """\
[compute(8)]
[glsl(layout(local_size_x = 4) in;)]
void cs() { }
"""
    with pytest.raises(TlangAttributeError, match='layout'):
        ShaderProcessor('m', src)


# ---------------------------------------------------------------------------
# GL: the block compiles, and pinned image units are honoured
# ---------------------------------------------------------------------------

@pytest.mark.gl
def test_downstream_glsl_compiles_and_honours_the_pinned_image_unit(build_manager, make_shader_dir):
    d = make_shader_dir({'lcomp.tlang': DOWNSTREAM_SRC})
    sm = build_manager(d)
    kernel = sm['lcomp'].kernels['build_cascade']
    assert kernel.image_units == {'_mainTex': 0}
    assert kernel.texture_units == {'_mergeTex': 0}
    assert kernel.mglo['_mainTex'].value == 0


PINNED_AND_FREE_SRC = """\
[compute(1)]
[glsl(
    layout(rgba8, binding=0) uniform writeonly image2D pinned;
    layout(rgba8) uniform writeonly image2D free;
    uniform sampler2D src;
)]
void cs_copy() {
    vec4 v = texelFetch(src, ivec2(0, 0), 0);
    imageStore(pinned, ivec2(0, 0), v);
    imageStore(free, ivec2(0, 0), v.abgr);
}
"""


@pytest.mark.gl
def test_unpinned_image_is_allocated_around_the_pin_and_both_receive_writes(gl_ctx, build_manager, make_shader_dir):
    """An explicit `binding = 0` keeps image unit 0; tlang gives the unpinned image a different
    unit, so a real imageStore lands in the right texture for both."""
    d = make_shader_dir({'copy.tlang': PINNED_AND_FREE_SRC})
    kernel = build_manager(d)['copy'].kernels['cs_copy']
    assert kernel.image_units['pinned'] == 0
    assert kernel.image_units['free'] not in (0, None)

    src = gl_ctx.texture((1, 1), 4, data=bytes([10, 20, 30, 40]))
    pinned = gl_ctx.texture((1, 1), 4)
    free = gl_ctx.texture((1, 1), 4)
    kernel.bind(src=src)
    kernel.bind(pinned=(pinned, False, True))
    kernel.bind(free=(free, False, True))
    kernel.dispatch(1, 1, 1)

    assert list(pinned.read()) == [10, 20, 30, 40]
    assert list(free.read()) == [40, 30, 20, 10]
    for t in (src, pinned, free): t.release()
