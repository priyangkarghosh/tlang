# -------------------------------------------------------------
# @file          test_kernel_resources.py
# @description   Images declared in a loose [uniforms] struct (a member may carry its own
#                layout(...) and memory qualifiers, as GLSL allows on an image), and a
#                kernel's own work-group shared memory through [shared(Type name)], so
#                neither needs a raw [glsl(...)] block.
# -------------------------------------------------------------

import struct

import pytest

from tlang.errors import TlangError


IMAGE_SRC = '''\
[uniforms]
struct Images {
    layout(r32f) writeonly image2D _outValues;
    layout(r32f) readonly image2D _inValues;
    int _scale;
};

struct Reduction { uint most; uint seen; };

[shader('compute')]
[numthreads(2, 2, 1)]
[shared(Reduction reduction)]
[shared(uint perLane[4], spare)]
void cs_scale() {
    ivec2 q = ivec2(gl_GlobalInvocationID.xy);
    if (gl_LocalInvocationIndex == 0u) { reduction.most = 0u; reduction.seen = 0u; }
    barrier();
    perLane[gl_LocalInvocationIndex] = gl_LocalInvocationIndex;
    atomicAdd(reduction.seen, 1u);
    barrier();
    float v = imageLoad(_inValues, q).r;
    imageStore(_outValues, q, vec4(v * float(_scale) + float(reduction.seen) * 0.0 + float(perLane[0])));
}
'''


@pytest.mark.gl
def test_gl_image_uniforms_and_shared_memory(gl_ctx, make_shader_dir):
    d = make_shader_dir({'main.tlang': IMAGE_SRC})
    from tlang import ShaderManager

    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), strict=True, keep_sources=True)
    kernel = sm.get_shader('main').get_kernel('cs_scale')

    src = gl_ctx.texture((2, 2), 1, struct.pack('4f', 1, 2, 3, 4), dtype='f4')
    out = gl_ctx.texture((2, 2), 1, dtype='f4')
    assert {'_inValues', '_outValues'} <= set(kernel.image_units)
    kernel.bind(_inValues=src, _outValues=out, _scale=3)
    kernel.dispatch(1, 1, 1)
    gl_ctx.memory_barrier()

    assert struct.unpack('4f', out.read()) == (3.0, 6.0, 9.0, 12.0)
    for t in (src, out): t.release()


def test_image_layout_and_memory_qualifiers_emit_as_loose_uniforms(make_shader_dir):
    from tlang.compiler.shader_processor import ShaderProcessor

    text = ''.join(l.data for l in ShaderProcessor('d', IMAGE_SRC).src_map.values())
    assert 'layout(r32f) writeonly uniform image2D _outValues;' in text
    assert 'layout(r32f) readonly uniform image2D _inValues;' in text
    assert 'uniform int _scale;' in text


def test_memory_qualifier_still_rejected_on_a_non_image_uniform():
    from tlang.compiler.shader_processor import ShaderProcessor

    with pytest.raises(TlangError):
        ShaderProcessor('d', '[uniforms]\nstruct U { writeonly float x; };\n')


def test_member_layout_rejected_outside_uniforms():
    from tlang.compiler.shader_processor import ShaderProcessor

    with pytest.raises(TlangError):
        ShaderProcessor('d', '[buffer]\nstruct B { layout(r32f) float x[]; };\n')


def test_image_rejected_in_a_std140_block():
    from tlang.compiler.shader_processor import ShaderProcessor

    with pytest.raises(TlangError):
        ShaderProcessor('d', '[uniforms(std140)]\nstruct U { layout(r32f) image2D img; };\n')


MANY_IMAGES_SRC = '''\
[uniforms]
struct Outputs {
    layout(r32f) writeonly image2D _out0;
    layout(r32f) writeonly image2D _out1;
    layout(r32f) writeonly image2D _out2;
    layout(r32f) writeonly image2D _out3;
    layout(r32f) writeonly image2D _out4;
    layout(r32f) writeonly image2D _out5;
    layout(r32f) writeonly image2D _out6;
    layout(r32f) writeonly image2D _out7;
    layout(r32f) writeonly image2D _out8;
};

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_one() { imageStore(_out8, ivec2(0), vec4(5.0)); }
'''


@pytest.mark.gl
def test_gl_unused_images_take_no_unit(gl_ctx, make_shader_dir):
    # more images declared than the 8 units GL guarantees, of which the kernel uses one
    d = make_shader_dir({'main.tlang': MANY_IMAGES_SRC})
    from tlang import ShaderManager

    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), strict=True)
    kernel = sm.get_shader('main').get_kernel('cs_one')
    assert set(kernel.image_units) == {'_out8'}

    out = gl_ctx.texture((1, 1), 1, dtype='f4')
    kernel.bind(_out8=out)
    kernel.dispatch(1, 1, 1)
    gl_ctx.memory_barrier()
    assert struct.unpack('f', out.read()) == (5.0,)
    out.release()
