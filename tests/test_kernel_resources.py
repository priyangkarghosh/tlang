# -------------------------------------------------------------
# @file          test_kernel_resources.py
# @description   Images declared as plain GLSL uniforms, and a kernel's work-group
#                shared memory.
# -------------------------------------------------------------

import struct

import pytest

from tlang.errors import TlangError


IMAGE_SRC = '''\
layout(r32f) uniform writeonly image2D _outValues;
layout(r32f) uniform readonly image2D _inValues;
uniform int _scale;

struct Reduction { uint most; uint seen; };

shared Reduction reduction;
shared uint perLane[4], spare;

[compute(2, 2)]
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
def test_gl_shared_memory_beside_a_program(gl_ctx, make_shader_dir):
    # GLSL takes shared memory in no stage but compute
    d = make_shader_dir({'main.tlang': '''
shared uint total;

[compute(4)]
void k() { atomicAdd(total, 1u); }

[program('default', vertex='vs', fragment='fs')]

[vertex]
void vs() { gl_Position = vec4(0.0); }

[fragment]
[glsl(out vec4 color;)]
void fs() { color = vec4(1.0); }
'''})
    from tlang import ShaderManager

    assert set(ShaderManager(d)['main'].pipelines) == {'default'}


@pytest.mark.gl
def test_gl_image_uniforms_and_shared_memory(gl_ctx, make_shader_dir):
    d = make_shader_dir({'main.tlang': IMAGE_SRC})
    from tlang import ShaderManager

    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), strict=True, keep_sources=True)
    kernel = sm['main'].kernels['cs_scale']

    src = gl_ctx.texture((2, 2), 1, struct.pack('4f', 1, 2, 3, 4), dtype='f4')
    out = gl_ctx.texture((2, 2), 1, dtype='f4')
    assert {'_inValues', '_outValues'} <= set(kernel.image_units)
    kernel.bind(_inValues=src, _outValues=out, _scale=3)
    kernel.dispatch(1, 1, 1)
    gl_ctx.memory_barrier()

    assert struct.unpack('4f', out.read()) == (3.0, 6.0, 9.0, 12.0)
    for t in (src, out): t.release()


def test_a_member_of_a_buffer_takes_no_layout():
    from tlang.compiler.shader_processor import ShaderProcessor

    with pytest.raises(TlangError):
        ShaderProcessor('d', '[buffer]\nstruct B { layout(r32f) float x[]; };\n')


MANY_IMAGES_SRC = '''\
layout(r32f) uniform writeonly image2D _out0;
layout(r32f) uniform writeonly image2D _out1;
layout(r32f) uniform writeonly image2D _out2;
layout(r32f) uniform writeonly image2D _out3;
layout(r32f) uniform writeonly image2D _out4;
layout(r32f) uniform writeonly image2D _out5;
layout(r32f) uniform writeonly image2D _out6;
layout(r32f) uniform writeonly image2D _out7;
layout(r32f) uniform writeonly image2D _out8;

[compute(1)]
void cs_one() { imageStore(_out8, ivec2(0), vec4(5.0)); }
'''


@pytest.mark.gl
def test_gl_unused_images_take_no_unit(gl_ctx, make_shader_dir):
    # more images declared than the 8 units GL guarantees, of which the kernel uses one
    d = make_shader_dir({'main.tlang': MANY_IMAGES_SRC})
    from tlang import ShaderManager

    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), strict=True)
    kernel = sm['main'].kernels['cs_one']
    assert set(kernel.image_units) == {'_out8'}

    out = gl_ctx.texture((1, 1), 1, dtype='f4')
    kernel.bind(_out8=out)
    kernel.dispatch(1, 1, 1)
    gl_ctx.memory_barrier()
    assert struct.unpack('f', out.read()) == (5.0,)
    out.release()
