# -------------------------------------------------------------
# @file          test_lenient_bind.py
# @description   `bind()` takes every kind of resource. Names that only other shaders use are
#                ignored, so that one dict serves them all, and one that no shader mentions is
#                an error.
# -------------------------------------------------------------

import struct

import moderngl
import pytest

from tlang.errors import TlangBindingError

pytestmark = pytest.mark.gl

SRC = """\
layout(std430) buffer Out { float result; };
layout(rgba8) uniform writeonly image2D dst;
uniform sampler2D src;
uniform float gain;
uniform float unusedHere;

[shader('compute'), numthreads(1, 1, 1)]
void cs_sample() { result = texelFetch(src, ivec2(0, 0), 0).r * gain; }

[shader('compute'), numthreads(1, 1, 1)]
void cs_store() { imageStore(dst, ivec2(0, 0), vec4(gain, 0.0, 0.0, 1.0)); }
"""


@pytest.fixture
def kernels(build_manager, make_shader_dir):
    shader = build_manager(make_shader_dir({'k.tlang': SRC}))['k']
    return shader.kernels['cs_sample'], shader.kernels['cs_store']


def test_one_superset_dict_serves_two_kernels(gl_ctx, kernels):
    sample, store = kernels
    src = gl_ctx.texture((1, 1), 4, data=bytes([128, 0, 0, 255]))
    dst = gl_ctx.texture((1, 1), 4)
    out = gl_ctx.buffer(reserve=4)
    everything = dict(Out=out, src=src, dst=(dst, False, True, 0, 0), gain=0.5,
                      unusedHere=3.0)

    sample.bind(**everything)   # dst is not this kernel's; unusedHere was optimized out
    sample.dispatch(1)
    assert struct.unpack('f', out.read())[0] == pytest.approx(0.25, abs=1 / 255)

    store.bind(**everything)    # neither Out nor src is this kernel's
    store.dispatch(1)
    assert dst.read()[0] == pytest.approx(128, abs=1)

    for r in (src, dst, out): r.release()


def test_uniform_values_are_set_through_bind(gl_ctx, kernels):
    sample, _store = kernels
    out = gl_ctx.buffer(reserve=4)
    sample.bind(Out=out, gain=2.0)
    assert sample.mglo['gain'].value == pytest.approx(2.0)
    out.release()


def test_a_required_texture_left_out_still_raises_at_dispatch(gl_ctx, kernels):
    sample, _store = kernels
    out = gl_ctx.buffer(reserve=4)
    sample.bind(Out=out, gain=1.0)  # lenient: no error for the missing texture here...
    with pytest.raises(TlangBindingError, match='src'):
        sample.dispatch(1)          # ...but dispatch still refuses to run without it
    out.release()


def test_a_name_that_no_shader_mentions_is_an_error(kernels):
    sample, _store = kernels
    sample.bind(dst=None, unusedHere=1.0)  # another kernel's, and one compiled out
    with pytest.raises(TlangBindingError, match="'gian'.*Did you mean 'gain'"):
        sample.bind(gian=1.0)
    with pytest.raises(TlangBindingError, match='gian'):
        sample.dispatch(gian=1.0)


RASTER_SRC = '''\
[program('draw', vert='vs_main', frag='fs_main')]

[shader('vertex')]
[glsl(
    in vec2 vert;
)]
void vs_main() { gl_Position = vec4(vert, 0.0, 1.0); }

[shader('fragment')]
[glsl(
    uniform sampler2D tex;
    uniform float scale;
    uniform float neverRead;
    out vec4 fragColor;
)]
void fs_main() { fragColor = texture(tex, vec2(0.5)) * scale; }
'''


def test_pipeline_bind_routes_textures_and_uniforms(gl_ctx, build_manager, make_shader_dir):
    pipeline = build_manager(make_shader_dir({'draw.tlang': RASTER_SRC}))['draw'].pipelines['draw']
    vbo = gl_ctx.buffer(struct.pack('8f', -1, -1, 1, -1, -1, 1, 1, 1))
    vao = gl_ctx.vertex_array(pipeline.mglo, [(vbo, '2f', 'vert')])
    tex = gl_ctx.texture((1, 1), 4, data=bytes([100, 50, 200, 255]))
    fbo = gl_ctx.framebuffer(color_attachments=[gl_ctx.texture((1, 1), 4)])
    fbo.use()

    pipeline.bind(tex=tex, scale=0.5, neverRead=1.0)
    pipeline.render(vao, moderngl.TRIANGLE_STRIP)
    assert list(fbo.color_attachments[0].read()) == pytest.approx([50, 25, 100, 128], abs=1)

    for r in (vbo, vao, tex, fbo): r.release()
