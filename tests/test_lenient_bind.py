# -------------------------------------------------------------
# @file          test_lenient_bind.py
# @description   `bind(**superset)` on Kernel and Pipeline takes more than SSBOs: every texture,
#                image, atomic counter and uniform the artifact uses is routed to its strict
#                method by name, and every name it does not use (a sibling kernel's texture, a
#                uniform the compiler optimized out) is ignored -- one dict serves every
#                artifact. The strict methods stay strict, and a required texture/image never
#                bound is still an error at dispatch/render.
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
    shader = build_manager(make_shader_dir({'k.tlang': SRC})).get_shader('k')
    return shader.get_kernel('cs_sample'), shader.get_kernel('cs_store')


def test_one_superset_dict_serves_two_kernels(gl_ctx, kernels):
    sample, store = kernels
    src = gl_ctx.texture((1, 1), 4, data=bytes([128, 0, 0, 255]))
    dst = gl_ctx.texture((1, 1), 4)
    out = gl_ctx.buffer(reserve=4)
    everything = dict(Out=out, src=src, dst=(dst, False, True, 0, 0), gain=0.5,
                      unusedHere=3.0, NotDeclaredAnywhere=object())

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


def test_strict_methods_still_raise_on_names_the_artifact_does_not_use(kernels):
    sample, store = kernels
    with pytest.raises(TlangBindingError):
        sample.set_uniforms(unusedHere=1.0)     # optimized out of cs_sample
    with pytest.raises(TlangBindingError):
        store.bind_textures(src=None)           # cs_store never samples `src`
    with pytest.raises(TlangBindingError):
        sample.bind_images(dst=None)


def test_a_required_texture_left_out_still_raises_at_dispatch(gl_ctx, kernels):
    sample, _store = kernels
    out = gl_ctx.buffer(reserve=4)
    sample.bind(Out=out, gain=1.0)  # lenient: no error for the missing texture here...
    with pytest.raises(TlangBindingError, match='src'):
        sample.dispatch(1)          # ...but dispatch still refuses to run without it
    out.release()


def test_a_required_buffer_left_out_still_raises_at_bind(kernels):
    sample, _store = kernels
    with pytest.raises(TlangBindingError, match='Out'):
        sample.bind(gain=1.0)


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
    pipeline = build_manager(make_shader_dir({'draw.tlang': RASTER_SRC})).get_shader('draw').get_pipeline('draw')
    vbo = gl_ctx.buffer(struct.pack('8f', -1, -1, 1, -1, -1, 1, 1, 1))
    vao = gl_ctx.vertex_array(pipeline.mglo, [(vbo, '2f', 'vert')])
    tex = gl_ctx.texture((1, 1), 4, data=bytes([100, 50, 200, 255]))
    fbo = gl_ctx.framebuffer(color_attachments=[gl_ctx.texture((1, 1), 4)])
    fbo.use()

    pipeline.bind(tex=tex, scale=0.5, neverRead=1.0, SomeOtherKernelsBuffer=object())
    pipeline.render(vao, moderngl.TRIANGLE_STRIP)
    assert list(fbo.color_attachments[0].read()) == pytest.approx([50, 25, 100, 128], abs=1)

    with pytest.raises(TlangBindingError):
        pipeline.set_uniform('neverRead', 1.0)

    for r in (vbo, vao, tex, fbo): r.release()
