# -------------------------------------------------------------
# @file          test_artifact.py
# @description   What kernels and pipelines share: binding by name, the uniform cache, and binding
#                again what something else replaced.
# -------------------------------------------------------------

import struct

import moderngl
import pytest

import tlang
from tlang.errors import TlangError

pytestmark = pytest.mark.gl

SRC = '''\
uniform vec2 pair;
uniform sampler2D tex;
uniform sampler2D many[2];
layout(std430) buffer Out { float result[]; };
[uniforms(std140)]
struct First { float first; };
[uniforms(std140)]
struct Second { float second; };

[shader('compute'), numthreads(1, 1, 1)]
void cs_pair() { result[0] = pair.x + pair.y; }

[shader('compute'), numthreads(1, 1, 1)]
void cs_tex() { result[0] = texelFetch(tex, ivec2(0), 0).r * 255.0; }

[shader('compute'), numthreads(1, 1, 1)]
void cs_many() {
    float both = texelFetch(many[0], ivec2(0), 0).r + texelFetch(many[1], ivec2(0), 0).r;
    result[0] = both * 255.0;
}

[shader('compute'), numthreads(1, 1, 1)]
void cs_first() { result[0] = first; }

[shader('compute'), numthreads(1, 1, 1)]
void cs_second() { result[0] = second; }

[shader('compute'), numthreads(1, 1, 1)]
void cs_both() { result[0] = first + second; }

[program('draw', vert='vs', frag='fs')]

[shader('vertex')]
void vs() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }

[shader('fragment')]
[glsl(out vec4 color;)]
void fs() { color = vec4(pair, texelFetch(tex, ivec2(0), 0).r, 1.0); }
'''


@pytest.fixture
def shader(gl_ctx, make_shader_dir, build_manager):
    return build_manager(make_shader_dir({'artifact.tlang': SRC})).get_shader('artifact')


@pytest.fixture
def out(gl_ctx):
    return gl_ctx.buffer(reserve=16)


def value(out) -> float:
    return struct.unpack('f', out.read(4))[0]


def texture(gl_ctx, level: int):
    return gl_ctx.texture((1, 1), 1, bytes([level]))


def test_a_list_changed_in_place_is_sent_again(shader, out):
    kernel, pair = shader.get_kernel('cs_pair'), [1.0, 2.0]
    kernel.dispatch(pair=pair, Out=out)
    pair[0] = 5.0
    kernel.dispatch(pair=pair)
    assert value(out) == 7.0


def test_a_list_changed_in_place_is_sent_again_to_a_pipeline(shader):
    pipeline, pair = shader.get_pipeline('draw'), [1.0, 2.0]
    pipeline.set_uniform('pair', pair)
    pair[0] = 5.0
    pipeline.set_uniform('pair', pair)
    assert pipeline['pair'].value == (5.0, 2.0)


def test_a_value_that_does_not_fit_raises_every_time(shader, out):
    kernel = shader.get_kernel('cs_pair')
    for _ in range(2):
        with pytest.raises(struct.error): kernel.bind(pair=(1.0, 2.0, 3.0), Out=out)
    for _ in range(2):
        with pytest.raises(struct.error): kernel.set_uniform('pair', (1.0, 2.0, 3.0))


def test_a_texture_list_changed_in_place_is_bound_again(gl_ctx, shader, out):
    kernel = shader.get_kernel('cs_many')
    textures = [texture(gl_ctx, 1), texture(gl_ctx, 2)]
    kernel.dispatch(many=textures, Out=out)
    assert value(out) == pytest.approx(3.0)
    textures[0] = texture(gl_ctx, 10)
    kernel.dispatch(many=textures)
    assert value(out) == pytest.approx(12.0)


def test_invalidate_bindings_covers_textures(gl_ctx, shader, out):
    kernel = shader.get_kernel('cs_tex')
    kernel.dispatch(tex=texture(gl_ctx, 3), Out=out)
    texture(gl_ctx, 9).use(kernel.texture_units['tex'])
    tlang.invalidate_bindings(gl_ctx)
    kernel.dispatch()
    assert value(out) == pytest.approx(3.0)


def test_bind_takes_a_uniform_block(gl_ctx, shader, out):
    kernel = shader.get_kernel('cs_first')
    kernel.dispatch(First=gl_ctx.buffer(struct.pack('4f', 4, 0, 0, 0)), Out=out)
    assert value(out) == 4.0
    with pytest.raises(TlangError, match='uniform block'): kernel.bind(First=1.0)


def test_kernels_that_share_a_uniform_block_index_keep_their_own(gl_ctx, shader, out):
    first, second = shader.get_kernel('cs_first'), shader.get_kernel('cs_second')
    assert first.uniform_blocks['First'] == second.uniform_blocks['Second']
    first.bind_ubo('First', gl_ctx.buffer(struct.pack('4f', 4, 0, 0, 0)))
    second.bind_ubo('Second', gl_ctx.buffer(struct.pack('4f', 5, 0, 0, 0)))
    first.dispatch(Out=out)
    assert value(out) == 4.0
    second.dispatch(Out=out)
    assert value(out) == 5.0


def test_binding_one_uniform_block_does_not_vouch_for_the_other(gl_ctx, shader, out):
    both, first = shader.get_kernel('cs_both'), shader.get_kernel('cs_first')
    blocks = [gl_ctx.buffer(struct.pack('4f', n, 0, 0, 0)) for n in (1, 2, 10, 20)]
    both.bind_ubos(First=blocks[0], Second=blocks[1])
    first.bind_ubo('First', blocks[2])  # replaces one of them
    other = 'Second' if both.uniform_blocks['First'] == first.uniform_blocks['First'] else 'First'
    both.bind_ubo(other, blocks[3])
    both.dispatch(Out=out)
    assert value(out) == 21.0 if other == 'Second' else 22.0


def test_a_buffer_that_fails_to_bind_fails_again(gl_ctx, shader):
    kernel = shader.get_kernel('cs_pair')
    pinned = tlang.BufferPool(gl_ctx).alloc_pinned(4, tag='out')
    kernel.bind(pair=(1.0, 2.0), Out=(pinned, 0, 4))
    pinned.release()
    for _ in range(2):
        with pytest.raises(TlangError, match='pinned buffer after release'): kernel.dispatch()


def test_a_failed_bind_does_not_leave_its_textures_to_others(gl_ctx, shader, out):
    one, many = shader.get_kernel('cs_tex'), shader.get_kernel('cs_many')
    assert one.texture_units['tex'] == many.texture_units['many'][0]
    one.dispatch(tex=texture(gl_ctx, 3), Out=out)
    textures = texture(gl_ctx, 9), texture(gl_ctx, 9)
    many.bind(many=textures, Out=out)
    textures[1].release()
    with pytest.raises(AttributeError): many.dispatch()
    one.dispatch()
    assert value(out) == pytest.approx(3.0)


def test_a_freed_uniform_block_is_caught(gl_ctx, shader, out):
    kernel, pool = shader.get_kernel('cs_first'), tlang.BufferPool(gl_ctx)
    handle = pool.alloc_temp(16)
    kernel.dispatch(First=handle, Out=out)
    pool.free_temp(handle)
    with pytest.raises(TlangError, match="bound to 'First' has been freed"): kernel.dispatch()


def test_indirect_dispatch_from_a_pinned_buffer(gl_ctx, shader, out):
    pool = tlang.BufferPool(gl_ctx)
    pinned = pool.alloc_pinned(12, tag='args')
    pinned.write(struct.pack('3I', 1, 1, 1))
    shader.get_kernel('cs_pair').dispatch_indirect(pinned, pair=(1.0, 2.0), Out=out)
    assert value(out) == 3.0


def test_dispatch_timed_takes_bindings(shader, out):
    assert shader.get_kernel('cs_pair').dispatch_timed(pair=(3.0, 4.0), Out=out) > 0
    assert value(out) == 7.0


def test_bound_tells_what_is_bound(gl_ctx, shader, out):
    kernel, tex = shader.get_kernel('cs_tex'), texture(gl_ctx, 3)
    kernel.bind(tex=tex, Out=(out, 4, 8))
    held = kernel.bound.buffers['Out']
    assert (held.buffer, held.offset, held.size) == (out, 4, 8)
    assert kernel.bound.textures == {'tex': tex}

    kernel = shader.get_kernel('cs_pair')
    kernel.set_uniform('pair', (1.0, 2.0))
    assert kernel.bound.uniforms == {'pair': (1.0, 2.0)}


def test_a_pipeline_binds_an_unchanged_texture_once(gl_ctx, shader, monkeypatch):
    pipeline, tex, uses = shader.get_pipeline('draw'), texture(gl_ctx, 3), []
    real = moderngl.Texture.use
    monkeypatch.setattr(moderngl.Texture, 'use', lambda *a, **k: (uses.append(1), real(*a, **k)))
    target = gl_ctx.framebuffer([gl_ctx.texture((1, 1), 4, dtype='f4')])
    target.use()
    vao = gl_ctx.vertex_array(pipeline.mglo, [])

    pipeline.bind(tex=tex, pair=(1.0, 2.0))
    pipeline.render(vao, moderngl.TRIANGLES, vertices=3)
    uses.clear()
    for _ in range(3):
        pipeline.bind(tex=tex, pair=(1.0, 2.0))
        pipeline.render(vao, moderngl.TRIANGLES, vertices=3)
    assert not uses
