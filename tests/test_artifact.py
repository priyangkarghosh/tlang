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
layout(std140) uniform First { float first; };
layout(std140) uniform Second { float second; };

[compute(1)]
void cs_pair() { result[0] = pair.x + pair.y; }

[compute(1)]
void cs_tex() { result[0] = texelFetch(tex, ivec2(0), 0).r * 255.0; }

[compute(1)]
void cs_many() {
    float both = texelFetch(many[0], ivec2(0), 0).r + texelFetch(many[1], ivec2(0), 0).r;
    result[0] = both * 255.0;
}

[compute(1)]
void cs_first() { result[0] = first; }

[compute(1)]
void cs_second() { result[0] = second; }

[compute(1)]
void cs_both() { result[0] = first + second; }

[program('draw', vertex='vs', fragment='fs')]

[vertex]
void vs() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }

[fragment]
[glsl(out vec4 color;)]
void fs() { color = vec4(pair, texelFetch(tex, ivec2(0), 0).r, 1.0); }
'''


@pytest.fixture
def shader(gl_ctx, make_shader_dir, build_manager):
    return build_manager(make_shader_dir({'artifact.tlang': SRC}))['artifact']


@pytest.fixture
def out(gl_ctx):
    return gl_ctx.buffer(reserve=16)


def value(out) -> float:
    return struct.unpack('f', out.read(4))[0]


def texture(gl_ctx, level: int):
    return gl_ctx.texture((1, 1), 1, bytes([level]))


def test_a_list_changed_in_place_is_sent_again(shader, out):
    kernel, pair = shader.kernels['cs_pair'], [1.0, 2.0]
    kernel.dispatch(pair=pair, Out=out)
    pair[0] = 5.0
    kernel.dispatch(pair=pair)
    assert value(out) == 7.0


def test_a_list_changed_in_place_is_sent_again_to_a_pipeline(shader):
    pipeline, pair = shader.pipelines['draw'], [1.0, 2.0]
    pipeline.bind(pair=pair)
    pair[0] = 5.0
    pipeline.bind(pair=pair)
    assert pipeline.mglo['pair'].value == (5.0, 2.0)


def test_a_value_that_does_not_fit_raises_every_time(shader, out):
    kernel = shader.kernels['cs_pair']
    for _ in range(2):
        with pytest.raises(TlangError, match="can't set the vec2 'pair'"):
            kernel.bind(pair=(1.0, 2.0, 3.0), Out=out)
    for _ in range(2):
        with pytest.raises(TlangError): kernel.bind(pair=(1.0, 2.0, 3.0))


def test_a_texture_list_changed_in_place_is_bound_again(gl_ctx, shader, out):
    kernel = shader.kernels['cs_many']
    textures = [texture(gl_ctx, 1), texture(gl_ctx, 2)]
    kernel.dispatch(many=textures, Out=out)
    assert value(out) == pytest.approx(3.0)
    textures[0] = texture(gl_ctx, 10)
    kernel.dispatch(many=textures)
    assert value(out) == pytest.approx(12.0)


ONE = '''\
[extern] int COUNT = 1;
uniform sampler2D maps[COUNT];
uniform vec2 at[COUNT];
uniform float scale[COUNT];
uniform float plain;
layout(std430) buffer Out { float result[]; };

[compute(1)]
void cs() {
    result[0] = texelFetch(maps[0], ivec2(0), 0).r * 255.0 + (at[0].x + at[0].y) * scale[0] + plain;
}
'''


@pytest.fixture
def one(make_shader_dir, build_manager):
    return build_manager(make_shader_dir({'one.tlang': ONE})).one.cs


@pytest.mark.parametrize('of_one', [lambda v: (v,), lambda v: [v], lambda v: v])
def test_an_array_of_one_takes_its_element_with_a_tuple_or_without(gl_ctx, one, out, of_one):
    one.dispatch(maps=of_one(texture(gl_ctx, 3)), at=of_one((1.0, 2.0)), scale=of_one(10.0),
                 plain=0.0, Out=out)
    assert value(out) == pytest.approx(33.0)
    one.dispatch(maps=of_one(texture(gl_ctx, 4)), at=of_one((1.0, 1.0)))
    assert value(out) == pytest.approx(24.0)


@pytest.mark.parametrize('of_one', [lambda v: (v,), lambda v: [v], lambda v: v])
def test_a_graph_takes_an_array_of_one(gl_ctx, one, out, of_one):
    graph = tlang.Graph(gl_ctx)
    graph.bind(maps=of_one(texture(gl_ctx, 3)), plain=0.0, Out=out)
    graph.dispatch(one, scale=of_one(10.0))
    for x in (1.0, 5.0):
        graph.launch(at=of_one((x, 2.0)))
        assert value(out) == pytest.approx(3.0 + 10.0 * (x + 2.0))


def test_only_an_array_takes_a_tuple_of_one(gl_ctx, one, shader, out):
    assert one.resource_declarations['maps'] == ('sampler', 'sampler2D[1]')
    assert one.resource_declarations['scale'] == ('uniform', 'float[1]')
    assert one.resource_declarations['plain'] == ('uniform', 'float')
    with pytest.raises(TlangError, match="can't set the float 'plain'"): one.bind(plain=(1.0,))
    with pytest.raises(TlangError, match=r'a sampler \(sampler2D\)'):
        shader.kernels['cs_tex'].bind(tex=(texture(gl_ctx, 1),))
    with pytest.raises(TlangError, match=r'sampler2D\[1\]'):
        one.bind(maps=(texture(gl_ctx, 1), texture(gl_ctx, 2)))


def test_invalidate_bindings_covers_textures(gl_ctx, shader, out):
    kernel = shader.kernels['cs_tex']
    kernel.dispatch(tex=texture(gl_ctx, 3), Out=out)
    texture(gl_ctx, 9).use(kernel.texture_units['tex'])
    tlang.invalidate_bindings(gl_ctx)
    kernel.dispatch()
    assert value(out) == pytest.approx(3.0)


def test_bind_takes_a_uniform_block(gl_ctx, shader, out):
    kernel = shader.kernels['cs_first']
    kernel.dispatch(First=gl_ctx.buffer(struct.pack('4f', 4, 0, 0, 0)), Out=out)
    assert value(out) == 4.0
    with pytest.raises(TlangError, match='uniform block'): kernel.bind(First=1.0)


def test_kernels_that_share_a_uniform_block_index_keep_their_own(gl_ctx, shader, out):
    first, second = shader.kernels['cs_first'], shader.kernels['cs_second']
    assert first.uniform_blocks['First'] == second.uniform_blocks['Second']
    first.bind(First=gl_ctx.buffer(struct.pack('4f', 4, 0, 0, 0)))
    second.bind(Second=gl_ctx.buffer(struct.pack('4f', 5, 0, 0, 0)))
    first.dispatch(Out=out)
    assert value(out) == 4.0
    second.dispatch(Out=out)
    assert value(out) == 5.0


def test_binding_one_uniform_block_does_not_vouch_for_the_other(gl_ctx, shader, out):
    both, first = shader.kernels['cs_both'], shader.kernels['cs_first']
    blocks = [gl_ctx.buffer(struct.pack('4f', n, 0, 0, 0)) for n in (1, 2, 10, 20)]
    both.bind(First=blocks[0], Second=blocks[1])
    first.bind(First=blocks[2])  # replaces one of them
    other = 'Second' if both.uniform_blocks['First'] == first.uniform_blocks['First'] else 'First'
    both.bind(**{other: blocks[3]})
    both.dispatch(Out=out)
    assert value(out) == 21.0 if other == 'Second' else 22.0


def test_a_buffer_that_fails_to_bind_fails_again(gl_ctx, shader):
    kernel = shader.kernels['cs_pair']
    pinned = tlang.PinnedBuffer(gl_ctx, 4)
    kernel.bind(pair=(1.0, 2.0), Out=(pinned, 0, 4))
    pinned.release()
    for _ in range(2):
        with pytest.raises(TlangError, match="'Out', which was released"): kernel.dispatch()


def test_a_failed_bind_does_not_leave_its_textures_to_others(gl_ctx, shader, out):
    one, many = shader.kernels['cs_tex'], shader.kernels['cs_many']
    assert one.texture_units['tex'] == many.texture_units['many'][0]
    one.dispatch(tex=texture(gl_ctx, 3), Out=out)
    textures = texture(gl_ctx, 9), texture(gl_ctx, 9)
    many.bind(many=textures, Out=out)
    textures[1].release()
    with pytest.raises(TlangError, match='was released'): many.dispatch()
    one.dispatch()
    assert value(out) == pytest.approx(3.0)


def test_indirect_dispatch_from_a_pinned_buffer(gl_ctx, shader, out):
    pinned = tlang.PinnedBuffer(gl_ctx, 12)
    pinned.write(struct.pack('3I', 1, 1, 1))
    shader.kernels['cs_pair'].dispatch_indirect(pinned, pair=(1.0, 2.0), Out=out)
    assert value(out) == 3.0


def test_bound_tells_what_is_bound(gl_ctx, shader, out):
    kernel, tex = shader.kernels['cs_tex'], texture(gl_ctx, 3)
    kernel.bind(tex=tex, Out=(out, 0, 8))
    held = kernel.bound.buffers['Out']
    assert (held.buffer, held.offset, held.size) == (out, 0, 8)
    assert kernel.bound.textures == {'tex': tex}

    kernel = shader.kernels['cs_pair']
    kernel.bind(pair=(1.0, 2.0))
    assert kernel.bound.uniforms == {'pair': (1.0, 2.0)}


def test_a_pipeline_binds_an_unchanged_texture_once(gl_ctx, shader, monkeypatch):
    pipeline, tex, uses = shader.pipelines['draw'], texture(gl_ctx, 3), []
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
