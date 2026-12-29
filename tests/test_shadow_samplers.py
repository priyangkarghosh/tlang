# -------------------------------------------------------------
# @file          test_shadow_samplers.py
# @description   A shadow sampler compares depths, and takes only textures that do.
# -------------------------------------------------------------

import numpy as np
import pytest

from tlang import Buffer, Graph, Texture
from tlang.errors import TlangBindingError, TlangError

pytestmark = pytest.mark.gl

SHADER = '''
uniform sampler2DShadow _shadow;
uniform sampler2DShadow _pair[2];
uniform sampler2D _plain;
uniform sampler2D _plains[2];
[buffer] float lit[];

[compute]
void compared() {
    lit[0] = texture(_shadow, vec3(0.5, 0.5, 0.25));
    lit[1] = texture(_shadow, vec3(0.5, 0.5, 0.5));
    lit[2] = texture(_shadow, vec3(0.5, 0.5, 0.75));
}

[compute]
void paired() { for (int i = 0; i < 2; ++i) lit[i] = texture(_pair[i], vec3(0.5)); }

[compute]
void read() { lit[0] = textureLod(_plain, vec2(0.5), 0.0).r; }

[compute]
void read_both() { for (int i = 0; i < 2; ++i) lit[i] = textureLod(_plains[i], vec2(0.5), 0.0).r; }

[program('cast', vertex='corner', fragment='nothing', shape='triangle_strip', depth='less')]
[vertex] void corner() { gl_Position = vec4(gl_VertexID & 1, gl_VertexID >> 1, 0, 0.5) * 2.0 - vec4(1, 1, 0, 0); }
[fragment] void nothing() {}
'''


@pytest.fixture
def shaders(build_manager, make_shader_dir):
    return build_manager(make_shader_dir({'main.tlang': SHADER}), version='460 core')


def deep(depth: float = 0.5, **kwargs) -> Texture:
    t = Texture((4, 4), 'depth', **kwargs)
    t.upload(np.full((4, 4), depth, np.float32))
    return t


def floats(b: Buffer) -> list[float]:
    return np.frombuffer(b.read(), np.float32).tolist()


@pytest.mark.parametrize('compare, says', [
    ('less', [1, 0]), ('less_equal', [1, 0]), ('greater', [0, 1]), ('greater_equal', [0, 1]),
])
@pytest.mark.parametrize('by_graph', [False, True])
def test_a_shadow_sampler_compares_depths(shaders, compare, says, by_graph):
    lit, shadow = Buffer(12), deep(compare=compare, linear=True)
    if by_graph:
        graph = Graph()
        graph.dispatch(shaders.compared, _shadow=shadow, lit=lit)
        graph.launch()
    else: shaders.compared.dispatch(_shadow=shadow, lit=lit)
    assert floats(lit)[::2] == says


def test_a_shadow_map_is_drawn_and_compared(shaders):
    lit, shadow = Buffer(12), Texture((4, 4), 'depth', compare='less_equal')
    shaders.cast.rasterize(4, to=shadow, clear=True)
    shaders.compared.dispatch(_shadow=shadow, lit=lit)
    assert floats(lit)[::2] == [1, 0]


def test_an_array_of_shadow_samplers_compares_each(shaders):
    lit = Buffer(8)
    pair = deep(0.75, compare='less'), deep(0.25, compare='less')
    shaders.paired.dispatch(_pair=pair, lit=lit)
    assert floats(lit) == [1, 0]


def refused(kernel, says, **bindings):
    lit = Buffer(8)
    with pytest.raises(TlangBindingError, match=says): kernel.bind(lit=lit, **bindings)
    graph = Graph()
    with pytest.raises(TlangBindingError, match=says):
        graph.dispatch(kernel, lit=lit, **bindings)
        graph.launch()


@pytest.mark.parametrize('make', [
    lambda ctx: Texture((4, 4), 'r32f'), lambda ctx: Texture((4, 4), 'rgba8'), lambda ctx: deep(),
    lambda ctx: ctx.texture((4, 4), 1, dtype='f4'), lambda ctx: ctx.texture3d((4, 4, 1), 1),
])
def test_a_shadow_sampler_refuses_what_doesnt_compare(gl_ctx, shaders, make):
    says = r"a sampler2DShadow.*: give it a Texture\(size, 'depth', compare='less_equal'\)"
    refused(shaders.compared, says, _shadow=make(gl_ctx))
    refused(shaders.paired, says, _pair=(deep(compare='less'), make(gl_ctx)))


def test_a_shadow_sampler_takes_a_moderngl_depth_texture_that_compares(gl_ctx, shaders):
    shadow, lit = gl_ctx.depth_texture((4, 4), np.full(16, 0.5, np.float32).tobytes()), Buffer(12)
    shaders.compared.dispatch(_shadow=shadow, lit=lit)
    assert floats(lit)[::2] == [1, 0]
    plain = gl_ctx.depth_texture((4, 4))
    plain.compare_func = ''
    refused(shaders.compared, 'give it a Texture', _shadow=plain)


def test_a_shadow_sampler_takes_an_external_texture_that_compares(gl_ctx, shaders):
    owner, lit = deep(compare='less_equal'), Buffer(12)
    shadow = gl_ctx.external_texture(owner.glo, (4, 4), 1, 0, 'f4')
    shaders.compared.dispatch(_shadow=shadow, lit=lit)
    assert floats(lit)[::2] == [1, 0]


def test_a_plain_sampler_reads_depths_and_refuses_what_compares(shaders):
    lit = Buffer(8)
    shaders.read.dispatch(_plain=deep(), lit=lit)
    assert floats(lit)[0] == pytest.approx(0.5)
    shaders.read_both.dispatch(_plains=(deep(), deep(0.25)), lit=lit)
    assert floats(lit) == pytest.approx([0.5, 0.25])

    compared = deep(compare='less')
    refused(shaders.read, 'only a shadow sampler takes', _plain=compared)
    refused(shaders.read_both, 'only a shadow sampler takes', _plains=(deep(), compared))


@pytest.mark.parametrize('format, compare', [
    ('depth', '<='), ('depth', 'off'), ('r32f', 'less'), ('depth', ['less']),
])
def test_only_depths_compare_and_in_known_ways(gl_ctx, format, compare):
    with pytest.raises(TlangError, match="only a 'depth' one compares, by 'less'"):
        Texture((4, 4), format, compare=compare)
