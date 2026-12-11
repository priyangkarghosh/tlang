# -------------------------------------------------------------
# @file          test_unbound.py
# @description   Running without something that a kernel or pipeline uses is an error.
# -------------------------------------------------------------

import pytest

from tlang import Graph
from tlang.compiler.shader import _uniform_defaults
from tlang.errors import TlangBindingError

SRC = '''\
[buffer] float data[];

uniform float scale;
uniform float bias;
uniform float gain = 2.0;
uniform float zero = 0.0;
uniform float others;
uniform sampler2D _tex;
layout(std140) uniform Globals { float sun; };

[compute(1)]
void fill() { data[0] = scale * gain + bias + zero; }

[compute(1)]
void everything() { data[0] = others + texelFetch(_tex, ivec2(0), 0).x + sun; }
'''


@pytest.fixture
def shaders(build_manager, make_shader_dir):
    return build_manager(make_shader_dir({'m.tlang': SRC}))


@pytest.fixture
def out(gl_ctx):
    return gl_ctx.buffer(reserve=4)


def read(buffer):
    return memoryview(buffer.read()).cast('f')[0]


@pytest.mark.gl
def test_a_uniform_that_was_never_set_is_an_error(shaders, out):
    with pytest.raises(TlangBindingError, match='nothing bound for: bias, scale'):
        shaders.fill.dispatch(data=out)
    with pytest.raises(TlangBindingError, match='nothing bound for: bias '):
        shaders.fill.dispatch(scale=3.0)
    shaders.fill.dispatch(bias=1.0)
    assert read(out) == 7


@pytest.mark.gl
def test_all_that_is_missing_is_named_at_once(shaders):
    with pytest.raises(TlangBindingError, match='nothing bound for: Globals, _tex, data, others'):
        shaders.everything.dispatch()


@pytest.mark.gl
def test_it_can_be_allowed(shaders, out):
    shaders.fill.dispatch(data=out, scale=3.0, allow_unbound={'bias'})
    assert read(out) == 6
    with pytest.raises(TlangBindingError, match='nothing bound for: bias'): shaders.fill.dispatch()


@pytest.mark.gl
def test_a_graph_needs_every_uniform_too(shaders, out, gl_ctx):
    graph = Graph(gl_ctx)
    graph.bind(scale=3.0)
    graph.dispatch(shaders.fill, data=out)
    graph.launch(bias=1.0)
    assert read(out) == 7

    with pytest.raises(TlangBindingError, match="needs the uniform 'bias'"): graph.launch()
    graph.launch(bias=2.0)
    assert read(out) == 8


@pytest.mark.parametrize('src, names', [
    ('uniform float a = 1.0; uniform float b;', {'a'}),
    ('layout(location = 3) uniform float a;', set()),
    ('uniform layout(location = 3) float a = 1.0;', {'a'}),
    ('uniform float a[2] = float[](1.0, 2.0);', {'a'}),
    ('uniform vec2 a = vec2(0.0), b = vec2(1.0);', {'a', 'b'}),
    ('uniform Block { float a; }; float c = 1.0;', set()),
    ('uniform layout(rgba8) image2D a; int b = 1;', set()),
    ('// uniform float a = 1.0;\nuniform float a;', set()),
    ('uniform float a = 1.0; // uniform noise\nint b = 1;', {'a'}),
])
def test_a_default_is_found(src, names):
    assert _uniform_defaults(src) == names
