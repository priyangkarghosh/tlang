# -------------------------------------------------------------
# @file          test_one_name.py
# @description   A texture that a kernel reads and writes has one name, and may be a Double.
# -------------------------------------------------------------

import numpy as np
import pytest

from tlang import Double, Graph
from tlang.errors import TlangBindingError

pytestmark = pytest.mark.gl

SHADER = """
uniform sampler2D _field, _other;
uniform float _by = 1.0;

[compute(8, 8)]
void grow() { ivec2 q = ivec2(gl_GlobalInvocationID.xy); _field[q] = vec4(_field[q].r + _by); }

[compute(8, 8)]
void fill() { _field[ivec2(gl_GlobalInvocationID.xy)] = vec4(_by); }

[compute(8, 8)]
void copy() { ivec2 q = ivec2(gl_GlobalInvocationID.xy); _field[q] = _other[q]; }

[buffer] float out_[];
[compute(1)]
void read() { out_[0] = _field[ivec2(0)].r; }
"""


@pytest.fixture
def k(make_shader_dir, build_manager):
    return build_manager(make_shader_dir({'main.tlang': SHADER}), version='460 core').main


@pytest.fixture
def tex(gl_ctx):
    return lambda: gl_ctx.texture((8, 8), 1, data=bytes(256), dtype='f4')


def first(texture) -> float:
    return np.frombuffer(texture.read(), np.float32)[0]


def test_one_texture_is_read_and_written(k, tex):
    t = tex()
    for want in (1, 2, 3):
        k.grow.dispatch_for(8, 8, _field=t)
        assert first(t) == want


def test_a_double_is_read_from_last_and_written_to_now(k, tex):
    d = Double(tex)
    for want in (1, 2, 3):
        k.grow.dispatch_for(8, 8, _field=d)
        assert (first(d.now), first(d.last)) == (want, want - 1)
        d.swap()


def test_a_bound_double_may_swap(k, tex):
    d = Double(tex)
    k.grow.bind(_field=d)
    for want in (1, 2, 3):
        k.grow.dispatch_for(8, 8)
        assert first(d.now) == want
        d.swap()


def test_a_kernel_that_only_writes_takes_one(k, tex):
    d = Double(tex)
    k.fill.dispatch_for(8, 8, _field=d, _by=7)
    assert (first(d.now), first(d.last)) == (7, 0)


@pytest.mark.parametrize('kernel, name', [('copy', '_other'), ('read', '_field')])
def test_a_kernel_that_only_reads_is_told_which(k, tex, kernel, name):
    with pytest.raises(TlangBindingError, match=r'\.now or \.last'):
        getattr(k, kernel).bind(**{name: Double(tex)})


def test_a_double_in_a_graph(gl_ctx, k, tex):
    d, g, out = Double(tex), Graph(gl_ctx), gl_ctx.buffer(reserve=4)
    g.swap(d)
    g.dispatch_for(k.grow, 8, 8, _field=d)
    g.dispatch(k.read, _field=d.now, out_=out)
    for want in (1, 2, 3):
        g.launch()
        assert (first(d.now), first(d.last)) == (want, want - 1)
        assert np.frombuffer(out.read(), np.float32)[0] == want
    assert str(g).split() == ['0', 'grow', '1', 'read']


def test_a_double_over_the_passes_of_a_graph(gl_ctx, k, tex):
    d, g = Double(tex), Graph(gl_ctx)
    for _ in range(3):
        d.swap()
        g.dispatch_for(k.grow, 8, 8, _field=d)
    g.launch()
    assert first(d.now) == 3


def test_a_missing_one_is_named_as_in_the_shader(k):
    with pytest.raises(TlangBindingError, match='nothing bound for: _field'):
        k.grow.dispatch_for(8, 8)


def test_the_name_means_one_thing_to_every_kernel(k, build_manager, make_shader_dir):
    assert not build_manager(make_shader_dir({'m.tlang': SHADER}), version='460 core').name_conflicts
