# -------------------------------------------------------------
# @file          test_gl_graph.py
# @description   Graph: the order it finds, and that a launch does what dispatching in turn does.
# -------------------------------------------------------------

import ctypes
import random

import numpy as np
import pytest
from OpenGL import GL

from tlang import Double, Graph, ShaderManager, Texture, alias
from tlang.errors import TlangBindingError, TlangError
from tlang.runtime.graph import _swapped_in
from tlang.runtime.graph_ops import gl_function, replayed
from tlang.runtime.graph_passes import _reports_all

pytestmark = pytest.mark.gl

N = 64

SHADERS = {'main.tlang': """
[buffer] uint src[];
[buffer] uint dst[];
[buffer] uint other[];
uniform int amount, step;

struct Args { uvec4 a; uvec4 b; uint tail[]; };
[buffer] Args args;

layout(r32ui) uniform writeonly uimage2D _out;
layout(r32ui) uniform uimage2D _io;
uniform usampler2D _tex;

// dst = 3 src + amount. not commutative with itself, so the order shows
[compute(64)]
void mix3() { uint i = gl_GlobalInvocationID.x; dst[i] = src[i] * 3u + uint(amount); }

[compute(64)]
void bump() { uint i = gl_GlobalInvocationID.x; dst[i] = dst[i] * 5u + uint(amount); }

// a local of the buffer's name: dead code as far as the block goes, though the text mentions it
[compute(64)]
void shadowed() { uint i = gl_GlobalInvocationID.x; uint other = i, e = 2u; other += e; dst[i] = other; }

#define PUT(b, i, v) b[i] = v
[compute(64)]
void put() { uint i = gl_GlobalInvocationID.x; PUT(dst, i, 7u); }

[compute(1)]
void args_a() { args.a = uvec4(1u, 1u, 1u, 0u); }

[compute(1)]
void args_b() { args.b = uvec4(1u, 1u, 1u, 0u); }

[compute(8, 8)]
void store() { ivec2 p = ivec2(gl_GlobalInvocationID.xy); imageStore(_out, p, uvec4(uint(amount) + uint(p.x))); }

[compute(8, 8)]
void sampled() { ivec2 p = ivec2(gl_GlobalInvocationID.xy); dst[p.y * 8 + p.x] = texelFetch(_tex, p, 0).x; }

uniform sampler2D _rgb;

[compute(1)]
void readMip() {
    vec3 c = textureLod(_rgb, vec2(0.5), 1.0).rgb;
    dst[0] = uint(c.r * 256.0);
    dst[1] = uint(c.g * 256.0);
    dst[2] = uint(c.b * 256.0);
}

uniform usampler2D maps[2];

[compute(8, 8)]
void mapped() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    dst[p.y * 8 + p.x] = texelFetch(maps[0], p, 0).x * 100u + texelFetch(maps[1], p, 0).x;
}

[compute(8, 8)]
void down() { ivec2 p = ivec2(gl_GlobalInvocationID.xy); imageStore(_out, p, texelFetch(_tex, p * 2, step - 1)); }
"""}


@pytest.fixture
def k(make_shader_dir, build_manager):
    sm = build_manager(make_shader_dir(SHADERS), version='450 core')
    return sm.main


@pytest.fixture
def buf(gl_ctx):
    return lambda fill=0: gl_ctx.buffer(np.full(N, fill, np.uint32).tobytes())


@pytest.fixture
def tex(gl_ctx):
    def make(size=(8, 8)):
        t = gl_ctx.texture(size, 1, dtype='u4')
        t.filter = (gl_ctx.NEAREST, gl_ctx.NEAREST) if hasattr(gl_ctx, 'NEAREST') else (0x2600, 0x2600)
        return t
    return make


@pytest.fixture
def view(gl_ctx):
    def make(first=0, levels=4):
        # a texture, and a view of some of its levels
        t, v = GL.GLuint(), GL.GLuint()
        GL.glCreateTextures(GL.GL_TEXTURE_2D, 1, t)
        GL.glTextureStorage2D(t.value, 4, GL.GL_R32UI, 64, 64)
        GL.glGenTextures(1, v)
        GL.glTextureView(v.value, GL.GL_TEXTURE_2D, t.value, GL.GL_R32UI, first, levels, 0, 1)
        sizes = (64, 64), (64 >> first, 64 >> first)
        t, v = (gl_ctx.external_texture(g.value, s, 1, 0, 'u4') for g, s in zip((t, v), sizes))
        for x in (t, v): x.filter = 0x2600, 0x2600
        return t, v
    return make


def double(now, last) -> Double:
    return Double(iter([now, last]).__next__)


def held(b) -> list[int]:
    return np.frombuffer(b.read(), np.uint32).tolist()


def epochs(g: Graph) -> list[list[str]]:
    g._order()
    return [[p.name for p in passes] for passes in g._epochs]


def test_nothing_runs_until_a_launch(gl_ctx, k, buf):
    a, b, g = buf(2), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    assert held(b) == [0] * N
    g.launch()
    assert held(b) == [7] * N


def test_passes_run_in_the_order_they_were_added(gl_ctx, k, buf):
    a, b, c, g = buf(1), buf(), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)  # 4
    g.dispatch_for(k.bump, N, dst=b, amount=2)         # 22
    g.dispatch_for(k.mix3, N, src=b, dst=c, amount=3)  # 69
    g.launch()
    assert held(c) == [69] * N
    g.launch()
    assert held(c) == [69] * N


def test_a_kernel_keeps_each_passs_uniforms_every_launch(gl_ctx, k, buf):
    a, b, c, g = buf(1), buf(), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=10)
    g.dispatch_for(k.mix3, N, src=a, dst=c, amount=20)
    for _ in range(3):
        g.launch()
        assert (held(b)[0], held(c)[0]) == (13, 23)


def test_launch_values_replace_the_passes(gl_ctx, k, buf):
    a, b, c, g = buf(1), buf(), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.dispatch_for(k.bump, N, dst=c, amount=1)
    for amount in (5, 5, 9):
        c.write(np.zeros(N, np.uint32).tobytes())
        g.launch(amount=amount)
        assert (held(b)[0], held(c)[0]) == (3 + amount, amount)


@pytest.mark.parametrize('make', [list, lambda v: np.array(v, np.float32)])
def test_bind_sees_a_value_changed_in_place(gl_ctx, make_shader_dir, build_manager, buf, make):
    sm = build_manager(make_shader_dir({'c.tlang': """
[buffer] uint dst[];
uniform vec2 at;
[compute(1)]
void put() { dst[0] = uint(at.x); }
"""}), version='450 core')
    b, g, at = buf(), Graph(gl_ctx), make([1.0, 0.0])
    g.dispatch(sm.c.put, dst=b)
    for x in (1, 5, 6):
        at[0] = x
        g.bind(at=at)
        g.launch()
        assert held(b)[0] == x

    # the same again changes nothing
    plans = g._plans
    g.bind(at=at)
    assert g._plans is plans


def test_a_launch_sees_a_list_in_a_tuple_changed_in_place(gl_ctx, make_shader_dir, build_manager, buf):
    sm = build_manager(make_shader_dir({'c.tlang': """
[buffer] uint dst[];
uniform vec2 at[2];
[compute(1)]
void put() { dst[0] = uint(at[0].x + at[1].y); }
"""}), version='450 core')
    b, g, at = buf(), Graph(gl_ctx), ([1.0, 0.0], [0.0, 1.0])
    g.dispatch(sm.c.put, dst=b)
    for x in (1, 5, 6):
        at[0][0] = x
        g.launch(at=at)
        assert held(b)[0] == x + 1


@pytest.mark.parametrize('make', [list, lambda v: np.array(v, np.float32)])
def test_a_launch_sees_a_value_changed_in_place(gl_ctx, make_shader_dir, build_manager, buf, make):
    sm = build_manager(make_shader_dir({'c.tlang': """
[buffer] uint dst[];
uniform vec2 at;
[compute(1)]
void put() { dst[0] = uint(at.x); }
"""}), version='450 core')
    b, g, at = buf(), Graph(gl_ctx), make([1.0, 0.0])
    g.dispatch(sm.c.put, dst=b)
    for x in (1, 5, 6):
        at[0] = x
        g.launch(at=at)
        assert held(b)[0] == x


def test_a_launch_undoes_what_was_set_outside(gl_ctx, k, buf):
    a, b, c, g = buf(1), buf(), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.launch()
    k.mix3.dispatch_for(N, src=a, dst=c, amount=50)
    g.launch()
    assert (held(b)[0], held(c)[0]) == (4, 53)


def test_a_dispatch_after_a_launch_binds_its_own(gl_ctx, k, buf):
    a, b, c, g = buf(1), buf(), buf(9), Graph(gl_ctx)
    k.bump.bind(dst=c, amount=0)
    k.bump.dispatch_for(N)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.launch()
    k.bump.dispatch_for(N)
    assert (held(b)[0], held(c)[0]) == (4, 225)


def test_graphs_that_share_a_kernel(gl_ctx, k, buf):
    a, b, c, g, h = buf(1), buf(), buf(), Graph(gl_ctx), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=b)
    h.dispatch_for(k.mix3, N, src=a, dst=c)
    for _ in range(2):
        g.launch(amount=1)
        h.launch(amount=2)
        assert (held(b)[0], held(c)[0]) == (4, 5)


def test_indirect(gl_ctx, k, buf):
    a, b, args, g = buf(1), buf(), buf(), Graph(gl_ctx)
    g.dispatch(k.args_b, args=args)
    g.dispatch_indirect(k.mix3, args, 16, src=a, dst=b, amount=1)
    g.launch()
    assert held(b) == [4] * N


def test_textures(gl_ctx, k, buf, tex):
    t, b, g = tex(), buf(), Graph(gl_ctx)
    g.dispatch_for(k.store, 8, 8, _out=t, amount=7)
    g.dispatch_for(k.sampled, 8, 8, _tex=t, dst=b)
    g.launch()
    assert held(b)[:8] == list(range(7, 15))


@pytest.mark.parametrize('swapped', [False, True])
def test_a_sampler_array(gl_ctx, k, buf, tex, swapped):
    s, t, b, g = tex(), tex(), buf(), Graph(gl_ctx)
    g.dispatch_for(k.store, 8, 8, _out=s, amount=1)
    g.dispatch_for(k.store, 8, 8, _out=t, amount=2)
    g.dispatch_for(k.mapped, 8, 8, maps=(t, s) if swapped else [s, t], dst=b)
    assert epochs(g) == [['store', 'store'], ['mapped']]
    g.launch()
    assert held(b)[0] == (201 if swapped else 102)


def test_a_unit_between_a_kernels_keeps_its_texture(gl_ctx, make_shader_dir, build_manager, buf, tex):
    sm = build_manager(make_shader_dir({'c.tlang': """
[buffer] uint dst[];
layout(binding = 0) uniform usampler2D a;
layout(binding = 1) uniform usampler2D b;
layout(binding = 3) uniform usampler2D c;
layout(binding = 4) uniform usampler2D d;
layout(binding = 5) uniform usampler2D e;
[compute(1)]
void put() { ivec2 p = ivec2(0); dst[0] = texelFetch(a, p, 0).x + texelFetch(b, p, 0).x + texelFetch(c, p, 0).x
             + texelFetch(d, p, 0).x + texelFetch(e, p, 0).x; }
"""}), version='450 core')
    mine, g = tex(), Graph(gl_ctx)
    g.dispatch(sm.c.put, dst=buf(), a=tex(), b=tex(), c=tex(), d=tex(), e=tex())
    mine.use(2)
    g.launch()
    GL.glActiveTexture(GL.GL_TEXTURE2)
    assert GL.glGetIntegerv(GL.GL_TEXTURE_BINDING_2D) == mine.glo
    textures = [args for _, ops in g._plans[0] for fn, args in ops if fn is gl_function('glBindTextures')]
    assert [args[:2] for args in textures] == [(3, 3)]  # the rest in one go


def test_swap_takes_turns(gl_ctx, k, buf):
    d, g = double(buf(1), buf(0)), Graph(gl_ctx)
    g.swap(d)
    g.dispatch_for(k.mix3, N, src=d.last, dst=d.now, amount=1)
    for want in (4, 13, 40, 121):
        g.launch()
        assert held(d.now)[0] == want


def test_bindings_are_this_launchs(gl_ctx, k, buf):
    a, b, g, seen = buf(1), buf(0), Graph(gl_ctx), []
    d = double(a, b)
    g.bind(src=d.last, dst=d.now)
    g.swap(d)
    g.dispatch_for(k.mix3, N)
    g.call(lambda: seen.append(g.bindings))
    for amount in (1, 2): g.launch(amount=amount)
    assert seen == [dict(src=a, dst=b, amount=1), dict(src=b, dst=a, amount=2)]


def test_bindings_swap_what_is_inside_a_tuple(gl_ctx, k, buf, tex):
    a, b, s, t, g, seen = buf(1), buf(0), tex(), tex(), Graph(gl_ctx), []
    d = double((a, s), (b, t))
    g.bind(src=(b, 0, 256), dst=a, maps=[t, s], amount=1)
    g.swap(d)
    g.dispatch_for(k.mix3, N)
    g.call(lambda: seen.append(g.bindings))
    for _ in range(2): g.launch()
    assert seen[0] == dict(src=(a, 0, 256), dst=b, maps=[s, t], amount=1)
    assert seen[1] == dict(src=(b, 0, 256), dst=a, maps=[t, s], amount=1)
    assert d.now == (a, s)


def test_clear_keeps_whose_turn_it_is(gl_ctx, k, buf):
    d, g = double(buf(1), buf(0)), Graph(gl_ctx)
    for want in (4, 13, 40, 121):
        g.clear()
        g.swap(d)
        g.dispatch_for(k.mix3, N, src=d.last, dst=d.now, amount=1)
        g.launch()
        assert held(d.now)[0] == want


def test_doubles_out_of_step_are_refused(gl_ctx, k, buf):
    d, e, g = double(buf(1), buf(0)), double(buf(), buf()), Graph(gl_ctx)
    g.swap(d)
    g.swap(e)
    g.dispatch_for(k.mix3, N, src=d.last, dst=d.now, amount=1)
    g.launch()
    e.swap()
    with pytest.raises(TlangError, match='swapped or filled'): g.launch()
    e.swap()
    g.launch()
    assert held(d.now)[0] == 13


def test_call_runs_in_its_place_and_may_dispatch(gl_ctx, k, buf):
    a, b, c, g, seen = buf(1), buf(), buf(), Graph(gl_ctx), []

    def middle():
        seen.append(held(b)[0])
        k.bump.dispatch_for(N, dst=b, amount=1)

    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.call(middle, reads=[b], writes=[b])
    g.dispatch_for(k.mix3, N, src=b, dst=c, amount=0)
    g.launch()
    g.launch()
    assert seen == [4, 4] and held(c)[0] == 63


def test_a_call_that_dispatches_binds_its_own(gl_ctx, k, buf):
    a, b, c, g = buf(1), buf(), buf(), Graph(gl_ctx)
    tally = lambda: k.bump.dispatch_for(N, dst=c, amount=1)  # 1, 6, 31, 156
    tally()
    g.call(tally)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.call(tally)
    for want in (31, 156 * 5 + 1):
        g.launch()
        assert (held(b)[0], held(c)[0]) == (4, want)


def test_a_call_that_samples_binds_its_own(gl_ctx, k, buf, tex):
    s, t, b, c, g = tex(), tex(), buf(), buf(), Graph(gl_ctx)
    for texture, value in ((s, 3), (t, 8)): texture.write(np.full(64, value, np.uint32).tobytes())
    look = lambda: k.sampled.dispatch_for(8, 8, _tex=s, dst=c)
    g.call(look)
    g.dispatch_for(k.mapped, 8, 8, maps=(t, t), dst=b)
    g.call(look)
    g.launch()
    assert (held(b)[0], held(c)[0]) == (808, 3)


@pytest.mark.parametrize('inside', [2, 7])
@pytest.mark.parametrize('each_launch', [False, True])
def test_a_call_and_the_graph_set_a_kernels_uniforms_apart(gl_ctx, k, buf, inside, each_launch):
    a, b, c, d, g = buf(), buf(), buf(), buf(), Graph(gl_ctx)
    given = [{}, {}] if each_launch else [dict(amount=1), dict(amount=2)]
    g.dispatch_for(k.mix3, N, src=a, dst=b, **given[0])
    g.call(lambda: k.mix3.dispatch_for(N, src=a, dst=d, amount=inside))
    g.dispatch_for(k.mix3, N, src=a, dst=c, **given[1])
    for _ in range(3):
        g.launch(**(dict(amount=4) if each_launch else {}))
        assert (held(b)[0], held(d)[0], held(c)[0]) == ((4, inside, 4) if each_launch else (1, inside, 2))


@pytest.mark.parametrize('run', ['launch', 'profile'])
def test_a_call_that_failed_leaves_the_uniforms_in_step(gl_ctx, k, buf, run):
    a, b, c, d, g, fail = buf(), buf(), buf(), buf(), Graph(gl_ctx), [True]
    g.dispatch_for(k.mix3, N, src=a, dst=d, amount=2)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.call(lambda: 1 / (not fail[0]))
    g.dispatch_for(k.mix3, N, src=a, dst=c, amount=2)
    with pytest.raises(ZeroDivisionError): getattr(g, run)()
    assert held(b)[0] == 1
    if run == 'launch':
        k.mix3.dispatch_for(N, src=a, dst=d, amount=2)
        assert held(d)[0] == 2
    fail[0] = False
    g.launch()
    assert (held(d)[0], held(b)[0], held(c)[0]) == (2, 1, 2)


def test_profile_runs_it_and_names_every_pass(gl_ctx, k, buf):
    a, b, c, g = buf(1), buf(), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.dispatch_for(k.mix3, N, src=b, dst=c, amount=1)
    assert [name for name, _ in g.profile()] == ['mix3', 'mix3'] and held(c)[0] == 13


def test_launch_refuses_a_resource(gl_ctx, k, buf):
    a, b, g = buf(1), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    with pytest.raises(TlangBindingError, match="'src'"): g.launch(src=b)


def test_a_launch_that_was_refused_is_refused_again(gl_ctx, k, buf):
    a, b, g = buf(1), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.dispatch_for(k.mix3, N, src=a, dst=buf())
    g.launch(amount=5)
    for _ in range(2):
        with pytest.raises(TlangBindingError, match="'src'"): g.launch(src=b)
    for _ in range(2):
        with pytest.raises(TlangBindingError, match="'amount'"): g.launch()
    g.launch(amount=6)
    assert held(b)[0] == 9


def test_a_launch_value_that_doesnt_fit_is_refused_again(gl_ctx, k, buf):
    a, b, g = buf(1), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=b)
    g.launch(amount=1)
    for _ in range(2):
        with pytest.raises(Exception): g.launch(amount=(1, 2))
    g.launch(amount=1)
    assert held(b) == [4] * N


def test_a_graph_is_built_though_an_error_is_pending(gl_ctx, k, buf, tex):
    g = Graph(gl_ctx)
    g.dispatch_for(k.store, 8, 8, _out=tex(), amount=1)
    gl_ctx.enable_direct(0x1234)
    g.launch()


def test_launch_refuses_an_empty_graph(gl_ctx):
    with pytest.raises(TlangError): Graph(gl_ctx).launch()


def test_bindings_reach_every_pass_and_a_pass_s_own_come_first(gl_ctx, k, buf):
    a, b, c, g = buf(1), buf(), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, dst=b)
    g.bind(src=a, dst=c, amount=1, of_no_kernel=3)
    g.dispatch_for(k.mix3, N, amount=2)
    g.launch()
    assert (held(b)[0], held(c)[0]) == (4, 5)


def test_binding_another_resource_takes_its_place(gl_ctx, k, buf):
    a, b, c, g = buf(1), buf(), buf(), Graph(gl_ctx)
    g.bind(dst=b)
    g.dispatch_for(k.mix3, N, src=a, amount=1)
    g.launch()
    b.release()
    g.bind(dst=c)
    g.launch()
    assert held(c)[0] == 4


def test_a_buffer_resized_in_place_is_bound_whole(gl_ctx, k, buf):
    a, b, g = gl_ctx.buffer(np.full(2 * N, 1, np.uint32).tobytes()), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, 2 * N, src=a, dst=b, amount=1)
    g.launch()
    b.orphan(8 * N)
    g.launch()
    assert held(b) == [4] * 2 * N


def test_binding_the_same_again_costs_nothing(gl_ctx, k, buf):
    a, b, g = buf(1), buf(), Graph(gl_ctx)
    g.bind(src=a, amount=1)
    g.dispatch_for(k.mix3, N, dst=b)
    g.launch()
    plans = g._plans
    g.bind(src=a, amount=1)
    assert g._plans is plans


def test_a_pass_may_be_added_after_a_launch(gl_ctx, k, buf):
    a, b, g = buf(1), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.launch()
    g.dispatch_for(k.bump, N, dst=b, amount=1)
    g.launch()
    assert held(b)[0] == 21


def test_a_buffer_source_fills_in(gl_ctx, k, buf):
    a, b, g = buf(1), buf(), Graph(gl_ctx)
    k.mix3.buffer_source = {'src': a, 'dst': a}
    g.dispatch_for(k.mix3, N, dst=b, amount=1)
    g.launch()
    assert held(b)[0] == 4


def test_what_a_kernel_was_bound_to_before_is_no_part_of_it(gl_ctx, k, buf):
    k.mix3.bind(src=buf(), dst=buf(), amount=1)
    g = Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=buf())
    with pytest.raises(TlangBindingError, match="'mix3' needs the buffer block 'dst'"): g.launch()


def test_a_graph_refuses_the_wrong_kind(gl_ctx, k, buf, tex):
    g = Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=buf(), dst=tex(), amount=1)
    with pytest.raises(TlangBindingError, match="'dst'"): g.launch()


def test_a_graph_refuses_a_uniform_only_some_passes_give(gl_ctx, k, buf):
    a, b, c, g = buf(1), buf(), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.dispatch_for(k.mix3, N, src=a, dst=c)
    with pytest.raises(TlangBindingError, match="'amount'"): g.launch()
    g.launch(amount=2)
    assert (held(b)[0], held(c)[0]) == (5, 5)


@pytest.mark.parametrize('what', ['buffer', 'texture', 'indirect', 'swapped'])
def test_launch_refuses_what_was_released(gl_ctx, k, buf, tex, what):
    a, t, args, other, g = buf(1), tex(), buf(), buf(), Graph(gl_ctx)
    g.dispatch(k.args_a, args=buf())
    g.dispatch_indirect(k.mix3, args, 0, src=a, dst=buf(), amount=1)
    g.swap(double(a, other))
    g.dispatch_for(k.store, 8, 8, _out=t, amount=1)
    g.dispatch_for(k.mix3, N, src=a, dst=buf(), amount=1)
    g.launch()
    dict(buffer=a, texture=t, indirect=args, swapped=other)[what].release()
    with pytest.raises(TlangBindingError, match='released'): g.launch()


def test_a_graph_refuses_a_size_by_name(gl_ctx, k, buf):
    # a kernel's dispatch_indirect takes offset=
    with pytest.raises(TlangError, match='offset'):
        Graph(gl_ctx).dispatch_indirect(k.mix3, buf(), offset=16, src=buf(), dst=buf(), amount=1)


def test_a_uniform_may_have_a_dispatch_arguments_name(gl_ctx, make_shader_dir, build_manager, buf):
    sm = build_manager(make_shader_dir({'c.tlang': """
[buffer] uint dst[];
uniform int offset;
[compute(1)]
void put() { dst[0] = uint(offset); }
"""}), version='450 core')
    b, g = buf(), Graph(gl_ctx)
    g.dispatch(sm.c.put, dst=b, offset=3)
    g.launch()
    assert held(b)[0] == 3


@pytest.mark.parametrize('option', ['barrier', 'allow_unbound'])
def test_a_graph_refuses_a_kernels_options(gl_ctx, k, buf, option):
    with pytest.raises(TlangError, match=option):
        Graph(gl_ctx).dispatch_for(k.mix3, N, src=buf(), dst=buf(), amount=1, **{option: 1})


def test_a_dispatch_after_a_call_that_failed_binds_its_own(gl_ctx, k, buf):
    a, b, c, g = buf(1), buf(), buf(9), Graph(gl_ctx)
    k.bump.bind(dst=c, amount=0)
    k.bump.dispatch_for(N)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.call(lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError): g.launch()
    k.bump.dispatch_for(N)
    assert (held(b)[0], held(c)[0]) == (4, 225)


def test_printf(gl_ctx, make_shader_dir):
    shaders = make_shader_dir({'p.tlang': """
uniform int amount;
[compute(1)]
void say() { printf("amount %d", amount); }
"""})
    sm = ShaderManager(ctx=gl_ctx, version='450 core', dir=str(shaders), debug=True)
    g = Graph(gl_ctx)
    g.dispatch(sm.p.say)
    for amount in (3, 4): g.launch(amount=amount)
    gl_ctx.finish()
    said = '\n'.join(map(str, sm.stdout.drain()))
    assert 'amount 3' in said and 'amount 4' in said


def test_passes_that_share_nothing_overlap(gl_ctx, k, buf):
    a, b, c, g = buf(), buf(), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.dispatch_for(k.mix3, N, src=a, dst=c, amount=1)  # reads what the first reads
    assert len(epochs(g)) == 1


@pytest.mark.parametrize('second', ['read', 'write', 'overwrite what it read'])
def test_passes_that_conflict_do_not(gl_ctx, k, buf, second):
    a, b, c, g = buf(), buf(), buf(), Graph(gl_ctx)
    src, dst = {'read': (b, c), 'write': (c, b), 'overwrite what it read': (c, a)}[second]
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.dispatch_for(k.mix3, N, src=src, dst=dst, amount=1)
    assert len(epochs(g)) == 2


def test_a_write_through_a_macro_conflicts(gl_ctx, k, buf):
    a, b, g = buf(), buf(), Graph(gl_ctx)
    g.dispatch_for(k.put, N, dst=a)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    assert epochs(g) == [['put'], ['mix3']]


@pytest.fixture
def exact(gl_ctx):
    if not _reports_all(gl_ctx): pytest.skip("the driver doesn't say which parts of a buffer are used")


def test_a_member_the_scan_misses_counts_as_written(gl_ctx, make_shader_dir, build_manager, buf):
    sm = build_manager(make_shader_dir({'c.tlang': """
layout(std430) buffer Padded { uint head; layout(offset = 64) uint items[16]; } padded;
[buffer] uint dst[];
[compute(1)]
void put() { padded.items[0] = 1u; }
[compute(1)]
void get() { dst[0] = padded.items[0]; }
"""}), version='450 core')
    a, g = buf(), Graph(gl_ctx)
    g.dispatch(sm.c.put, Padded=a)
    g.dispatch(sm.c.get, Padded=a, dst=buf())
    assert epochs(g) == [['put'], ['get']]


def test_members_of_a_buffer_are_apart(exact, gl_ctx, k, buf):
    a, b, args, g = buf(), buf(), buf(), Graph(gl_ctx)
    g.dispatch(k.args_a, args=args)
    g.dispatch(k.args_b, args=args)
    g.dispatch_indirect(k.mix3, args, 16, src=a, dst=b, amount=1)  # args.b
    assert epochs(g) == [['args_a', 'args_b'], ['mix3']]


def test_ranges_of_a_buffer_are_apart(gl_ctx, k, buf):
    a, b, g = buf(), gl_ctx.buffer(reserve=1024), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=(b, 0, 256), amount=1)
    g.dispatch_for(k.mix3, N, src=a, dst=(b, 256, 256), amount=2)
    assert len(epochs(g)) == 1


def test_levels_of_a_texture_are_apart_but_sampling_takes_all(gl_ctx, k, tex):
    t, g = tex(), Graph(gl_ctx)
    t.build_mipmaps(max_level=2)
    out = lambda level: (t, False, True, level, 0)
    g.dispatch_for(k.store, 8, 8, _out=out(0), amount=1)
    g.dispatch_for(k.store, 4, 4, _out=out(1), amount=1)
    g.dispatch_for(k.down, 2, 2, _out=out(2), _tex=t, step=2)
    assert epochs(g) == [['store', 'store'], ['down']]


@pytest.mark.parametrize('raw', [False, True])
def test_a_graph_samples_the_level_written_through_another_format(gl_ctx, k, buf, raw):
    t = Texture((16, 16), 'r32ui', levels=2)
    rgb = t.view('rgb9_e5', linear=True)
    b, g = buf(), Graph(gl_ctx)
    # exponent 16 gives units of 1/256. the store adds x to red
    bits = (16 << 27) | (32 << 18) | (64 << 9) | 128
    g.dispatch_for(k.store, 8, 8, _out=t.level(1), amount=bits - 2**32)
    g.dispatch(k.readMip, 1, _rgb=rgb.gl if raw else rgb, dst=b)
    assert len(epochs(g)) == 2
    g.launch()
    assert held(b)[:3] == [131, 64, 32]
    assert not any(t.read())
    t.release()


def test_a_view_is_the_texture_it_shows(gl_ctx, k, buf, view):
    (t, v), b, g = view(), buf(), Graph(gl_ctx)

    def order():
        g.clear()
        g.dispatch_for(k.store, 8, 8, _out=t, amount=1)
        g.dispatch_for(k.sampled, 8, 8, _tex=v, dst=b)
        return len(epochs(g))

    assert order() == 1
    alias(t, v)
    assert order() == 2


def test_a_views_levels_are_counted_from_its_first(gl_ctx, k, view):
    (t, v), g = view(first=2, levels=2), Graph(gl_ctx)
    alias(t, v)

    def order(level):
        g.clear()
        g.dispatch_for(k.store, 8, 8, _out=v, amount=1)
        g.dispatch_for(k.store, 8, 8, _out=(t, False, True, level, 0), amount=1)
        return len(epochs(g))

    assert [order(level) for level in range(4)] == [1, 1, 2, 1]


def test_a_texture_given_a_deleted_views_name_is_no_view(gl_ctx, k, buf, tex, view):
    (t, v), b, g = view(), buf(), Graph(gl_ctx)
    alias(t, v)
    GL.glDeleteTextures([v.glo])
    new = tex()
    assert new.glo == v.glo
    g.dispatch_for(k.store, 8, 8, _out=t, amount=1)
    g.dispatch_for(k.sampled, 8, 8, _tex=new, dst=b)
    assert len(epochs(g)) == 1


@pytest.mark.parametrize('both', [False, True])
def test_a_swap_that_leaves_a_view_behind(gl_ctx, k, buf, view, both):
    (s, s_view), (t, t_view), b, g = view(), view(), buf(), Graph(gl_ctx)
    alias(s, s_view)
    alias(t, t_view)
    g.swap(double(s, t))
    if both: g.swap(double(s_view, t_view))
    # writes s every other launch
    g.dispatch_for(k.store, 8, 8, _out=t, amount=1)
    g.dispatch_for(k.sampled, 8, 8, _tex=s_view, dst=b)
    assert len(epochs(g)) == (1 if both else 2)


@pytest.mark.parametrize('both', [False, True])
def test_a_swap_that_leaves_a_framebuffer_behind(gl_ctx, k, buf, both):
    s, t = gl_ctx.texture((8, 8), 1, dtype='u4'), gl_ctx.texture((8, 8), 1, dtype='u4')
    b, g, fbo_s, fbo_t = buf(), Graph(gl_ctx), gl_ctx.framebuffer([s]), gl_ctx.framebuffer([t])
    g.swap(double(s, t))
    if both: g.swap(double(fbo_s, fbo_t))
    # draws into s every launch, or every other
    g.dispatch_for(k.sampled, 8, 8, _tex=t, dst=b)
    g.call(lambda: None, reads=[], writes=[fbo_s])
    assert len(epochs(g)) == (1 if both else 2)


def test_a_block_whose_name_a_local_takes_is_not_used(exact, gl_ctx, k, buf):
    # the text mentions `other` and assigns it, but the kernel never touches the buffer
    a, b, c, d, g = buf(), buf(), buf(), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=c, amount=1)
    g.dispatch_for(k.shadowed, N, other=c, dst=d)
    assert len(epochs(g)) == 1


def test_disjoint_passes_overlap_among_themselves_only(gl_ctx, k, buf):
    a, b, c, g = buf(), buf(), buf(), Graph(gl_ctx)
    with g.disjoint():
        g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
        g.dispatch_for(k.bump, N, dst=b, amount=1)
    with g.disjoint():
        g.dispatch_for(k.bump, N, dst=b, amount=1)
    g.dispatch_for(k.mix3, N, src=b, dst=c, amount=1)
    assert [len(e) for e in epochs(g)] == [2, 1, 1]


def test_a_call_that_says_nothing_waits_for_all_and_all_wait_for_it(gl_ctx, k, buf):
    a, b, c, g = buf(), buf(), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.call(lambda: None)
    g.dispatch_for(k.mix3, N, src=a, dst=c, amount=1)
    assert epochs(g) == [['mix3'], ['<lambda>'], ['mix3']]


@pytest.mark.parametrize('depth', [False, True])
def test_a_call_that_draws_into_a_framebuffer_writes_its_textures(gl_ctx, k, buf, depth):
    t = gl_ctx.depth_texture((8, 8)) if depth else gl_ctx.texture((8, 8), 4)
    fbo = gl_ctx.framebuffer([] if depth else [t], t if depth else None)
    g = Graph(gl_ctx)
    g.call(lambda: None, reads=[t])
    g.call(lambda: None, reads=[], writes=[fbo])
    assert len(epochs(g)) == 2


def test_a_call_refuses_what_is_no_resource(gl_ctx, k, buf):
    for given in (gl_ctx.query(), [buf()], 3):
        with pytest.raises(TlangError, match=r'graph.call\(\)'):
            Graph(gl_ctx).call(lambda: None, reads=[given])


def test_a_draw_sees_the_vertices_and_uniforms_a_pass_wrote(gl_ctx, k, buf):
    a, b, g = buf(), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.call(lambda: None, reads=[b])
    g.launch()
    barrier = gl_function('glMemoryBarrier')
    reads = GL.GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT | GL.GL_ELEMENT_ARRAY_BARRIER_BIT | GL.GL_UNIFORM_BARRIER_BIT
    # the barrier before the read-only call already makes mix3 visible, so no second barrier is needed
    bits = [args[0] for _, ops in g._plans[0] for fn, args in ops if fn is barrier]
    assert len(bits) == 1 and bits[0] & reads == reads

    # a graph ending with a write emits a trailing barrier covering vertex/element/uniform reads
    g2 = Graph(gl_ctx)
    g2.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g2.launch()
    bits2 = [args[0] for _, ops in g2._plans[0] for fn, args in ops if fn is barrier]
    assert len(bits2) == 1 and bits2[0] & reads == reads


def test_a_write_waits_for_a_call_that_read(gl_ctx, k, buf):
    a, g = buf(), Graph(gl_ctx)
    g.call(lambda: None, reads=[a])
    g.dispatch_for(k.bump, N, dst=a, amount=1)
    g.launch()
    assert gl_ctx.error == 'GL_NO_ERROR'  # GL ignores a barrier whose bits it refuses
    barrier = gl_function('glMemoryBarrier')
    before = [args[0] for fn, args in g._plans[0][1][1] if fn is barrier]
    assert before[0] == GL.GL_ALL_BARRIER_BITS


def test_the_narrow_go_first(gl_ctx, k, buf):
    a, b, c, g = buf(), buf(), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.dispatch(k.args_a, args=c)
    assert epochs(g) == [['args_a', 'mix3']]


def test_the_narrow_go_before_a_wide_one_that_samples_what_it_writes(gl_ctx, k, buf, tex):
    t, g = tex((64, 64)), Graph(gl_ctx)
    t.build_mipmaps(max_level=1)
    g.dispatch_for(k.down, 64, 64, _out=(t, False, True, 1, 0), _tex=t, step=1)
    g.dispatch(k.args_a, args=buf())
    assert epochs(g) == [['args_a', 'down']]


@pytest.mark.parametrize('seed', range(12))
def test_random_graphs_do_what_dispatching_in_turn_does(gl_ctx, k, buf, seed):
    rng = random.Random(seed)
    starts = [rng.randrange(1000) for _ in range(5)]
    turn, graph = [buf(v) for v in starts], [buf(v) for v in starts]
    passes = [(rng.choice(['mix3', 'bump']), *rng.sample(range(5), 2), rng.randrange(100)) for _ in range(25)]

    g = Graph(gl_ctx)
    for name, src, dst, amount in passes:
        g.dispatch_for(getattr(k, name), N, src=graph[src], dst=graph[dst], amount=amount)
    for _ in range(2):
        for name, src, dst, amount in passes:
            getattr(k, name).dispatch_for(N, src=turn[src], dst=turn[dst], amount=amount)
        g.launch()
        assert [held(b) for b in graph] == [held(b) for b in turn]

    # and no two that conflict share an epoch, whether or not this run would have shown it
    for i, p in enumerate(g._passes):
        for q, (name, src, dst, _) in zip(g._passes[:i], passes):
            me, mine, theirs = passes[i], {passes[i][2]}, {dst}
            reads = lambda x: {x[1]} if x[0] == 'mix3' else set()
            if mine & theirs or mine & reads((name, src)) or theirs & reads(me): assert q.epoch < p.epoch


@pytest.mark.parametrize('seed', range(12))
def test_random_graphs_of_textures_calls_and_swaps(gl_ctx, k, buf, tex, seed):
    rng = random.Random(seed)
    passes = []  # kernel, what it reads, what it writes, its amount, whether a call runs it
    for _ in range(25):
        name = rng.choice(['mix3', 'bump', 'store', 'sampled'])
        src, dst = rng.sample(range(4), 2)
        passes.append((name, src, dst, rng.randrange(4), rng.random() < 0.25))

    def made():
        bufs, texs = [buf(v) for v in range(4)], [tex() for _ in range(4)]
        for t in texs: t.write(bytes(256))
        return bufs, texs

    def given(name, src, dst, amount, bufs, texs):
        if name == 'store': return (8, 8), dict(_out=texs[dst], amount=amount)
        if name == 'sampled': return (8, 8), dict(_tex=texs[src], dst=bufs[dst])
        return (N,), dict(dst=bufs[dst], amount=amount) | (dict(src=bufs[src]) if name == 'mix3' else {})

    def in_turn(value):
        return _swapped_in(value, g._swapped()) if g._turned else value

    (bufs, texs), g = made(), Graph(gl_ctx)
    g.swap(double(bufs[0], bufs[1]))
    g.swap(double(texs[0], texs[1]))
    for name, src, dst, amount, called in passes:
        kernel, (size, args) = getattr(k, name), given(name, src, dst, amount, bufs, texs)
        if not called:
            g.dispatch_for(kernel, *size, **args)
            continue
        uses = [v for v in args.values() if not isinstance(v, int)]
        run = lambda kernel=kernel, size=size, args=args: kernel.dispatch_for(
            *size, **{n: in_turn(v) for n, v in args.items()})
        g.call(run, reads=uses, writes=uses)

    all_bufs, all_texs = made()
    turn_bufs, turn_texs = all_bufs[:], all_texs[:]
    for _ in range(4):
        turn_bufs[:2], turn_texs[:2] = turn_bufs[1::-1], turn_texs[1::-1]
        for name, src, dst, amount, _ in passes:
            size, args = given(name, src, dst, amount, turn_bufs, turn_texs)
            getattr(k, name).dispatch_for(*size, **args)
        g.launch()
        assert gl_ctx.error == 'GL_NO_ERROR'
        assert [held(b) for b in bufs] == [held(b) for b in all_bufs]
        assert [t.read() for t in texs] == [t.read() for t in all_texs]


def test_barrier_skips_unwritten_read_only_resources(gl_ctx, k, buf, tex):
    # pass 1 writes SSBO a; pass 2 reads a and a static read-only texture t
    a, b, t = buf(1), buf(0), tex()
    t.write(np.full(64, 5, np.uint32).tobytes())
    g = Graph(gl_ctx)
    g.dispatch_for(k.bump, N, dst=a, amount=2)
    g.dispatch_for(k.sampled, 8, 8, _tex=t, dst=a)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.launch()

    barrier = gl_function('glMemoryBarrier')
    # epoch 1 (sampled) only conflicts with epoch 0 on SSBO a, not on unwritten texture t
    epoch1_barriers = [args[0] for fn, args in g._plans[0][1][1] if fn is barrier]
    assert epoch1_barriers == [int(gl_ctx.SHADER_STORAGE_BARRIER_BIT)]
    assert held(b) == [16] * N


def test_fixed_struct_buffer_fields_overlap_and_local_shadow_is_not_a_write(
    exact, gl_ctx, make_shader_dir, build_manager, buf,
):
    src = """
struct Fixed { uvec4 a; uvec4 b; };
[buffer] Fixed fixed_args;
[buffer] uint items[];

[compute(1)]
void write_a() { fixed_args.a = uvec4(1u, 1u, 1u, 0u); }

[compute(1)]
void write_b() { fixed_args.b = uvec4(1u, 1u, 1u, 0u); }

[compute(1)]
void read_items_with_shadow() {
    uint v = items[0];
    uint e = v, items = 9u;
    items += e;
    fixed_args.a.x = items;
}

[compute(1)]
void read_items() { fixed_args.b.x = items[0]; }
"""
    sm = build_manager(make_shader_dir({'s.tlang': src}), version='450 core')
    f, it, g = buf(0), buf(7), Graph(gl_ctx)
    g.dispatch(sm.s.write_a, fixed_args=f)
    g.dispatch(sm.s.write_b, fixed_args=f)
    assert epochs(g) == [['write_a', 'write_b']]

    # read_items_with_shadow only reads `items[]` (its `items = 9u` is a shadowed local),
    # so read_items can overlap with it in the same epoch
    g2 = Graph(gl_ctx)
    g2.dispatch(sm.s.read_items_with_shadow, fixed_args=f, items=it)
    g2.dispatch(sm.s.read_items, fixed_args=f, items=it)
    assert epochs(g2) == [['read_items_with_shadow', 'read_items']]
    g2.launch()
    assert held(f)[0] == 16 and held(f)[4] == 7


def test_graph_call_buffer_clear_emits_native_clear(gl_ctx, k):
    from tlang import Buffer

    b, out, g = Buffer(N * 4), Buffer(N * 4), Graph(gl_ctx)
    b.write(np.full(N, 9, np.uint32).tobytes())
    g.call(b.clear, reads=[], writes=[b])
    g.dispatch_for(k.mix3, N, src=b, dst=out, amount=5)
    g.launch()

    clear_fn = gl_function('glClearNamedBufferData')
    calls = [fn for _, ops in g._plans[0] for fn, _ in ops]
    assert any(fn is clear_fn for fn in calls)
    assert not any(fn == g._run for fn in calls)
    assert held(out) == [5] * N

    # growing the buffer rebuilds the native clear with the new glo/size
    b.fit(N * 8)
    b.write(np.full(N * 2, 9, np.uint32).tobytes())
    g.launch()
    assert held(out) == [5] * N


def test_replayed_calls_pass_what_the_signature_says(gl_ctx):
    del gl_ctx  # GL's functions load with a context
    range_fn = gl_function('glBindBufferRange')
    fn, args = replayed((range_fn, (0x90D2, 1, 0xFFFFFFFF, 256, 1 << 33)))
    assert fn is not range_fn and not fn.argtypes
    assert args[:3] == (0x90D2, 1, 0xFFFFFFFF)
    assert [(type(a), a.value) for a in args[3:]] == [
        (ctypes.c_ssize_t, 256), (ctypes.c_ssize_t, 1 << 33)]

    names = (ctypes.c_uint * 2)(3, 4)
    assert replayed((gl_function('glBindTextures'), (0, 2, names)))[1] == (0, 2, names)
    for op in ((range_fn, (1, 2)), (range_fn, (1, 'a', 3, 4, 5)), (print, ('a',))):
        assert replayed(op) is op  # so that the call itself raises


def test_explain_shows_barriers_and_blocking_hazards(gl_ctx, k, buf):
    assert Graph(gl_ctx).explain() == ''
    a, b, c, g = buf(1), buf(), buf(), Graph(gl_ctx)
    g.dispatch_for(k.mix3, N, src=a, dst=b, amount=1)
    g.dispatch_for(k.bump, N, dst=b, amount=2)
    g.dispatch_for(k.mix3, N, src=b, dst=c, amount=3)

    text = g.explain()
    assert '  0  mix3' in text
    assert '  1 [SSBO]  bump' in text
    assert 'bump <- mix3: dst (WAW)' in text
    assert '  2 [SSBO]  mix3' in text
    assert 'mix3 <- bump: dst (RAW)' in text


def test_nested_tuple_launch_uniform_is_cached(
    gl_ctx, make_shader_dir, build_manager, buf, monkeypatch,
):
    sm = build_manager(make_shader_dir({'t.tlang': """
[buffer] uint dst[];
uniform ivec4 boxes[2];
[compute(1)]
void put() { dst[0] = uint(boxes[0].x + boxes[1].w); }
"""}), version='450 core')
    b, g = buf(), Graph(gl_ctx)
    g.dispatch(sm.t.put, dst=b)
    boxes = ((1, 2, 3, 4), (5, 6, 7, 8))
    g.launch(boxes=boxes)
    assert held(b)[0] == 9

    calls = 0
    orig = type(sm.t.put)._send
    def spy(self, *a, **kw):
        nonlocal calls
        calls += 1
        return orig(self, *a, **kw)
    monkeypatch.setattr(type(sm.t.put), '_send', spy)
    g.launch(boxes=boxes)
    assert calls == 0
    g.launch(boxes=((2, 2, 3, 4), (5, 6, 7, 10)))
    assert calls == 1 and held(b)[0] == 12


def test_trailing_barrier_is_narrowed_to_what_the_graph_wrote(gl_ctx, k, buf, tex):
    barrier = gl_function('glMemoryBarrier')

    # SSBO-only graph omits image and texture barrier bits at the end
    a, b, g_buf = buf(1), buf(0), Graph(gl_ctx)
    g_buf.dispatch_for(k.mix3, N, src=a, dst=b, amount=2)
    g_buf.launch()
    end_buf = [args[0] for fn, args in g_buf._plans[0][-1][1] if fn is barrier][-1]
    assert end_buf != int(GL.GL_ALL_BARRIER_BITS)
    assert end_buf & int(gl_ctx.SHADER_STORAGE_BARRIER_BIT)
    assert not (end_buf & int(gl_ctx.SHADER_IMAGE_ACCESS_BARRIER_BIT))
    assert not (end_buf & int(gl_ctx.TEXTURE_FETCH_BARRIER_BIT))
    assert held(b) == [5] * N

    # image-only graph omits SSBO and command barrier bits at the end
    t, g_img = tex(), Graph(gl_ctx)
    g_img.dispatch_for(k.store, 8, 8, _out=t, amount=3)
    g_img.launch()
    end_img = [args[0] for fn, args in g_img._plans[0][-1][1] if fn is barrier][-1]
    assert end_img != int(GL.GL_ALL_BARRIER_BITS)
    assert end_img & int(gl_ctx.SHADER_IMAGE_ACCESS_BARRIER_BIT)
    assert end_img & int(gl_ctx.TEXTURE_FETCH_BARRIER_BIT)
    assert not (end_img & int(gl_ctx.SHADER_STORAGE_BARRIER_BIT))
    assert not (end_img & int(gl_ctx.COMMAND_BARRIER_BIT))
