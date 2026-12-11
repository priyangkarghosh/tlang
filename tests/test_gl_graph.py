# -------------------------------------------------------------
# @file          test_gl_graph.py
# @description   Graph: the order it finds, and that a launch does what dispatching in turn does.
# -------------------------------------------------------------

import random

import numpy as np
import pytest

from tlang import BufferPool, Graph, alias
from tlang.errors import TlangBindingError, TlangError

pytestmark = pytest.mark.gl

N = 64

SHADERS = {'main.tlang': """
[buffer] uint src[];
[buffer] uint dst[];
[buffer] uint other[];
[uniforms] struct Frame { int amount; int step; };

struct Args { uvec4 a; uvec4 b; uint tail[]; };
[buffer] Args args;

[uniforms] struct Images {
    layout(r32ui) writeonly uimage2D _out;
    layout(r32ui) uimage2D _io;
    usampler2D _tex;
};

// dst = 3 src + amount. not commutative with itself, so the order shows
[shader('compute'), numthreads(64, 1, 1)]
void mix3() { uint i = gl_GlobalInvocationID.x; dst[i] = src[i] * 3u + uint(amount); }

[shader('compute'), numthreads(64, 1, 1)]
void bump() { uint i = gl_GlobalInvocationID.x; dst[i] = dst[i] * 5u + uint(amount); }

// a local of the buffer's name: dead code as far as the block goes, though the text mentions it
[shader('compute'), numthreads(64, 1, 1)]
void shadowed() { uint i = gl_GlobalInvocationID.x; uint other = i, e = 2u; other += e; dst[i] = other; }

[shader('compute'), numthreads(1, 1, 1)]
void args_a() { args.a = uvec4(1u, 1u, 1u, 0u); }

[shader('compute'), numthreads(1, 1, 1)]
void args_b() { args.b = uvec4(1u, 1u, 1u, 0u); }

[shader('compute'), numthreads(8, 8, 1)]
void store() { ivec2 p = ivec2(gl_GlobalInvocationID.xy); imageStore(_out, p, uvec4(uint(amount) + uint(p.x))); }

[shader('compute'), numthreads(8, 8, 1)]
void sampled() { ivec2 p = ivec2(gl_GlobalInvocationID.xy); dst[p.y * 8 + p.x] = texelFetch(_tex, p, 0).x; }

[shader('compute'), numthreads(8, 8, 1)]
void down() { ivec2 p = ivec2(gl_GlobalInvocationID.xy); imageStore(_out, p, texelFetch(_tex, p * 2, step - 1)); }
"""}


@pytest.fixture
def k(make_shader_dir, build_manager):
    sm = build_manager(make_shader_dir(SHADERS), version='460 core')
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


def held(b) -> list[int]:
    return np.frombuffer(b.read(), np.uint32).tolist()


def epochs(g: Graph) -> list[list[str]]:
    g._order()
    return [[p.name for p in passes] for passes in g._epochs]


def test_recording_runs_nothing_and_the_first_launch_runs_it(gl_ctx, k, buf):
    a, b, g = buf(2), buf(), Graph(gl_ctx)
    assert not g.recorded
    with g.record(): k.mix3.dispatch_for(N, src=a, dst=b, amount=1)
    assert g.recorded and held(b) == [0] * N
    g.launch()
    assert held(b) == [7] * N


def test_passes_run_in_the_order_recorded(gl_ctx, k, buf):
    a, b, c, g = buf(1), buf(), buf(), Graph(gl_ctx)
    with g.record():
        k.mix3.dispatch_for(N, src=a, dst=b, amount=1)  # 4
        k.bump.dispatch_for(N, dst=b, amount=2)         # 22
        k.mix3.dispatch_for(N, src=b, dst=c, amount=3)  # 69
    g.launch()
    assert held(c) == [69] * N
    g.launch()
    assert held(c) == [69] * N


def test_a_kernel_keeps_each_passs_uniforms_every_launch(gl_ctx, k, buf):
    a, b, c, g = buf(1), buf(), buf(), Graph(gl_ctx)
    with g.record():
        k.mix3.dispatch_for(N, src=a, dst=b, amount=10)
        k.mix3.dispatch_for(N, src=a, dst=c, amount=20)
    for _ in range(3):
        g.launch()
        assert (held(b)[0], held(c)[0]) == (13, 23)


def test_launch_values_replace_the_recorded(gl_ctx, k, buf):
    a, b, c, g = buf(1), buf(), buf(), Graph(gl_ctx)
    with g.record():
        k.mix3.dispatch_for(N, src=a, dst=b, amount=1)
        k.bump.dispatch_for(N, dst=c, amount=1)
    for amount in (5, 5, 9):
        c.write(np.zeros(N, np.uint32).tobytes())
        g.launch(amount=amount)
        assert (held(b)[0], held(c)[0]) == (3 + amount, amount)


def test_a_launch_undoes_what_was_set_outside(gl_ctx, k, buf):
    a, b, c, g = buf(1), buf(), buf(), Graph(gl_ctx)
    with g.record(): k.mix3.dispatch_for(N, src=a, dst=b, amount=1)
    g.launch()
    k.mix3.dispatch_for(N, src=a, dst=c, amount=50)
    g.launch()
    assert (held(b)[0], held(c)[0]) == (4, 53)


def test_a_dispatch_after_a_launch_binds_its_own(gl_ctx, k, buf):
    a, b, c, g = buf(1), buf(), buf(9), Graph(gl_ctx)
    k.bump.bind(dst=c, amount=0)
    k.bump.dispatch_for(N)
    with g.record(): k.mix3.dispatch_for(N, src=a, dst=b, amount=1)
    g.launch()
    k.bump.dispatch_for(N)
    assert (held(b)[0], held(c)[0]) == (4, 225)


def test_graphs_that_share_a_kernel(gl_ctx, k, buf):
    a, b, c, g, h = buf(1), buf(), buf(), Graph(gl_ctx), Graph(gl_ctx)
    with g.record(): k.mix3.dispatch_for(N, src=a, dst=b)
    with h.record(): k.mix3.dispatch_for(N, src=a, dst=c)
    for _ in range(2):
        g.launch(amount=1)
        h.launch(amount=2)
        assert (held(b)[0], held(c)[0]) == (4, 5)


def test_indirect(gl_ctx, k, buf):
    a, b, args, g = buf(1), buf(), buf(), Graph(gl_ctx)
    with g.record():
        k.args_b.dispatch(args=args)
        k.mix3.dispatch_indirect(args, 16, src=a, dst=b, amount=1)
    g.launch()
    assert held(b) == [4] * N


def test_textures(gl_ctx, k, buf, tex):
    t, b, g = tex(), buf(), Graph(gl_ctx)
    with g.record():
        k.store.dispatch_for(8, 8, _out=t, amount=7)
        k.sampled.dispatch_for(8, 8, _tex=t, dst=b)
    g.launch()
    assert held(b)[:8] == list(range(7, 15))


def test_swap_takes_turns(gl_ctx, k, buf):
    a, b, g = buf(1), buf(0), Graph(gl_ctx)
    with g.record():
        g.swap(a, b)
        k.mix3.dispatch_for(N, src=a, dst=b, amount=1)
    for want in (4, 13, 40, 121):
        g.launch()
        assert held(g.current(b))[0] == want


def test_clear_keeps_whose_turn_it_is(gl_ctx, k, buf):
    a, b, g = buf(1), buf(0), Graph(gl_ctx)
    for want in (4, 13, 40, 121):
        g.clear()
        with g.record():
            g.swap(a, b)
            k.mix3.dispatch_for(N, src=a, dst=b, amount=1)
        g.launch()
        assert held(g.current(b))[0] == want


def test_call_runs_in_its_place_and_may_dispatch(gl_ctx, k, buf):
    a, b, c, g, seen = buf(1), buf(), buf(), Graph(gl_ctx), []

    def middle():
        seen.append(held(b)[0])
        k.bump.dispatch_for(N, dst=b, amount=1)

    with g.record():
        k.mix3.dispatch_for(N, src=a, dst=b, amount=1)
        g.call(middle, reads=[b], writes=[b])
        k.mix3.dispatch_for(N, src=b, dst=c, amount=0)
    g.launch()
    g.launch()
    assert seen == [4, 4] and held(c)[0] == 63


def test_profile_runs_it_and_names_every_pass(gl_ctx, k, buf):
    a, b, c, g = buf(1), buf(), buf(), Graph(gl_ctx)
    with g.record():
        k.mix3.dispatch_for(N, src=a, dst=b, amount=1)
        k.mix3.dispatch_for(N, src=b, dst=c, amount=1)
    assert [name for name, _ in g.profile()] == ['mix3', 'mix3'] and held(c)[0] == 13


def test_launch_refuses_a_resource(gl_ctx, k, buf):
    a, b, g = buf(1), buf(), Graph(gl_ctx)
    with g.record(): k.mix3.dispatch_for(N, src=a, dst=b, amount=1)
    with pytest.raises(TlangBindingError, match="'src'"): g.launch(src=b)


def test_launch_with_nothing_recorded(gl_ctx):
    with pytest.raises(TlangError): Graph(gl_ctx).launch()


def test_a_failed_recording_leaves_nothing_behind(gl_ctx, k, buf):
    a, b, g = buf(1), buf(), Graph(gl_ctx)
    with pytest.raises(ZeroDivisionError):
        with g.record():
            k.mix3.dispatch_for(N, src=a, dst=b, amount=1)
            1 / 0
    assert not g.recorded
    k.mix3.dispatch_for(N, src=a, dst=b, amount=1)  # runs
    assert held(b)[0] == 4


@pytest.mark.parametrize('what', ['buffer', 'texture'])
def test_launch_refuses_what_was_released(gl_ctx, k, buf, tex, what):
    a, t, g = buf(1), tex(), Graph(gl_ctx)
    with g.record():
        k.store.dispatch_for(8, 8, _out=t, amount=1)
        k.mix3.dispatch_for(N, src=a, dst=buf(), amount=1)
    g.launch()
    (a if what == 'buffer' else t).release()
    with pytest.raises(TlangBindingError, match='released'): g.launch()


def test_record_refuses_a_temp_buffer(gl_ctx, k, buf):
    with BufferPool(gl_ctx).temp(4 * N) as temp:
        with pytest.raises(TlangBindingError, match="'dst'"):
            with Graph(gl_ctx).record(): k.mix3.dispatch_for(N, src=buf(), dst=temp, amount=1)


def test_record_refuses_an_atomic_counter(gl_ctx, make_shader_dir, build_manager, buf):
    sm = build_manager(make_shader_dir({'c.tlang': """
layout(binding = 0, offset = 0) uniform atomic_uint hits;
[shader('compute'), numthreads(1, 1, 1)]
void tally() { atomicCounterIncrement(hits); }
"""}), version='460 core')
    with pytest.raises(TlangError, match='tally'):
        with Graph(gl_ctx).record(): sm.c.tally.dispatch(hits=buf())


def test_record_refuses_a_draw(gl_ctx, make_shader_dir, build_manager):
    sm = build_manager(make_shader_dir({'d.tlang': """
[program('default', vert='vs', frag='fs')]
[shader('vertex')]
void vs() { gl_Position = vec4(0.0); }
[shader('fragment')]
[glsl(out vec4 c;)]
void fs() { c = vec4(1.0); }
"""}), version='460 core')
    pipe = sm.get_shader('d').get_pipeline('default')
    with pytest.raises(TlangError, match='graph.call'):
        with Graph(gl_ctx).record(): pipe.render(gl_ctx.vertex_array(pipe.mglo, []), vertices=3)


def test_no_recording_inside_another(gl_ctx):
    with Graph(gl_ctx).record():
        with pytest.raises(TlangError):
            with Graph(gl_ctx).record(): pass


def test_passes_that_share_nothing_overlap(gl_ctx, k, buf):
    a, b, c, g = buf(), buf(), buf(), Graph(gl_ctx)
    with g.record():
        k.mix3.dispatch_for(N, src=a, dst=b, amount=1)
        k.mix3.dispatch_for(N, src=a, dst=c, amount=1)  # reads what the first reads
    assert len(epochs(g)) == 1


@pytest.mark.parametrize('second', ['read', 'write', 'overwrite what it read'])
def test_passes_that_conflict_do_not(gl_ctx, k, buf, second):
    a, b, c, g = buf(), buf(), buf(), Graph(gl_ctx)
    src, dst = {'read': (b, c), 'write': (c, b), 'overwrite what it read': (c, a)}[second]
    with g.record():
        k.mix3.dispatch_for(N, src=a, dst=b, amount=1)
        k.mix3.dispatch_for(N, src=src, dst=dst, amount=1)
    assert len(epochs(g)) == 2


def test_members_of_a_buffer_are_apart(gl_ctx, k, buf):
    a, b, args, g = buf(), buf(), buf(), Graph(gl_ctx)
    with g.record():
        k.args_a.dispatch(args=args)
        k.args_b.dispatch(args=args)
        k.mix3.dispatch_indirect(args, 16, src=a, dst=b, amount=1)  # args.b
    assert epochs(g) == [['args_a', 'args_b'], ['mix3']]


def test_ranges_of_a_buffer_are_apart(gl_ctx, k, buf):
    a, b, g = buf(), gl_ctx.buffer(reserve=1024), Graph(gl_ctx)
    with g.record():
        k.mix3.dispatch_for(N, src=a, dst=(b, 0, 256), amount=1)
        k.mix3.dispatch_for(N, src=a, dst=(b, 256, 256), amount=2)
    assert len(epochs(g)) == 1


def test_levels_of_a_texture_are_apart_but_sampling_takes_all(gl_ctx, k, tex):
    t, g = tex(), Graph(gl_ctx)
    t.build_mipmaps(max_level=2)
    out = lambda level: (t, False, True, level, 0)
    with g.record():
        k.store.dispatch_for(8, 8, _out=out(0), amount=1)
        k.store.dispatch_for(4, 4, _out=out(1), amount=1)
        k.down.dispatch_for(2, 2, _out=out(2), _tex=t, step=2)
    assert epochs(g) == [['store', 'store'], ['down']]


def test_a_view_is_the_texture_it_shows(gl_ctx, k, buf, tex):
    t, view, b, g = tex(), tex(), buf(), Graph(gl_ctx)

    def order():
        g.clear()
        with g.record():
            k.store.dispatch_for(8, 8, _out=t, amount=1)
            k.sampled.dispatch_for(8, 8, _tex=view, dst=b)
        return len(epochs(g))

    assert order() == 1
    alias(t, view)
    assert order() == 2


def test_a_block_whose_name_a_local_takes_is_not_used(gl_ctx, k, buf):
    # the text mentions `other` and assigns it, but the kernel never touches the buffer
    a, b, c, d, g = buf(), buf(), buf(), buf(), Graph(gl_ctx)
    k.shadowed.bind(other=c, dst=d)
    with g.record():
        k.mix3.dispatch_for(N, src=a, dst=c, amount=1)
        k.shadowed.dispatch_for(N, other=c, dst=d)
    assert len(epochs(g)) == 1


def test_disjoint_passes_overlap_among_themselves_only(gl_ctx, k, buf):
    a, b, c, g = buf(), buf(), buf(), Graph(gl_ctx)
    with g.record():
        with g.disjoint():
            k.mix3.dispatch_for(N, src=a, dst=b, amount=1)
            k.bump.dispatch_for(N, dst=b, amount=1)
        with g.disjoint():
            k.bump.dispatch_for(N, dst=b, amount=1)
        k.mix3.dispatch_for(N, src=b, dst=c, amount=1)
    assert [len(e) for e in epochs(g)] == [2, 1, 1]


def test_a_call_that_says_nothing_waits_for_all_and_all_wait_for_it(gl_ctx, k, buf):
    a, b, c, g = buf(), buf(), buf(), Graph(gl_ctx)
    with g.record():
        k.mix3.dispatch_for(N, src=a, dst=b, amount=1)
        g.call(lambda: None)
        k.mix3.dispatch_for(N, src=a, dst=c, amount=1)
    assert epochs(g) == [['mix3'], ['<lambda>'], ['mix3']]


def test_the_narrow_go_first(gl_ctx, k, buf):
    a, b, c, g = buf(), buf(), buf(), Graph(gl_ctx)
    with g.record():
        k.mix3.dispatch_for(N, src=a, dst=b, amount=1)
        k.args_a.dispatch(args=c)
    assert epochs(g) == [['args_a', 'mix3']]


@pytest.mark.parametrize('seed', range(12))
def test_random_graphs_do_what_dispatching_in_turn_does(gl_ctx, k, buf, seed):
    rng = random.Random(seed)
    starts = [rng.randrange(1000) for _ in range(5)]
    turn, graph = [buf(v) for v in starts], [buf(v) for v in starts]
    passes = [(rng.choice(['mix3', 'bump']), *rng.sample(range(5), 2), rng.randrange(100)) for _ in range(25)]

    def run(held):
        for name, src, dst, amount in passes:
            getattr(k, name).dispatch_for(N, src=held[src], dst=held[dst], amount=amount)

    g = Graph(gl_ctx)
    with g.record(): run(graph)
    for _ in range(2):
        run(turn)
        g.launch()
        assert [held(b) for b in graph] == [held(b) for b in turn]

    # and no two that conflict share an epoch, whether or not this run would have shown it
    for i, p in enumerate(g._passes):
        for q, (name, src, dst, _) in zip(g._passes[:i], passes):
            me, mine, theirs = passes[i], {passes[i][2]}, {dst}
            reads = lambda x: {x[1]} if x[0] == 'mix3' else set()
            if mine & theirs or mine & reads((name, src)) or theirs & reads(me): assert q.epoch < p.epoch
