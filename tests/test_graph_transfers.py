# -------------------------------------------------------------
# @file          test_graph_transfers.py
# @description   A Graph's clears, copies and uploads, its kernels with uniform blocks and atomic
#                counters, and the times it gives without a wait.
# -------------------------------------------------------------

import random
import time

import numpy as np
import pytest

from tlang import Arena, Buffer, Double, Graph, List, Texture
from tlang.errors import TlangBindingError, TlangError
from tlang.runtime import graph_times

pytestmark = pytest.mark.gl

N = 64
SHADERS = {'main.tlang': '''
[buffer] uint src[];
[buffer] uint dst[];
[list] uint found[];
uniform int amount;
layout(std140) uniform Frame { uint scale; uint shift; };
layout(binding = 0, offset = 0) uniform atomic_uint hits;
layout(binding = 0, offset = 4) uniform atomic_uint misses;
uniform usampler2D _in;
uniform usampler2D _out;

[compute(64)]
void mix3() { uint i = gl_GlobalInvocationID.x; dst[i] = src[i] * 3u + uint(amount); }

[compute(64)]
void scaled() { uint i = gl_GlobalInvocationID.x; dst[i] = src[i] * scale + shift; }

[compute(1)]
void fill() { dst[0] = 5u; dst[1] = 1u; }

[compute(64)]
void tally() {
    if (src[gl_GlobalInvocationID.x] % 2u == 0u) atomicCounterIncrement(hits);
    else atomicCounterIncrement(misses);
}

[compute(8, 8)]
void grown() { ivec2 p = ivec2(gl_GlobalInvocationID.xy); _out[p] = _in[p].x * 3 + 1; }

[compute(1)]
void find() { found[atomicAdd(found.count, 1)] = 7u; }
''',
'draw.tlang': '''
[program(paint, vertex=corners, fragment=red)]
[vertex] void corners() {
    gl_Position = vec4(vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1) * 4 - 1, 0, 1);
}
[fragment] [glsl(out vec4 colour;)] void red() { colour = vec4(1, 0, 0, 1); }
'''.replace('gl_VertexIndex', 'gl_VertexID')}


@pytest.fixture
def k(make_shader_dir, build_manager):
    return build_manager(make_shader_dir(SHADERS))


def buf(*values: int) -> Buffer:
    return Buffer(np.resize(np.array(values or (0,), np.uint32), N))


def held(b) -> list[int]:
    return np.frombuffer(b.read(), np.uint32).tolist()


def names(g) -> list[list[str]]:
    str(g)
    return [[p.name for p in passes] for passes in g._epochs]


def test_a_clear_a_copy_and_an_upload_run_in_their_order(gl_ctx, k):
    a, b, c, g = buf(9), buf(9), buf(9), Graph(gl_ctx)
    g.upload(a, np.arange(N, dtype=np.uint32))
    g.dispatch(k.main.mix3, src=a, dst=b, amount=1)
    g.copy(b, c)
    g.clear_resource(b)
    assert names(g) == [['upload'], ['mix3'], ['copy'], ['clear']]
    for _ in range(2):
        g.launch()
        assert held(c) == [3 * i + 1 for i in range(N)] and held(b) == [0] * N


def test_transfers_of_other_parts_overlap(gl_ctx, k):
    a, b, g = buf(1), buf(2), Graph(gl_ctx)
    g.copy(a, b, size=16)
    g.copy(a, b, offset=16, to_offset=64, size=16)
    g.upload(b, bytes(8), offset=128)
    g.clear_resource(a)
    assert names(g) == [['copy', 'copy', 'upload'], ['clear']]
    g.launch()
    assert held(b) == [1] * 4 + [2] * 12 + [1] * 4 + [2] * 12 + [0] * 2 + [2] * (N - 34)


def test_textures_transfer_by_level(gl_ctx, k):
    size, g = (8, 8), Graph(gl_ctx)
    a, b = Texture(size, 'r32ui', levels=2), Texture(size, 'r32ui', levels=2)
    b.clear(6)
    g.clear_resource(a, 5)
    g.dispatch(k.main.grown, _in=a, _out=b)
    g.copy(b, a, size=(4, 4), level=1)
    g.upload(b, np.full(16, 8, np.uint32), level=1)
    assert names(g) == [['clear', 'upload'], ['grown'], ['copy']]
    g.launch()
    level = lambda t, n: set(np.frombuffer(t.read(level=n), np.uint32).tolist())
    assert (level(a, 0), level(a, 1), level(b, 0), level(b, 1)) == ({5}, {16}, {16}, {8})


def test_an_upload_asks_its_function_every_launch(gl_ctx, k):
    a, g, frames = buf(), Graph(gl_ctx), iter(range(1, 9))
    g.upload(a, lambda: np.full(N, next(frames), np.uint32))
    for frame in (1, 2, 3):
        g.launch()
        assert held(a) == [frame] * N


@pytest.mark.parametrize('clear', [
    lambda g, b: g.clear_resource(b.now), lambda g, b: g.clear_resource(b),
    lambda g, b: g.call(b.now.clear, reads=[], writes=[b.now]),
])
def test_a_cleared_double_takes_turns(gl_ctx, k, clear):
    pair, seen, g = Double(lambda: buf(9)), buf(), Graph(gl_ctx)
    g.swap(pair)
    clear(g, pair)
    g.dispatch(k.main.fill, dst=pair.now)
    g.copy(pair.last, seen)
    for frame in range(3):
        g.launch()
        assert held(pair.now) == [5, 1] + [0] * (N - 2)
        assert held(seen) == ([9] * N if not frame else [5, 1] + [0] * (N - 2))


def test_a_texture_is_cleared_whole_after_a_draw_in_a_scissor(gl_ctx, k):
    picture, other, g = Texture((4, 4), 'rgba8'), Texture((4, 4), 'rgba8'), Graph(gl_ctx)
    other.clear(1.0)
    g.rasterize(k.draw.paint, 3, to=picture, scissor=(0, 0, 2, 2))
    g.clear_resource(other)
    g.rasterize(k.draw.paint, 3, to=picture, scissor=(2, 2, 2, 2))
    g.launch()
    red, none = bytes((255, 0, 0, 255)), bytes(4)
    assert other.read() == none * 16
    assert picture.read() == (red * 2 + none * 2) * 2 + (none * 2 + red * 2) * 2


def test_a_buffer_that_grew_is_transferred_whole(gl_ctx, k):
    a, b, g = buf(3), Buffer(N * 16), Graph(gl_ctx)
    g.copy(a, b)
    g.launch()
    a.fit(N * 8)
    a.write(np.full(N * 2, 4, np.uint32))
    g.launch()
    assert held(b)[:N * 2 + 1] == [4] * N * 2 + [0]


def test_a_list_that_is_cleared_counts_from_none(gl_ctx, k):
    found, g = List(k.layout('found'), capacity=16), Graph(gl_ctx)
    g.clear_resource(found)
    g.dispatch(k.main.find, found=found)
    for _ in range(3): g.launch()
    assert held(found)[0] == 1


@pytest.mark.parametrize('add, says', [
    (lambda g, b, t: g.clear_resource(b, 1), 'cleared to 0, not to 1'),
    (lambda g, b, t: g.clear_resource(t, 1.5), 'a whole number'),
    (lambda g, b, t: g.clear_resource(3), 'clear a tlang Buffer or Texture, not 3'),
    (lambda g, b, t: g.copy(b, t), 'both must be textures, or both buffers'),
    (lambda g, b, t: g.copy(t, Texture((8, 8), 'rgba16f')), "can't copy 8x8 pixels"),
    (lambda g, b, t: g.copy(t, t, size=(4, 4), at=(6, 0)), "can't copy 4x4 pixels"),
    (lambda g, b, t: g.copy(b, Buffer(8)), 'has no 256 bytes at 0'),
    (lambda g, b, t: g.copy(b, b, size=32, to_offset=16), 'overlap'),
    (lambda g, b, t: g.copy(Double(lambda: buf()), b), 'its now or its last'),
    (lambda g, b, t: g.upload(b, bytes(512)), 'has no 512 bytes at 0'),
    (lambda g, b, t: g.upload(t, bytes(4)), '8x8 pixels of .* are 256 bytes, not 4'),
    (lambda g, b, t: g.upload(t, bytes(4), at=(9, 0)), "can't take pixels at="),
])
def test_a_transfer_that_cannot_be_raises_when_added(gl_ctx, add, says):
    g = Graph(gl_ctx)
    with pytest.raises(TlangError, match=says): add(g, buf(), Texture((8, 8), 'r32ui'))
    assert not g._passes


def test_what_was_released_is_not_transferred(gl_ctx):
    a, b, g = buf(), buf(), Graph(gl_ctx)
    g.copy(a, b)
    g.launch()
    a.release()
    with pytest.raises(TlangBindingError, match='was released'): g.launch()


def test_a_uniform_block_waits_for_what_writes_it(gl_ctx, k):
    frame, a, b, g = buf(0), buf(2), buf(), Graph(gl_ctx)
    g.dispatch(k.main.fill, dst=frame)
    g.dispatch(k.main.scaled, src=a, dst=b, Frame=frame)
    assert names(g) == [['fill'], ['scaled']] and 'UBO' in g.explain()
    g.launch()
    assert held(b) == [2 * 5 + 1] * N


def test_a_part_of_a_buffer_is_a_uniform_block(gl_ctx, k):
    step = gl_ctx.info['GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT']
    frames, a, b, c = Buffer(step * 2), buf(1), buf(), buf()
    frames.write(np.array([2, 0], np.uint32))
    frames.write(np.array([3, 1], np.uint32), step)
    g = Graph(gl_ctx)
    g.dispatch(k.main.scaled, src=a, dst=b, Frame=(frames, 0, 16))
    g.dispatch(k.main.scaled, src=a, dst=c, Frame=(frames, step, 16))
    assert len(names(g)) == 1
    g.launch()
    assert held(b) == [2] * N and held(c) == [4] * N

    g.clear()
    g.dispatch(k.main.scaled, src=a, dst=b, Frame=(frames, 4, 16))
    with pytest.raises(TlangBindingError, match='starts at a multiple of'): g.launch()


def test_atomic_counters_are_cleared_counted_and_read(gl_ctx, k):
    a, counts, out, g = buf(1, 2, 4), buf(9), buf(), Graph(gl_ctx)
    g.clear_resource(counts)
    g.dispatch(k.main.tally, src=a, hits=counts, misses=counts)
    g.dispatch(k.main.tally, src=a, hits=counts, misses=counts)
    g.dispatch(k.main.mix3, src=counts, dst=out, amount=0)
    assert names(g) == [['clear'], ['tally'], ['tally'], ['mix3']] and 'CTR' in g.explain()
    even = sum(v % 2 == 0 for v in held(a))
    for _ in range(2):
        g.launch()
        assert held(out)[:3] == [6 * even, 6 * (N - even), 0]


@pytest.mark.parametrize('given, says', [
    ({'hits': 'a', 'misses': 'b'}, "'misses' was given another buffer"),
    ({'hits': 'a'}, "needs the atomic counter 'misses'"),
    ({'hits': ('a', 252), 'misses': ('a', 252)}, "can't bind 8 bytes at 252"),
])
def test_counters_that_cannot_be_bound_raise(gl_ctx, k, given, says):
    held_by, g = {'a': buf(), 'b': buf()}, Graph(gl_ctx)
    place = lambda v: (held_by[v[0]], v[1]) if isinstance(v, tuple) else held_by[v]
    g.dispatch(k.main.tally, src=buf(), **{name: place(v) for name, v in given.items()})
    with pytest.raises(TlangBindingError, match=says): g.launch()


def test_a_kernel_run_after_a_graph_has_its_own_block(gl_ctx, k):
    a, b, mine, theirs = buf(1), buf(), buf(2, 0), buf(3, 0)
    k.main.scaled.dispatch(src=a, dst=b, Frame=mine)
    g = Graph(gl_ctx)
    g.dispatch(k.main.scaled, src=a, dst=buf(), Frame=theirs)
    g.launch()
    k.main.scaled.dispatch()
    assert held(b) == [2] * N


@pytest.mark.parametrize('seed', range(12))
def test_random_graphs_do_what_running_in_turn_does(gl_ctx, k, seed):
    rng = random.Random(seed)
    start = [[rng.randrange(50) for _ in range(N)] for _ in range(6)]
    steps = []
    for _ in range(14):
        what = rng.choice(['clear', 'copy', 'part', 'upload', 'mix3', 'scaled', 'tally'])
        steps.append((what, *rng.sample(range(6), 3), rng.randrange(4) * 16, rng.randrange(1, 9)))

    def run(add) -> None:
        for what, i, j, m, at, n in steps:
            add(what, i, j, m, at, n)

    def result(launches, make) -> list[list[int]]:
        pair = Double(lambda: None)
        pair.now, pair.last = Buffer(np.array(start[0], np.uint32)), Buffer(np.array(start[1], np.uint32))
        rest = [Buffer(np.array(values, np.uint32)) for values in start[2:]]
        make(pair, rest, launches)
        return [held(b) for b in (pair.now, pair.last, *rest)]

    def in_turn(pair, rest, launches):
        for _ in range(launches):
            pair.swap()
            b = [pair.now, pair.last, *rest]

            def add(what, i, j, m, at, n):
                if what == 'clear': b[i].clear()
                elif what == 'copy': b[i].write(b[j].read())
                elif what == 'part': b[i].write(b[j].read(n * 4, at), at + 4)
                elif what == 'upload': b[i].write(np.full(n, n, np.uint32), at)
                elif what == 'mix3': k.main.mix3.dispatch(src=b[j], dst=b[i], amount=n)
                elif what == 'scaled': k.main.scaled.dispatch(src=b[j], dst=b[i], Frame=b[m])
                else: k.main.tally.dispatch(src=b[j], hits=b[i], misses=b[i])
                gl_ctx.memory_barrier()

            run(add)

    def by_graph(pair, rest, launches):
        g, b = Graph(gl_ctx), [pair.now, pair.last, *rest]
        g.swap(pair)

        def add(what, i, j, m, at, n):
            if what == 'clear': g.clear_resource(b[i])
            elif what == 'copy': g.copy(b[j], b[i])
            elif what == 'part': g.copy(b[j], b[i], offset=at, to_offset=at + 4, size=n * 4)
            elif what == 'upload': g.upload(b[i], np.full(n, n, np.uint32), offset=at)
            elif what == 'mix3': g.dispatch(k.main.mix3, src=b[j], dst=b[i], amount=n)
            elif what == 'scaled': g.dispatch(k.main.scaled, src=b[j], dst=b[i], Frame=b[m])
            else: g.dispatch(k.main.tally, src=b[j], hits=b[i], misses=b[i])

        run(add)
        for _ in range(launches): g.launch()

    assert result(3, by_graph) == result(3, in_turn)


def timed(gl_ctx, k, passes: int = 2) -> tuple[Graph, Buffer]:
    b, g = buf(1), Graph(gl_ctx)
    for i in range(passes): g.dispatch(k.main.mix3, src=b, dst=b, amount=i)
    return g, b


def test_times_come_without_a_wait(gl_ctx, k):
    g, b = timed(gl_ctx, k)
    assert g.times == []
    g.launch_timed()
    gl_ctx.finish()
    assert [name for name, _ in g.times] == ['mix3', 'mix3']
    assert all(0 <= ms < 1000 for _, ms in g.times)
    assert held(b) == [1 * 9 + 1] * N  # it launched, too

    began = time.perf_counter_ns()
    for _ in range(50): g.launch_timed()
    gl_ctx.finish()
    whole = (time.perf_counter_ns() - began) / 1e6
    assert sum(ms for _, ms in g.times) <= whole


def test_launches_past_those_that_wait_are_not_timed(gl_ctx, k, monkeypatch):
    g, b = timed(gl_ctx, k, 1)
    monkeypatch.setattr(graph_times.PassTimes, 'collect', lambda self: None)
    for _ in range(graph_times.LAUNCHES + 3): g.launch_timed()
    assert len(g._times._waiting) == graph_times.LAUNCHES
    monkeypatch.undo()
    gl_ctx.finish()
    assert len(g.times) == 1 and not g._times._waiting
    assert held(b)[0] == 3 ** (graph_times.LAUNCHES + 3)

    # and the queries are used again
    made = len(g._times._free)
    for _ in range(3):
        g.launch_timed()
        gl_ctx.finish()
        g.times
    assert len(g._times._free) == made


def test_a_launch_that_fails_gives_its_queries_back(gl_ctx, k):
    g, b = timed(gl_ctx, k)
    data = [bytes(4)]
    g.upload(b, data.pop)
    g.launch_timed()
    gl_ctx.finish()
    assert len(g.times) == 3
    with pytest.raises(IndexError): g.launch_timed()
    assert len(g._times._free) == 4 and not g._times._waiting


def test_a_cleared_graph_and_an_arena_forget_the_times(gl_ctx, k):
    with Arena() as arena:
        g, _ = timed(gl_ctx, k)
        g.launch_timed()
    gl_ctx.finish()
    assert g.times
    g.clear()
    assert g.times == []
    arena.release()
    assert gl_ctx.error == 'GL_NO_ERROR'
