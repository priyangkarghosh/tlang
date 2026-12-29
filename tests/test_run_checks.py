# -------------------------------------------------------------
# @file          test_run_checks.py
# @description   The barriers around a run, and the runs and uniform blocks that GL would ignore.
# -------------------------------------------------------------

import struct

import moderngl as mgl
import numpy as np
import pytest

from tlang import Buffer, Graph, Texture
from tlang.errors import TlangBindingError, TlangError
from tlang.runtime.kernel import IMAGE_WRITE_BARRIER_BITS

pytestmark = pytest.mark.gl

COMMAND, STORAGE = mgl.COMMAND_BARRIER_BIT, mgl.SHADER_STORAGE_BARRIER_BIT

SOURCE = '''
[buffer] uint seen[];
[buffer] uint counts[];
[buffer] uint total[];
uniform writeonly image2D _out;
layout(std140) uniform Frame { vec4 colour; vec4 more; };

[vertex] void corner() { gl_Position = vec4(ivec2(gl_VertexID & 1, gl_VertexID >> 1) * 4 - 1, 0, 1); }
[vertex] void read() { gl_Position = vec4(seen[gl_VertexID]); }
[fragment] void nothing() {}
[fragment] void stores() { seen[int(gl_FragCoord.x)] = 5u; }
[fragment] void paints() { _out[ivec2(gl_FragCoord.xy)] = vec4(1); }
[program(plain, vertex=corner, fragment=nothing)]
[program(reads, vertex=read, fragment=nothing)]
[program(stores, vertex=corner, fragment=stores)]
[program(paints, vertex=corner, fragment=paints)]

[compute(1)] void count() { counts[0] = 3u; counts[1] = 1u; counts[2] = 1u; counts[3] = 0u; }
[compute(1)] void add() { atomicAdd(total[0], 1u); }
[compute(4)] void framed() { total[0] = uint(colour.x + more.x); }
'''


@pytest.fixture
def k(build_manager, make_shader_dir):
    return build_manager(make_shader_dir({'m.tlang': SOURCE})).m


@pytest.fixture
def barriers(gl_ctx, monkeypatch):
    issued, real = [], type(gl_ctx).memory_barrier
    monkeypatch.setattr(type(gl_ctx), 'memory_barrier',
                        lambda self, bits=-1, by_region=False: (issued.append(bits), real(self, bits, by_region)))
    return issued


def target() -> Texture: return Texture((4, 4), 'rgba8')


@pytest.mark.parametrize('name, given, bits', [
    ('stores', lambda: {'seen': Buffer(64)}, STORAGE),
    ('paints', lambda: {'_out': target()}, IMAGE_WRITE_BARRIER_BITS),
    ('reads', lambda: {'seen': Buffer(64)}, 0), ('plain', dict, 0),
])
def test_a_draw_ends_with_a_barrier_for_what_it_writes(gl_ctx, k, barriers, name, given, bits):
    pipeline, given, to = getattr(k, name), given(), target()
    vao = gl_ctx.vertex_array(pipeline.mglo, [])
    barriers.clear()  # a new buffer's
    pipeline.rasterize(3, to=to, **given)
    pipeline.render(vao, vertices=3, to=to)
    assert barriers == [bits] * 2 * (bits > 0)

    barriers.clear()
    pipeline.rasterize(3, to=to, barrier=False)
    pipeline.render(vao, vertices=3, to=to, barrier=False)
    assert not barriers
    pipeline.rasterize(3, to=to, barrier=COMMAND)
    assert barriers == [COMMAND]


def test_a_kernel_reads_what_a_draw_wrote(k):
    seen = Buffer(16)
    k.stores.rasterize(3, to=target(), seen=seen)
    assert struct.unpack('4I', seen.read()) == (5, 5, 5, 5)


def test_an_indirect_run_waits_for_its_counts(k, barriers):
    counts, total = Buffer(16), Buffer(4)
    k.count.dispatch(counts=counts)
    barriers.clear()
    k.add.dispatch_indirect(counts, total=total)
    k.plain.rasterize_indirect(counts, to=target())
    assert barriers == [COMMAND, STORAGE, COMMAND]
    assert struct.unpack('I', total.read()) == (3,)

    barriers.clear()
    k.add.dispatch_indirect(counts, barrier=False)
    k.plain.rasterize_indirect(counts, to=target(), barrier=False)
    assert not barriers


def test_a_graph_takes_no_barrier_for_a_draw(k):
    with pytest.raises(TlangError, match="a graph's draw of 'plain' takes no 'barrier='"):
        Graph().rasterize(k.plain, 3, to=target(), barrier=False)


def test_more_work_groups_than_the_driver_runs_are_refused(k):
    k.add._max_groups = 1000, 10, 10
    total = Buffer(4)
    k.add.dispatch(np.int64(1000), total=total)
    for run in (lambda: k.add.dispatch(1001), lambda: k.add.dispatch_for(1001), lambda: k.add.dispatch(1, 11),
                lambda: Graph().dispatch(k.add, 1001), lambda: Graph().dispatch_for(k.add, 1, 1, 11)):
        with pytest.raises(TlangBindingError, match=r'runs at most 10+ work groups in [xyz] .* not 1.*compute\(1, 1, 1\)'):
            run()
    assert struct.unpack('I', total.read()) == (1000,)


def test_the_driver_gives_the_most_work_groups(gl_ctx, k):
    assert k.add._max_groups == gl_ctx.info['GL_MAX_COMPUTE_WORK_GROUP_COUNT']


@pytest.mark.parametrize('given, says', [
    ((16, 32), 'starts at a multiple of'), ((-256, 32), 'starts at a multiple of'),
    ((0, 16), "can't bind 16 bytes as 'Frame': the block has 32"),
    ((512, 32), "can't bind 0 bytes as 'Frame'"), ((512,), "can't bind 0 bytes as 'Frame'"),
])
def test_a_uniform_block_that_gl_would_not_bind_is_refused(k, given, says):
    with pytest.raises(TlangBindingError, match=says): k.framed.bind(Frame=(Buffer(512), *given))


def test_a_buffer_too_small_for_its_block_is_refused(k):
    with pytest.raises(TlangBindingError, match='the block has 32'): k.framed.bind(Frame=Buffer(16))


def test_a_uniform_block_reads_the_range_it_is_given(k):
    frame, total = Buffer(512), Buffer(4)
    frame.write(np.array([2, 0, 0, 0, 5, 0, 0, 0], 'f4'), 256)
    k.framed.dispatch(Frame=(frame, 256, 32), total=total)
    assert struct.unpack('I', total.read()) == (7,)
    k.framed.dispatch(Frame=frame)
    assert struct.unpack('I', total.read()) == (0,)
