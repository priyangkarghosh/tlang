# -------------------------------------------------------------
# @file          test_list.py
# @description   `[list] Type name[];`: its GLSL, `name.count`, and a List that a Graph grows to its count.
# -------------------------------------------------------------

import numpy as np
import pytest

from tlang import Buffer, Graph, List
from tlang.runtime import gl_raw
from tlang.runtime.graph_ops import gl_function
from tlang.compiler.access_scan import scan_writes
from tlang.compiler.list_counts import rewrite_list_counts
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.errors import TlangAttributeError, TlangError
from tlang.frontend.interface_registry import InterfaceKind

N = 1000  # items a frame appends, past the room a list starts with
ROOM = 16


def _text(src: str) -> str:
    proc = ShaderProcessor('demo', src, strict=True)
    return ''.join(line.data for line in proc.src_map.values())


def test_a_list_is_a_count_then_its_items_under_its_own_name():
    proc = ShaderProcessor('demo', "[list] uvec2 pairs[];\n", strict=True)
    decl = proc.interfaces.resolve('pairs', None, proc.diagnostics)
    assert decl.kind is InterfaceKind.LIST and decl.emitted_name == 'pairs__blk'
    text = ' '.join(''.join(line.data for line in proc.src_map.values()).split())
    assert text == 'layout(std430) buffer pairs__blk { uint tlang_countpairs; uvec2 pairs[]; };'


def test_a_list_may_have_spaces_in_its_brackets():
    assert 'uint ids[];' in _text("[list] uint ids[ ];\n")


def test_a_lists_qualifiers_go_on_its_count_and_items():
    text = _text("[list]\ncoherent uint ids[];\n")
    assert 'coherent uint tlang_countids;' in text and 'coherent uint ids[];' in text


@pytest.mark.parametrize('written, becomes', [
    ('ids.count = 0u;', 'tlang_countids = 0u;'),
    ('uint at = atomicAdd(ids . count, 1u);', 'uint at = atomicAdd(tlang_countids, 1u);'),
    ('ids[ids.count - 1u] = ids.length();', 'ids[tlang_countids - 1u] = ids.length();'),
    ('s.ids.count = 1u; // ids.count', 's.ids.count = 1u; // ids.count'),
    ('uint idsCount = other.count;', 'uint idsCount = other.count;'),
])
def test_a_lists_count_is_its_member(written, becomes):
    src = f'void main() {{ {written} }}'
    assert rewrite_list_counts(src, ['ids']) == f'void main() {{ {becomes} }}'


def test_a_variable_of_a_lists_name_keeps_its_count():
    src = 'uint f(Box ids) { return ids.count; }\nvoid main() { ids.count = f(b); }'
    want = 'uint f(Box ids) { return ids.count; }\nvoid main() { tlang_countids = f(b); }'
    assert rewrite_list_counts(src, ['ids']) == want


@pytest.mark.parametrize('src, says', [
    ("[list] uint ids;\n", "a list holds any number of items, so write 'uint ids\\[\\];'"),
    ("[list] uint ids[4];\n", "a list holds any number of items"),
    ("[list] struct S { uint a[]; };\n", "\\[list\\]: expected 'Type name\\[\\];' after it"),
    ("[list] uint a[], b[];\n", "declares 2 members"),
    ("[list] flat uint ids[];\n", "interpolation qualifier 'flat' is only legal"),
])
def test_a_list_that_isnt_one_name_of_any_number_is_refused(src, says):
    with pytest.raises(TlangAttributeError, match=says): ShaderProcessor('demo', src, strict=True)


def test_writes_to_a_lists_count_and_items_are_seen():
    head = _text("[list] uint ids[];\n")
    body = rewrite_list_counts('uint at = atomicAdd(ids.count, 1u); ids[at] = at;', ['ids'])
    (written,) = scan_writes(f'#version 460\n{head}void main() {{ {body} }}')[0].values()
    assert written == {'tlang_countids': True, 'ids': True}


# on the GPU

SHADER = """
struct Pair { uint a; vec3 b; };

[list] uint ids[];
[list] vec4 points[];
[list] Pair pairs[];
[buffer] uint plain[];
uniform int _wanted;

[compute(1)]
void restart() { ids.count = 0u; points.count = 0u; }

[compute(64)]
void append() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= uint(_wanted)) return;
    uint at = atomicAdd(ids.count, 1u);
    if (at < uint(ids.length())) ids[at] = i;
    at = atomicAdd(points.count, 1u);
    if (at < uint(points.length())) points[at] = vec4(i);
}

[compute(1)]
void seen() { plain[0] = ids.count; plain[1] = uint(ids.length()); }

[compute(1)]
void runaway() { ids.count = 0xFFFFFFF0u; }

[compute(1)]
void pair() { pairs[0] = Pair(pairs.count, vec3(1.0)); }
"""


@pytest.fixture
def k(gl_ctx, make_shader_dir, build_manager):
    yield build_manager(make_shader_dir({'main.tlang': SHADER}), version='460 core')


def _held(held: List, k, name: str = 'ids') -> tuple[int, list[int]]:
    # its count, and those of its items that it has room for, as whole numbers
    layout = k.layout(name)
    count = int(np.frombuffer(held.read(4), np.uint32)[0])
    items = np.frombuffer(held.read(), layout.dtype, offset=layout.size(0))[:min(count, held.capacity)]
    return count, sorted(int(item) for item in (items if items.ndim == 1 else items[:, 0]))


def _appending(k, held: List, points: List | None = None) -> Graph:
    graph = Graph()
    graph.bind(ids=held, points=points or List(k.layout('points'), capacity=ROOM))
    graph.dispatch(k.main.restart)
    graph.dispatch_for(k.main.append, N)
    return graph


@pytest.mark.gl
def test_a_lists_layout_has_its_count_first(k):
    ids, points, pairs = k.layout('ids'), k.layout('points'), k.layout('pairs')
    assert ids.offset('count') == 0 and ids.offset('ids') == ids.size(0) == 4 and ids.dtype == np.uint32
    assert points.size(0) == 16 and points.dtype == np.dtype((np.float32, (4,)))
    assert pairs.size(0) == 16 and pairs.dtype.names == ('a', 'b')


@pytest.mark.gl
def test_a_list_has_the_room_it_was_made_with(k):
    ids = List(k.layout('ids'), capacity=ROOM)
    assert ids.capacity == ROOM and ids.size == k.layout('ids').size(ROOM)
    assert repr(ids) == f"<List 'ids' of {ids.size} bytes>"


@pytest.mark.gl
def test_a_graph_grows_a_list_to_the_count_its_shaders_wrote(gl_ctx, k):
    ids, points = List(k.layout('ids'), capacity=ROOM), List(k.layout('points'), capacity=ROOM)
    graph = _appending(k, ids, points)

    held = []
    for _ in range(3):
        graph.launch(_wanted=N)
        gl_ctx.finish()
        held.append(_held(ids, k))
    # a launch copies its count, and the next grows the list by it
    assert [(count, len(items)) for count, items in held] == [(N, ROOM), (N, N), (N, N)]
    assert held[1][1] == list(range(N)) and ids.capacity >= N
    assert _held(points, k, 'points') == (N, list(range(N)))


@pytest.mark.gl
def test_a_list_keeps_what_it_held_when_a_graph_that_reads_it_grows_it(gl_ctx, k):
    ids = List(k.layout('ids'), capacity=ROOM)
    plain = Buffer(8)
    writer = _appending(k, ids)
    reader = Graph()
    reader.bind(ids=ids, plain=plain)
    reader.dispatch(k.main.seen)

    for _ in range(2):
        writer.launch(_wanted=N)
        gl_ctx.finish()
        reader.launch()
        gl_ctx.finish()
        count, room = np.frombuffer(plain.read(), np.uint32).tolist()
        assert count == N
    # the reader grew it, as only the writer copies the count
    assert room >= N


@pytest.mark.gl
def test_a_list_in_two_graphs_grows_once_either_sees_its_count(gl_ctx, k):
    ids = List(k.layout('ids'), capacity=ROOM)
    graphs = [_appending(k, ids), _appending(k, ids)]
    for _ in range(2):
        for graph in graphs: graph.launch(_wanted=N)
        gl_ctx.finish()
    assert _held(ids, k) == (N, list(range(N)))


@pytest.mark.gl
def test_a_list_grows_without_a_graph_when_asked(gl_ctx, k):
    ids = List(k.layout('ids'), capacity=ROOM)
    points = List(k.layout('points'), capacity=ROOM)
    grew = []
    for _ in range(3):
        k.main.restart.dispatch(ids=ids, points=points)
        k.main.append.dispatch_for(N, ids=ids, points=points, _wanted=N)
        grew.append(ids.grow())
        gl_ctx.finish()
    assert grew == [False, True, False] and _held(ids, k) == (N, list(range(N)))


@pytest.mark.gl
def test_a_list_grows_with_an_error_of_someone_elses_left_in_gl(gl_ctx, k):
    ids = List(k.layout('ids'), capacity=ROOM)
    k.main.append.dispatch_for(N, ids=ids, points=List(k.layout('points'), capacity=ROOM), _wanted=N)
    ids.grow()
    gl_ctx.finish()
    gl_function('glBindBuffer')(0xDEAD, 0)  # GL_INVALID_ENUM, left pending
    try: assert ids.grow()
    finally: gl_raw.drain_errors()


@pytest.mark.gl
def test_a_list_never_shrinks(gl_ctx, k):
    ids = List(k.layout('ids'), capacity=ROOM)
    graph = _appending(k, ids)
    for wanted in (N, N, 1, 1):
        graph.launch(_wanted=wanted)
        gl_ctx.finish()
    assert ids.capacity >= N and _held(ids, k) == (1, [0])


@pytest.mark.gl
def test_a_count_past_what_a_buffer_holds_says_how_to_fix_it(gl_ctx, k):
    graph = Graph()
    graph.bind(ids=List(k.layout('ids'), capacity=ROOM))
    graph.dispatch(k.main.runaway)
    graph.launch()
    gl_ctx.finish()
    says = "\\[list\\] 'ids' counted 4294967280 items, more than a buffer holds. Reset ids.count each frame"
    with pytest.raises(TlangError, match=says): graph.launch()


@pytest.mark.gl
def test_a_list_of_structs_reads_its_count(gl_ctx, k):
    pairs = List(k.layout('pairs'), capacity=1)
    pairs.write(np.array([7], np.uint32))
    k.main.pair.dispatch(pairs=pairs)
    item = np.frombuffer(pairs.read(), k.layout('pairs').dtype, offset=k.layout('pairs').size(0))[0]
    assert item['a'] == 7 and item['b'].tolist() == [1.0, 1.0, 1.0]


@pytest.mark.gl
def test_a_list_takes_only_a_lists_layout(k):
    with pytest.raises(TlangError, match="'plain' is not a \\[list\\], so a List can't hold it"):
        List(k.layout('plain'), capacity=ROOM)


@pytest.mark.gl
def test_a_list_is_released_with_copies_of_its_count_pending(k):
    ids = List(k.layout('ids'), capacity=ROOM)
    _appending(k, ids).launch(_wanted=N)
    ids.release()
    ids.release()
    with pytest.raises(TlangError, match='the List was released'): ids.grow()
