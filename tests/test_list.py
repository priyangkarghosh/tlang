# -------------------------------------------------------------
# @file          test_list.py
# @description   `[list] Type name[];`: its GLSL, `name.count`, and a List that a Graph grows to its count.
# -------------------------------------------------------------

import numpy as np
import pytest

from tlang import Graph, List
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
[list] uint ids[];
[buffer] uint plain[];
uniform int _wanted;

[compute(1)]
void restart() { ids.count = 0u; }

[compute(1)]
void mark() { plain[0] = 1u; }

[compute(64)]
void append() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= uint(_wanted)) return;
    uint at = atomicAdd(ids.count, 1u);
    if (at < uint(ids.length())) ids[at] = i;
}
"""


@pytest.fixture
def k(gl_ctx, make_shader_dir, build_manager):
    yield build_manager(make_shader_dir({'main.tlang': SHADER}), version='460 core')


def _held(ids: List, k) -> tuple[int, list[int]]:
    # its count, and the items it has room for of those
    count = int(np.frombuffer(ids.read(4), np.uint32)[0])
    items = np.frombuffer(ids.read(), np.uint32, offset=k.layout('ids').size(0))
    return count, sorted(items[:min(count, ids.capacity)].tolist())


@pytest.mark.gl
def test_a_lists_layout_has_its_count_first(k):
    layout = k.layout('ids')
    assert layout.offset('count') == 0 and layout.offset('ids') == layout.size(0)
    assert layout.dtype == np.uint32


@pytest.mark.gl
def test_a_list_has_the_room_it_was_made_with(k):
    ids = List(k.layout('ids'), ROOM)
    assert ids.capacity == ROOM and ids.size == k.layout('ids').size(ROOM)
    assert repr(ids) == f"<List 'ids' of {ids.size} bytes>"


@pytest.mark.gl
def test_a_graph_grows_a_list_to_the_count_its_shaders_wrote(gl_ctx, k):
    ids = List(k.layout('ids'), ROOM)
    graph = Graph()
    graph.bind(ids=ids)
    graph.dispatch(k.main.restart)
    graph.dispatch_for(k.main.append, N)

    held = []
    for _ in range(3):
        graph.launch(_wanted=N)
        gl_ctx.finish()
        held.append(_held(ids, k))
    # the count is read the launch after it is written, and the list grown at the next
    assert [(count, len(items)) for count, items in held] == [(N, ROOM), (N, ROOM), (N, N)]
    assert held[2][1] == list(range(N)) and ids.capacity >= N


@pytest.mark.gl
def test_a_list_in_two_graphs_grows_once_either_sees_its_count(gl_ctx, k):
    ids = List(k.layout('ids'), ROOM)
    graphs = [Graph(), Graph()]
    for graph in graphs:
        graph.bind(ids=ids)
        graph.dispatch(k.main.restart)
        graph.dispatch_for(k.main.append, N)

    for _ in range(3):
        for graph in graphs: graph.launch(_wanted=N)
        gl_ctx.finish()
    assert _held(ids, k) == (N, list(range(N)))


@pytest.mark.gl
def test_a_list_grows_without_a_graph_when_asked(gl_ctx, k):
    ids = List(k.layout('ids'), ROOM)
    grew = []
    for _ in range(3):
        grew.append(ids.grow())
        k.main.restart.dispatch(ids=ids)
        k.main.append.dispatch_for(N, ids=ids, _wanted=N)
        gl_ctx.finish()
    assert grew == [False, False, True] and _held(ids, k) == (N, list(range(N)))


@pytest.mark.gl
def test_a_list_never_shrinks(gl_ctx, k):
    ids = List(k.layout('ids'), ROOM)
    graph = Graph()
    graph.bind(ids=ids)
    graph.dispatch(k.main.restart)
    graph.dispatch_for(k.main.append, N)
    for wanted in (N, N, N, 1, 1, 1):
        graph.launch(_wanted=wanted)
        gl_ctx.finish()
    assert ids.capacity >= N and _held(ids, k) == (1, [0])


@pytest.mark.gl
def test_a_list_takes_only_a_lists_layout(k):
    with pytest.raises(TlangError, match="'plain' is not a \\[list\\], so a List can't hold it"):
        List(k.layout('plain'), ROOM)


@pytest.mark.gl
def test_a_released_list_says_so(k):
    ids = List(k.layout('ids'), ROOM)
    ids.release()
    ids.release()
    with pytest.raises(TlangError, match='the List was released'): ids.grow()
