# -------------------------------------------------------------
# @file          test_stable_binding_indices.py
# @description   SSBO blocks get a context-wide index from their preference rank, so one name
#                sits on one index in every artifact; names ranked past the binding-index
#                ceiling share the top indices; an explicit pin is never moved.
# -------------------------------------------------------------

from types import SimpleNamespace

from tlang.compiler.binding_registry import BindingRegistry
from tlang.shader_stages import ShaderStage

SRC_AB = 'layout(std430) buffer A { uint a[]; };\nlayout(std430) buffer B { uint b[]; };\n'
SRC_BC = 'layout(std430) buffer B { uint b[]; };\nlayout(std430) buffer C { uint c[]; };\n'
SRC_C = 'layout(std430) buffer C { uint c[]; };\n'


def _ctx(limit):
    return SimpleNamespace(info={
        'GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS': limit,
        'GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS': 64,
        'GL_MAX_UNIFORM_BUFFER_BINDINGS': 8,
        'GL_MAX_COMPUTE_UNIFORM_BLOCKS': 8,
    })


def _canon(ctx, src, rank):
    _, ssbo, _ = BindingRegistry.allocate_artifact(ctx, 'art', {ShaderStage.COMP: src}, rank)
    return ssbo


def test_a_name_keeps_its_index_across_artifacts():
    rank = {'A': 0, 'B': 1, 'C': 2}
    ctx = _ctx(16)
    assert _canon(ctx, SRC_AB, rank) == {'A': 0, 'B': 1}
    assert _canon(ctx, SRC_BC, rank) == {'B': 1, 'C': 2}
    assert _canon(ctx, SRC_C, rank) == {'C': 2}


def test_a_rank_past_the_ceiling_counts_down_from_the_top_and_clashes_fall_back():
    rank = {'A': 0, 'B': 1, 'C': 2}
    ctx = _ctx(2)
    canon = _canon(ctx, SRC_BC, rank)
    assert canon['B'] == 1
    assert canon['C'] == 0
    assert len(set(canon.values())) == len(canon)


def test_an_explicit_pin_is_not_moved_and_displaces_the_rank_index():
    rank = {'A': 0, 'B': 1}
    src = 'layout(std430, binding = 1) buffer A { uint a[]; };\nlayout(std430) buffer B { uint b[]; };\n'
    canon = _canon(_ctx(16), src, rank)
    assert canon['A'] == 1
    assert canon['B'] != 1


def _blocks(*names, pin=None):
    pin = pin or {}
    out = []
    for n in names:
        args = 'std430, binding = %d' % pin[n] if n in pin else 'std430'
        out.append('layout(%s) buffer %s { uint %s[]; };' % (args, n, n.lower()))
    return ''.join(line + chr(10) for line in out)


def test_wrap_formula_without_a_clash():
    assert _canon(_ctx(2), SRC_C, {'A': 0, 'B': 1, 'C': 2}) == {'C': 1}
    assert _canon(_ctx(4), _blocks('D'), {'A': 0, 'B': 1, 'C': 2, 'D': 4}) == {'D': 3}


def test_rank_beyond_twice_the_ceiling_wraps_modulo():
    rank = {n: i for i, n in enumerate('ABCDEFG')}
    ctx = _ctx(2)
    assert _canon(ctx, _blocks('E'), rank) == {'E': 1}  # rank 4: 2 - 1 - (4 - 2) % 2 = 1
    assert _canon(ctx, _blocks('F'), rank) == {'F': 0}  # rank 5: 2 - 1 - (5 - 2) % 2 = 0
    assert _canon(ctx, _blocks('G'), rank) == {'G': 1}  # rank 6


def test_an_unranked_name_takes_the_lowest_free_index_beside_ranked_ones():
    canon = _canon(_ctx(16), _blocks('A', 'Zed', 'B'), {'A': 0, 'B': 1})
    assert canon['A'] == 0 and canon['B'] == 1
    assert canon['Zed'] == 2


def test_a_pin_equal_to_a_ranked_blocks_rank_index_displaces_that_block():
    rank = {'A': 0, 'B': 1, 'C': 2}
    canon = _canon(_ctx(16), _blocks('A', 'B', 'C', pin={'C': 0}), rank)
    assert canon['C'] == 0
    assert canon['B'] == 1
    assert canon['A'] not in (0, 1)
    assert len(set(canon.values())) == 3


def test_a_pinned_block_that_is_itself_ranked_keeps_its_pin():
    rank = {'A': 0, 'B': 1}
    canon = _canon(_ctx(16), _blocks('A', 'B', pin={'B': 0}), rank)
    assert canon == {'B': 0, 'A': 1}


def test_the_same_sources_in_any_order_give_the_same_indices():
    rank = {n: i for i, n in enumerate('ABCDE')}
    names = list('EDC')
    first = _canon(_ctx(3), _blocks(*names), rank)
    second = _canon(_ctx(3), _blocks(*reversed(names)), rank)
    third = _canon(_ctx(3), _blocks(*sorted(names)), rank)
    assert first == second == third
    assert len(set(first.values())) == len(first)
    assert all(0 <= i < 3 for i in first.values())
