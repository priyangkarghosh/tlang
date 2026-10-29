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
