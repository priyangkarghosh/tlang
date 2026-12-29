# -------------------------------------------------------------
# @file          test_extension_groups.py
# @description   Regression tests for EXTENSION_GROUPS['int64'] (U8): NVIDIA
#                gates the 64-bit atomic builtin overloads behind
#                GL_NV_gpu_shader5, not behind any extension whose name says
#                "atomic_int64", so the group must include it.
#
#                Split into a GL-free tier (group membership, and expansion
#                through [extend(...)] -- pure text/regex processing, no GL
#                context needed) and a GL-marked tier (the real compile-time
#                regression: a compute shader actually using the atomic on a
#                live driver).
# -------------------------------------------------------------

import struct

import pytest

from tlang.errors import TlangAttributeError
from tlang.shader_utils import EXTENSION_GROUPS, subgroup_extensions
from tlang.compiler.shader_processor import ShaderProcessor


def test_int64_group_includes_nv_gpu_shader5():
    """Regression for U8: without GL_NV_gpu_shader5, atomicCompSwap on a
    uint64_t in an SSBO fails to compile on NVIDIA with a misleading
    "unable to find compatible overloaded function" error that reads like
    a hardware limitation. See the comment above the group in
    shader_utils.py for the verified repro."""
    assert 'GL_NV_gpu_shader5' in EXTENSION_GROUPS['int64']


def test_int64_group_still_has_the_originally_named_extensions():
    """Guard against U8's fix accidentally dropping members instead of
    adding one."""
    for ext in (
        'GL_ARB_gpu_shader_int64',
        'GL_EXT_shader_atomic_int64',
        'GL_KHR_shader_atomic_int64',
        'GL_NV_shader_atomic_int64',
    ):
        assert ext in EXTENSION_GROUPS['int64']


def test_extend_expands_int64_group_into_enable_lines():
    """[extend(int64)] must resolve the group alias into every one of its
    member extensions, each tagged ' : enable'."""
    proc = ShaderProcessor('m', "[extend(int64)]\n")
    expected = {ext + ' : enable' for ext in EXTENSION_GROUPS['int64']}
    assert proc.ext == expected


def test_unknown_token_passes_through_unmapped():
    """A token that isn't a known group name is treated as a literal
    extension name rather than silently dropped."""
    proc = ShaderProcessor('m', "[extend(GL_SOME_MADE_UP_EXTENSION)]\n")
    assert proc.ext == {'GL_SOME_MADE_UP_EXTENSION : enable'}


def test_a_name_that_is_neither_is_an_error():
    with pytest.raises(TlangAttributeError, match="m:2: .*'int46' is neither.*Did you mean 'int64'"):
        ShaderProcessor('m', "\n[extend(int46)]\n")


@pytest.mark.parametrize('code, extensions', [
    ('subgroupAdd(x) + subgroupExclusiveMax(y);', ['arithmetic']),
    ('if (subgroupElect()) x = gl_SubgroupID;', ['basic']),
    ('subgroupAll(x); subgroupAllEqual(y);', ['vote']),
    ('subgroupBallotBitCount(subgroupBallot(x)); gl_SubgroupLtMask;', ['ballot']),
    ('subgroupShuffle(x, y); subgroupShuffleUp(x, 1u);', ['shuffle', 'shuffle_relative']),
    ('subgroupClusteredAdd(x, 4u); subgroupQuadSwapDiagonal(x);', ['clustered', 'quad']),
    ('subgroupTotals[i] = x; mySubgroupAdd(y);', []),
])
def test_subgroup_functions_need_their_extensions(code, extensions):
    assert subgroup_extensions(code) == [f'GL_KHR_shader_subgroup_{name}' for name in extensions]


SUBGROUP_SRC = """\
layout(std430) buffer Out { uint total; uint plain; };

[compute(32)]
void cs_subgroup() { uint n = subgroupAdd(1u); if (subgroupElect()) atomicAdd(total, n); }

[compute]
void cs_plain() { plain = 1u; }
"""


@pytest.mark.gl
def test_a_kernel_with_subgroup_functions_builds(gl_ctx, build_manager, make_shader_dir):
    if 'GL_KHR_shader_subgroup' not in gl_ctx.extensions: pytest.skip('no subgroups')
    sm = build_manager(make_shader_dir({'m.tlang': SUBGROUP_SRC}), keep_sources=True)
    assert 'GL_KHR_shader_subgroup' not in sm['m'].sources['cs_plain']
    out = gl_ctx.buffer(bytes(8))
    sm.m.cs_subgroup.dispatch(1, Out=out)
    assert struct.unpack('2I', out.read()) == (32, 0)


# ---------------------------------------------------------------------------
# GL-marked: the real regression -- this must FAIL if GL_NV_gpu_shader5 is
# ever removed from the int64 group again.
# ---------------------------------------------------------------------------

ATOMIC_INT64_SRC = '''\
[extend(int64)]

layout(std430) buffer CounterBuf { uint64_t counter[]; };

[compute(1)]
void cs_atomic_swap() {
    atomicCompSwap(counter[0], 0ul, 42ul);
}
'''


@pytest.mark.gl
def test_int64_atomic_compswap_compiles(gl_ctx, make_shader_dir):
    """The actual U8 regression: a compute shader using [extend(int64)] and
    atomicCompSwap on a uint64_t in an SSBO must compile. This fails with
    driver error C1115 ("unable to find compatible overloaded function")
    if GL_NV_gpu_shader5 is missing from the int64 group -- skip (not fail)
    on a driver that genuinely lacks the needed extensions, so this stays
    CI-safe on non-NVIDIA hardware."""
    needed = {'GL_NV_gpu_shader5', 'GL_ARB_gpu_shader_int64'}
    missing = needed - gl_ctx.extensions
    if missing:
        pytest.skip(f"GPU/driver lacks required extension(s): {sorted(missing)}")

    from tlang import ShaderManager

    d = make_shader_dir({'atomic64.tlang': ATOMIC_INT64_SRC})
    sm = ShaderManager(ctx=gl_ctx, version='450 core', dir=str(d))
    shader = sm['atomic64']
    assert shader is not None

    kernel = shader.kernels['cs_atomic_swap']
    buf = gl_ctx.buffer(reserve=8)
    kernel.bind(CounterBuf=buf)
    kernel.dispatch(1, 1, 1)  # must not raise -- proves it actually compiled and ran
