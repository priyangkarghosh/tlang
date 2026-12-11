# -------------------------------------------------------------
# @file          test_pipeline_validation.py
# @description   GL-free regression tests for
#                ShaderProcessor._process_program_attr -- every
#                [program(...)] misuse must produce a specific,
#                readable diagnostic, never an opaque KeyError.
# -------------------------------------------------------------

import pytest

from tlang.errors import TlangAttributeError
from tlang.compiler.shader_processor import ShaderProcessor


FUNCS_SRC = (
    "[vertex]\n"
    "void vs() {\n    int x = 0;\n}\n"
    "\n"
    "[fragment]\n"
    "void fs() {\n    int x = 0;\n}\n"
    "\n"
    "[compute(1)]\n"
    "void cs() {\n    int x = 0;\n}\n"
    "\n"
    "[tess_control(vertices=3)]\n"
    "void tc() {\n    int x = 0;\n}\n"
    "\n"
    "[tess_eval]\n"
    "void te() {\n    int x = 0;\n}\n"
)


def test_program_missing_vertex_stage_raises():
    src = f"[program('p', fragment='fs')]\n{FUNCS_SRC}"
    with pytest.raises(TlangAttributeError) as exc_info:
        ShaderProcessor('t', src)
    assert 'vertex' in str(exc_info.value)


@pytest.mark.parametrize('body', [
    '[compute]\nvoid k() {}\n[compute]\nvoid k() {}\n',
    '#if A\n[compute]\nvoid k() {}\n#else\n[compute]\nvoid k() {}\n#endif\n',
])
def test_two_stages_cannot_have_one_name(body):
    with pytest.raises(TlangAttributeError, match=r"^demo:\d: 'k' is two stages, at demo:\d and at demo:\d"):
        ShaderProcessor('demo', body)


def test_a_program_cannot_have_a_kernels_name():
    with pytest.raises(TlangAttributeError, match="Program 'cs' has the name of a kernel"):
        ShaderProcessor('demo', FUNCS_SRC + "[program('cs', vertex='vs', fragment='fs')]\n")


def test_program_nonexistent_entry_point_raises():
    src = f"[program('p', vertex='nope', fragment='fs')]\n{FUNCS_SRC}"
    with pytest.raises(TlangAttributeError) as exc_info:
        ShaderProcessor('t', src)
    assert 'nope' in str(exc_info.value)


def test_program_wrong_stage_for_slot_raises():
    """'cs' is a compute function; naming it in the vertex= slot is a
    stage mismatch, not merely an unknown/missing function."""
    src = f"[program('p', vertex='cs', fragment='fs')]\n{FUNCS_SRC}"
    with pytest.raises(TlangAttributeError) as exc_info:
        ShaderProcessor('t', src)
    msg = str(exc_info.value)
    assert 'cs' in msg
    assert 'vert' in msg


def test_program_unknown_kwarg_raises():
    src = f"[program('p', vertex='vs', fragment='fs', foo='bar')]\n{FUNCS_SRC}"
    with pytest.raises(TlangAttributeError) as exc_info:
        ShaderProcessor('t', src)
    msg = str(exc_info.value)
    assert 'foo' in msg
    assert 'unknown' in msg.lower()


def test_program_comp_kwarg_rejected_as_dispatched_not_linked():
    """Compute shaders are dispatched via a kernel, never linked into a
    [program(...)] -- naming one must be rejected outright."""
    src = f"[program('p', vertex='vs', fragment='fs', compute='cs')]\n{FUNCS_SRC}"
    with pytest.raises(TlangAttributeError) as exc_info:
        ShaderProcessor('t', src)
    msg = str(exc_info.value)
    assert "unknown stage or setting 'compute'" in msg


def test_program_tesc_without_tese_rejected():
    src = f"[program('p', vertex='vs', fragment='fs', tess_control='tc')]\n{FUNCS_SRC}"
    with pytest.raises(TlangAttributeError) as exc_info:
        ShaderProcessor('t', src)
    msg = str(exc_info.value)
    assert 'tess_control' in msg
    assert 'tess_eval' in msg


def test_program_tese_without_tesc_is_legal():
    """tese-alone is legal in GL 4.x (patch size comes from
    glPatchParameteri) -- this combination must NOT raise."""
    src = f"[program('p', vertex='vs', fragment='fs', tess_eval='te')]\n{FUNCS_SRC}"
    proc = ShaderProcessor('t', src)
    assert 'p' in proc.programs


def test_multiple_broken_programs_report_all_problems():
    """strict=True must raise ONE error naming every broken program, not
    stop at the first."""
    src = (
        "[program('p1', fragment='fs')]\n"          # missing vertex
        "[program('p2', vertex='vs', fragment='fs', bogus='x')]\n"  # unknown kwarg
        f"{FUNCS_SRC}"
    )
    with pytest.raises(TlangAttributeError) as exc_info:
        ShaderProcessor('t', src)
    msg = str(exc_info.value)
    assert 'p1' in msg and 'vertex' in msg
    assert 'p2' in msg and 'bogus' in msg


def test_strict_false_downgrades_broken_program_to_warning():
    src = f"[program('p', fragment='fs')]\n{FUNCS_SRC}"  # missing vertex
    proc = ShaderProcessor('t', src, strict=False)  # must not raise
    assert 'p' not in proc.programs
