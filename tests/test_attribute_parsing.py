# -------------------------------------------------------------
# @file          test_attribute_parsing.py
# @description   GL-free regression tests for AttributeManager /
#                attribute_registry / attribute_handlers: attribute
#                block splitting, typed-arg coercion, stage validation,
#                and the existing attribute syntaxes.
#
#                Every test in this file constructs a `ShaderProcessor`
#                directly -- no GL context involved anywhere.
# -------------------------------------------------------------

import logging

import pytest

from tlang.frontend.attribute_manager import AttributeManager
from tlang.errors import SourceLocation, TlangAttributeError, TlangSyntaxError
from tlang.frontend.attribute_registry import Diagnostics
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.shader_stages import ShaderStage


# ---------------------------------------------------------------------------
# AttributeManager.split_attr_block -- low-level splitting
# ---------------------------------------------------------------------------

def test_parameterless_attribute_parses():
    """Regression: the attribute regex used to REQUIRE parentheses, so a
    bare attribute like `export` (no args at all) silently no-oped --
    split_attr_block('export') returned [] instead of one Attribute."""
    attrs = AttributeManager.split_attr_block('export')
    assert len(attrs) == 1
    assert attrs[0].name == 'export'
    assert attrs[0].args == []
    assert attrs[0].kwargs == {}


def test_split_attr_block_multiple_attrs_with_args():
    attrs = AttributeManager.split_attr_block("compute(256, 1, 1), shared(uint x)")
    assert [a.name for a in attrs] == ['compute', 'shared']
    assert attrs[0].args == ['256', '1', '1']


# ---------------------------------------------------------------------------
# Typed-arg coercion: the 'false' / '0' truthy-string class of bug
# ---------------------------------------------------------------------------

def test_frag_early_tests_false_emits_no_qualifier():
    """Regression: the string 'false' was truthy, so [fragment(early_tests=false)]
    silently turned the feature ON instead of off."""
    src = (
        "[fragment(early_tests=false)]\n"
        "void fs_main() {\n"
        "    int x = 0;\n"
        "}\n"
    )
    proc = ShaderProcessor('t', src)
    fn = proc.funcs.items[0]
    assert not any('early_fragment_tests' in c for c in fn.config)


def test_frag_early_tests_true_emits_qualifier():
    src = (
        "[fragment(early_tests=true)]\n"
        "void fs_main() {\n"
        "    int x = 0;\n"
        "}\n"
    )
    proc = ShaderProcessor('t', src)
    fn = proc.funcs.items[0]
    assert any('early_fragment_tests' in c for c in fn.config)


def test_tesc_vertices_zero_emits_nothing():
    """Regression: the string '0' was truthy, so [tess_control(vertices=0)] emitted
    `layout(vertices = 0) out;` -- invalid GLSL (must be > 0 if present)."""
    src = (
        "[tess_control(vertices=0)]\n"
        "void tc_main() {\n"
        "    int x = 0;\n"
        "}\n"
    )
    proc = ShaderProcessor('t', src)
    fn = proc.funcs.items[0]
    assert not any('vertices' in c for c in fn.config)


def test_tesc_vertices_three_emits_layout():
    src = (
        "[tess_control(vertices=3)]\n"
        "void tc_main() {\n"
        "    int x = 0;\n"
        "}\n"
    )
    proc = ShaderProcessor('t', src)
    fn = proc.funcs.items[0]
    assert any('layout(vertices = 3) out;' == c for c in fn.config)


# ---------------------------------------------------------------------------
# Stage validation / unknown-name diagnostics
# ---------------------------------------------------------------------------

def test_the_arguments_of_another_stage_are_refused():
    with pytest.raises(TlangAttributeError, match=r"t:1: \[geometry\].*spacing"):
        ShaderProcessor('t', "[geometry(spacing='equal_spacing')]\nvoid gs_main() {}\n")


def test_unknown_attribute_suggests_close_match():
    """Regression target: an unknown attribute name should raise with a
    did-you-mean suggestion, not an opaque failure."""
    src = (
        "[comptue(64)]\n"
        "void cs_main() {\n"
        "    int x = 0;\n"
        "}\n"
    )
    with pytest.raises(TlangAttributeError) as exc_info:
        ShaderProcessor('t', src)
    msg = str(exc_info.value)
    assert "Did you mean 'compute'" in msg


def test_a_function_has_one_stage():
    with pytest.raises(TlangAttributeError, match="t:2: 'cs_main' is already a compute stage"):
        ShaderProcessor('t', "[compute(64)]\n[compute(32)]\nvoid cs_main() {}\n")


# ---------------------------------------------------------------------------
# Syntax
# ---------------------------------------------------------------------------

def test_a_stage_attribute_sets_the_stage():
    src = "[vertex]\nvoid vs_main() {\n    int x = 0;\n}\n"
    proc = ShaderProcessor('t', src)
    assert proc.funcs.items[0].stage == ShaderStage.VERT


def test_compute_sets_the_stage_and_the_size():
    src = "[compute(256)]\nvoid cs_main() {\n    int x = 0;\n}\n"
    proc = ShaderProcessor('t', src)
    fn = proc.funcs.items[0]
    assert fn.stage == ShaderStage.COMP
    assert any('local_size_x = 256' in c for c in fn.config)


def test_multiline_glsl():
    src = (
        "[fragment]\n"
        "[glsl(\n"
        "    out vec4 fragColor;\n"
        "    uniform float time;\n"
        ")]\n"
        "void fs_main() {\n"
        "    fragColor = vec4(time);\n"
        "}\n"
    )
    proc = ShaderProcessor('t', src)
    fn = proc.funcs.items[0]
    joined = '\n'.join(fn.config)
    assert 'out vec4 fragColor;' in joined
    assert 'uniform float time;' in joined


def test_define_with_brackets_untouched_by_attribute_scanner():
    src = "#define IDX(i) data[i]\nvoid main_fn() {\n    int x = 0;\n}\n"
    proc = ShaderProcessor('t', src)
    out = ''.join(line.data for _, line in sorted(proc.src_map.items()))
    assert '#define IDX(i) data[i]' in out


# --- malformed attribute blocks are diagnosed, not silently dropped ---

@pytest.mark.parametrize("block,fragment", [
    ("compute(8",                     "missing ')'"),
    ("compute(1))",                   "unexpected ')'"),
    ("vertex, compute(8",  "missing ')'"),
])
def test_unbalanced_attribute_block_raises(block, fragment):
    """A malformed block used to yield [] silently, so the build 'succeeded'
    with no kernels even under strict=True."""
    with pytest.raises(TlangSyntaxError) as exc:
        AttributeManager.split_attr_block(block)
    assert fragment in str(exc.value)
    assert block.strip() in str(exc.value)


@pytest.mark.parametrize("block", ["!!!", "compute(8) junk", "foo bar"])
def test_unparseable_attribute_raises(block):
    with pytest.raises(TlangSyntaxError):
        AttributeManager.split_attr_block(block)


def test_digit_prefixed_name_parses_then_fails_as_unknown():
    """`1compute` is a syntactically valid name, so it parses here and is caught
    downstream by the registry, which offers a did-you-mean."""
    attrs = AttributeManager.split_attr_block("1compute(8)")
    assert [a.name for a in attrs] == ["1compute"]


@pytest.mark.parametrize("block,count", [
    ("vertex", 1),
    ("compute(64)", 1),
    ("compute, shared(uint x)", 2),
    ("compute(BLOCK_SIZE)", 1),
    ("program('d', vertex='vs', fragment='fs')", 1),
    ("glsl(\n  out vec4 c;\n)", 1),
    ("", 0),
])
def test_valid_attribute_blocks_still_parse(block, count):
    assert len(AttributeManager.split_attr_block(block)) == count


def test_malformed_block_reports_location_and_honours_strict(caplog):
    """With a Diagnostics collector, strict=False logs instead of raising."""
    loc = SourceLocation("demo", 7)
    with pytest.raises(TlangSyntaxError) as exc:
        AttributeManager.split_attr_block("compute('x'", loc, Diagnostics(strict=True))
    assert "demo:7" in str(exc.value)

    with caplog.at_level(logging.ERROR):
        out = AttributeManager.split_attr_block("compute('x'", loc, Diagnostics(strict=False))
    assert out == []
    assert "demo:7" in caplog.text
