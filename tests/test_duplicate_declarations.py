# -------------------------------------------------------------
# @file          test_duplicate_declarations.py
# @description   GL-free tests for ShaderManager's cross-include
#                duplicate-declaration check: same-named top-level
#                consts/raw buffer-uniform blocks colliding
#                across a module's merged include closure. Covers the diamond
#                include graph, and comment-lookalike immunity.
# -------------------------------------------------------------

import logging

from types import SimpleNamespace

import pytest

from tlang.errors import TlangAttributeError
from tlang.compiler.shader_manager import ShaderManager

# for a build that fails before it links
NO_GL = SimpleNamespace(info={}, extensions=set())


def _build(make_shader_dir, files: dict, strict: bool = True):
    d = make_shader_dir(files)
    return ShaderManager(ctx=NO_GL, version='430 core', dir=str(d), strict=strict)


def test_duplicate_const_raises_naming_both_modules_and_lines(make_shader_dir):
    files = {
        'a.tlang': "const float EPSILON = 1e-6;\n",
        'b.tlang': "const float EPSILON = 2e-6;\n",
        'demo.tlang': "[include(a)]\n[include(b)]\n",
    }
    with pytest.raises(TlangAttributeError) as exc_info:
        _build(make_shader_dir, files)
    msg = str(exc_info.value)
    assert 'EPSILON' in msg
    assert 'a:1' in msg and 'b:1' in msg


def test_duplicate_raw_buffer_block_raises(make_shader_dir):
    files = {
        'a.tlang': "layout(std430) buffer Config { uint x; };\n",
        'b.tlang': "layout(std430) buffer Config { uint y; };\n",
        'demo.tlang': "[include(a)]\n[include(b)]\n",
    }
    with pytest.raises(TlangAttributeError) as exc_info:
        _build(make_shader_dir, files)
    msg = str(exc_info.value)
    assert 'Config' in msg
    assert 'a:1' in msg and 'b:1' in msg


def test_duplicate_raw_uniform_block_raises(make_shader_dir):
    files = {
        'a.tlang': "uniform Globals { float time; };\n",
        'b.tlang': "uniform Globals { float dt; };\n",
        'demo.tlang': "[include(a)]\n[include(b)]\n",
    }
    with pytest.raises(TlangAttributeError) as exc_info:
        _build(make_shader_dir, files)
    msg = str(exc_info.value)
    assert 'Globals' in msg
    assert 'a:1' in msg and 'b:1' in msg


@pytest.mark.parametrize('declared', ['const float EPSILON = 1.0;\n', 'buffer Globals { float time; };\n'])
def test_a_duplicate_after_a_function_raises(make_shader_dir, declared):
    files = {'a.tlang': 'void f() {\n}\n' + declared, 'b.tlang': declared, 'demo.tlang': '[include(a)]\n[include(b)]\n'}
    with pytest.raises(TlangAttributeError, match='twice: at a:3 and at b:1'):
        _build(make_shader_dir, files)


@pytest.mark.parametrize('declared', ['const float X = {};\n', 'float f() {{ return {}; }}\n'])
def test_the_branches_of_an_if_are_not_duplicates(make_shader_dir, declared):
    source = f'#ifdef FAST\n{declared.format(1.0)}#else\n{declared.format(2.0)}#endif\n'
    _build(make_shader_dir, {'a.tlang': source})  # must not raise


def test_a_function_s_own_constants_are_not_duplicates(make_shader_dir):
    body = 'void {}(const int n) {{\n    const int X = 1;\n}}\n'
    _build(make_shader_dir, {'a.tlang': body.format('f') + body.format('g')})  # must not raise


# ---------------------------------------------------------------------------
# diamond include graph: a shared dependency is visited once, never against itself
# ---------------------------------------------------------------------------

def test_diamond_include_graph_does_not_false_positive(make_shader_dir):
    files = {
        'common.tlang': "const float EPSILON = 1e-6;\n",
        'a.tlang': "[include(common)]\n",
        'b.tlang': "[include(common)]\n",
        'demo.tlang': "[include(a)]\n[include(b)]\n",
    }
    _build(make_shader_dir, files)  # must not raise


# ---------------------------------------------------------------------------
# comments/strings are masked out, same as every other scan in this codebase
# ---------------------------------------------------------------------------

def test_lookalike_declaration_inside_a_comment_does_not_trigger(make_shader_dir):
    files = {
        'a.tlang': "const float EPSILON = 1e-6;\n",
        'b.tlang': "// const float EPSILON = 2e-6;\n/* const float EPSILON = 3e-6; */\n",
        'demo.tlang': "[include(a)]\n[include(b)]\n",
    }
    _build(make_shader_dir, files)  # must not raise


# ---------------------------------------------------------------------------
# severity routing: strict=True hard-errors, strict=False warns and keeps building
# ---------------------------------------------------------------------------

def test_strict_false_warns_and_still_builds(make_shader_dir, caplog):
    files = {
        'a.tlang': "const float SCALE = 2.0;\n",
        'b.tlang': "const float SCALE = 3.0;\n",
        'demo.tlang': "[include(a)]\n[include(b)]\n",
    }
    with caplog.at_level(logging.WARNING):
        sm = _build(make_shader_dir, files, strict=False)  # must not raise

    assert sm['demo'] is not None
    assert sm['a'] is not None
    assert any('SCALE' in rec.message for rec in caplog.records)
