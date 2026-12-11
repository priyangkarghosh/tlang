# -------------------------------------------------------------
# @file          test_includes.py
# @description   Including a module makes its functions callable.
# -------------------------------------------------------------

import struct

import pytest

pytestmark = pytest.mark.gl

LIB = """\
layout(std430) buffer Unread { float unread[]; };
float half_(float v) { return v * 0.5; }
float quarter(float v) { return half_(half_(v)); }
float unused() { return unread[0]; }
"""

MAIN = """\
[include(lib)]
layout(std430) buffer Out { float result; };

[compute(1)]
void cs() { result = quarter(8.0); }
"""


def test_an_included_function_runs(gl_ctx, build_manager, make_shader_dir):
    manager = build_manager(make_shader_dir({'lib.tlang': LIB, 'main.tlang': MAIN}), keep_sources=True)
    kernel = manager['main'].kernels['cs']
    out = gl_ctx.buffer(reserve=4)
    kernel.bind(Out=out)
    kernel.dispatch(1)
    assert struct.unpack('f', out.read())[0] == 2.0

    assert 'unused' not in manager['main'].sources['cs']
    assert 'Unread' not in kernel.bindings
    out.release()


def test_an_include_may_replace_one_of_glsls_functions(gl_ctx, build_manager, make_shader_dir, caplog):
    lib = 'float mix(float a, float b, float t) { return 7.0; }\n'
    main = MAIN.replace('quarter(8.0)', 'mix(1.0, 2.0, 0.5)')
    out = gl_ctx.buffer(reserve=4)
    build_manager(make_shader_dir({'lib.tlang': lib, 'main.tlang': main})).main.cs.dispatch(1, Out=out)
    assert struct.unpack('f', out.read())[0] == 7.0
    assert any("'mix' is used instead of GLSL's own" in r.message for r in caplog.records)
    out.release()
