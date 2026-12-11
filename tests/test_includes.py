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

[shader('compute'), numthreads(1)]
void cs() { result = quarter(8.0); }
"""


def test_an_included_function_runs(gl_ctx, build_manager, make_shader_dir):
    manager = build_manager(make_shader_dir({'lib.tlang': LIB, 'main.tlang': MAIN}), keep_sources=True)
    kernel = manager.get_shader('main').get_kernel('cs')
    out = gl_ctx.buffer(reserve=4)
    kernel.bind(Out=out)
    kernel.dispatch(1)
    assert struct.unpack('f', out.read())[0] == 2.0

    assert 'unused' not in manager.get_shader('main').get_source('cs')
    assert 'Unread' not in kernel.bindings
    out.release()


def test_glsls_own_function_is_not_an_includes(gl_ctx, make_shader_dir):
    from tlang import ShaderManager

    d = make_shader_dir({
        'lib.tlang': 'float mix(float a) { return a; }\n',
        'demo.tlang': """[include('lib')]
layout(std430) buffer Out { float o[]; };
[shader('compute')]
[numthreads(1, 1, 1)]
void cs() { o[0] = mix(1.0, 3.0, 0.5); }
""",
    })
    assert ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d))['demo'].get_kernel('cs')
