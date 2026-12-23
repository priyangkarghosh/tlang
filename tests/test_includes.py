# -------------------------------------------------------------
# @file          test_includes.py
# @description   Including a module makes its functions callable.
# -------------------------------------------------------------

import struct

import pytest
import tlang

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


STAGES = """\
[varyings]
struct Corner { vec2 uv; };

uniform float size = 1.0;
vec2 corner(int i) { return vec2(i & 1, i >> 1); }

[vertex] [out(Corner)]
void quad() { uv = corner(gl_VertexID); gl_Position = vec4((uv * 2.0 - 1.0) * size, 0.0, 1.0); }
"""

RED = """\
[include(stages)]
[program('red', vertex='quad', fragment='red', shape='triangle_strip')]

[fragment] [in(Corner)] [glsl(out vec4 colour;)]
void red() { colour = vec4(uv.x >= 0.0 ? 1.0 : 0.0, 0.0, 0.0, 1.0); }
"""

OWN = """
[vertex] [out(Corner)]
void quad() { uv = vec2(0.0); gl_Position = vec4(corner(gl_VertexID) - 1.0, 0.0, 1.0); }
"""


def test_a_program_uses_an_includes_stage(gl_ctx, build_manager, make_shader_dir, caplog):
    blue = RED.replace('red', 'blue').replace('1.0 : 0.0, 0.0, 0.0', '0.0 : 0.0, 0.0, 1.0')
    shaders = build_manager(make_shader_dir({'stages.tlang': STAGES, 'red.tlang': RED, 'blue.tlang': blue}))
    for name, colour in ('red', [255, 0, 0, 255]), ('blue', [0, 0, 255, 255]):
        target = tlang.Texture((4, 4), 'rgba8')
        shaders[name].pipelines[name].rasterize(4, to=target, size=1.0)
        assert target.read() == bytes(colour) * 16
        target.release()
        assert shaders[name].pipelines[name].stages == {'vertex': 'quad', 'fragment': name}
    assert not [r for r in caplog.records if "'quad' has stage" in r.getMessage()]


def test_a_programs_own_stage_hides_an_includes(gl_ctx, build_manager, make_shader_dir):
    shaders = build_manager(make_shader_dir({'stages.tlang': STAGES, 'red.tlang': RED + OWN}))
    target = tlang.Texture((4, 4), 'rgba8')
    shaders.red.red.rasterize(4, to=target, clear=True)
    assert target.read()[::4].count(255) == 4  # its lower left quarter
    target.release()


def test_a_stage_in_two_includes_is_ambiguous(gl_ctx, make_shader_dir):
    other = STAGES.replace('Corner', 'Other').replace('size', 'scale').replace('corner', 'cornerOf')
    files = {'stages.tlang': STAGES, 'other.tlang': other, 'red.tlang': '[include(other)]\n' + RED}
    with pytest.raises(tlang.TlangError, match=r"vertex='quad' is ambiguous.*at \w+:\d+ and \w+:\d+"):
        tlang.ShaderManager(make_shader_dir(files), cache=False)


def test_an_include_may_replace_one_of_glsls_functions(gl_ctx, build_manager, make_shader_dir, caplog):
    lib = 'float mix(float a, float b, float t) { return 7.0; }\n'
    main = MAIN.replace('quarter(8.0)', 'mix(1.0, 2.0, 0.5)')
    out = gl_ctx.buffer(reserve=4)
    build_manager(make_shader_dir({'lib.tlang': lib, 'main.tlang': main})).main.cs.dispatch(1, Out=out)
    assert struct.unpack('f', out.read())[0] == 7.0
    assert any("'mix' is used instead of GLSL's own" in r.message for r in caplog.records)
    out.release()
