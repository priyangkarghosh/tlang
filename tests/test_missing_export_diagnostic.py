# -------------------------------------------------------------
# @file          test_missing_export_diagnostic.py
# @description   A call to a function that needs an [export()] is an error that names it.
# -------------------------------------------------------------

import pytest

from tlang.errors import TlangAttributeError, TlangError

pytestmark = pytest.mark.gl


# the call is in every kernel's source, before the function would be
SAME_FILE_SRC = """\
float boundaryFriction(float v) {
    return v * 0.5;
}

float friction = boundaryFriction(1.0);

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_dynamics() {
    float f = friction;
}
"""

EXPORTED_SRC = """\
[export]
float boundaryFriction(float v) {
    return v * 0.5;
}

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_dynamics() {
    float f = boundaryFriction(1.0);
}
"""

INCLUDED_SRC = """\
float sharedHelper(float v) {
    return v * 2.0;
}
"""

INCLUDED_EXPORTED_SRC = """\
[export]
float sharedHelper(float v) {
    return v * 2.0;
}
"""

CROSS_FILE_MAIN_SRC = """\
[include(included)]

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_main() {
    float f = sharedHelper(1.0);
}
"""


def test_a_call_outside_a_function_needs_an_export(gl_ctx, make_shader_dir):
    from tlang import ShaderManager

    d = make_shader_dir({'dynamics.tlang': SAME_FILE_SRC})
    with pytest.raises(TlangAttributeError, match=r"dynamics:1: .*Add \[export\(\)\] to 'boundaryFriction'"):
        ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), strict=True)


def test_exported_helper_does_not_raise(gl_ctx, make_shader_dir):
    """Sanity/regression guard: once the helper is [export]ed it's emitted
    into the unit and this diagnostic must not fire."""
    from tlang import ShaderManager

    d = make_shader_dir({'dynamics.tlang': EXPORTED_SRC})
    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), strict=True)

    shader = sm.get_shader('dynamics')
    assert shader is not None and shader.ok
    assert 'cs_dynamics' in shader.kernels


def test_cross_file_missing_export_raises_naming_defining_module(gl_ctx, make_shader_dir):
    """The helper is defined in an [include]d module, not the caller's own
    file -- the diagnostic must still fire and name the module it needs
    [export()] added in, not just "this file"."""
    from tlang import ShaderManager

    d = make_shader_dir({
        'included.tlang': INCLUDED_SRC,
        'main.tlang': CROSS_FILE_MAIN_SRC,
    })
    with pytest.raises(TlangAttributeError) as exc_info:
        ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), strict=True)

    msg = str(exc_info.value)
    assert 'sharedHelper' in msg
    assert 'included' in msg
    assert '[export' in msg


def test_cross_file_exported_helper_does_not_raise(gl_ctx, make_shader_dir):
    """Regression guard for the cross-file path: once the [include]d helper
    is [export]ed, calling it from the including module must build cleanly."""
    from tlang import ShaderManager

    d = make_shader_dir({
        'included.tlang': INCLUDED_EXPORTED_SRC,
        'main.tlang': CROSS_FILE_MAIN_SRC,
    })
    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), strict=True)

    shader = sm.get_shader('main')
    assert shader is not None and shader.ok
    assert 'cs_main' in shader.kernels


def test_raised_error_is_a_tlang_error_not_a_raw_driver_message(gl_ctx, make_shader_dir):
    """The whole point: the failure must be attributed by tlang before it
    ever reaches the driver, not surface as a bare GLSL compile error."""
    from tlang import ShaderManager

    d = make_shader_dir({'dynamics.tlang': SAME_FILE_SRC})
    with pytest.raises(TlangError) as exc_info:
        ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), strict=True)

    assert 'C1503' not in str(exc_info.value)


@pytest.mark.gl
def test_glsls_own_function_is_not_an_includes_private_one(gl_ctx, make_shader_dir):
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
