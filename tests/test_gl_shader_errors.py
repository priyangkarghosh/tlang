# -------------------------------------------------------------
# @file          test_gl_shader_errors.py
# @description   GL-marked regression tests for the failure paths in
#                Shader._build / BindingRegistry.allocate_artifact:
#                exceeding the per-stage SSBO block limit, and a
#                genuine GLSL compile error under strict=True/False.
# -------------------------------------------------------------

import pytest

from tlang.errors import TlangAttributeError

pytestmark = pytest.mark.gl


def test_exceeding_stage_block_limit_raises_naming_artifact(gl_ctx, make_shader_dir):
    """One compute kernel referencing more distinct SSBO blocks than the
    driver's GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS must raise
    TlangBindingError naming the offending artifact (the kernel), not
    silently link something broken. The limit is read from ctx.info, not
    hardcoded -- this card reports 16, but the test must not assume that."""
    from tlang import ShaderManager
    from tlang.errors import TlangBindingError

    limit = gl_ctx.info.get('GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS') or 16
    n = limit + 1

    decls = '\n'.join(f'layout(std430) buffer Blk{i} {{ uint v{i}[]; }};' for i in range(n))
    body = '\n    '.join(f'v{i}[0] = 0u;' for i in range(n))
    src = (
        f"{decls}\n\n"
        "[shader('compute')]\n[numthreads(1, 1, 1)]\n"
        f"void cs_overflow() {{\n    {body}\n}}\n"
    )
    d = make_shader_dir({'overflow.tlang': src})

    with pytest.raises(TlangBindingError) as exc_info:
        ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), strict=True)

    msg = str(exc_info.value)
    assert 'cs_overflow' in msg


def test_compile_error_raises_with_stage_and_entry_point(gl_ctx, make_shader_dir):
    from tlang import ShaderManager
    from tlang.errors import TlangCompileError

    src = "[shader('compute')]\n[numthreads(1, 1, 1)]\nvoid cs_bad() {\n    int x = ;\n}\n"
    d = make_shader_dir({'bad.tlang': src})

    with pytest.raises(TlangCompileError) as exc_info:
        ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), strict=True)

    err = exc_info.value
    assert err.entry_point == 'cs_bad'
    assert 'comp' in str(err.stage).lower()
    assert err.source is not None


def test_compile_error_strict_false_logs_and_continues(gl_ctx, make_shader_dir):
    """A module whose only kernel failed to compile is not "built" in any useful sense: plain
    `get_shader` must report that (None), matching `.ok`/`.failures` -- not hand back a Shader
    that merely looks empty. `allow_failed=True` still reaches it for diagnosis."""
    from tlang import ShaderManager

    src = "[shader('compute')]\n[numthreads(1, 1, 1)]\nvoid cs_bad() {\n    int x = ;\n}\n"
    d = make_shader_dir({'bad2.tlang': src})

    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), strict=False)
    assert sm.get_shader('bad2') is None

    shader = sm.get_shader('bad2', allow_failed=True)
    assert shader is not None
    assert shader.ok is False
    assert shader.failures
    assert 'cs_bad' not in shader.kernels


def test_a_compute_shader_with_no_size_is_named(build_manager, make_shader_dir):
    with pytest.raises(TlangAttributeError, match=r"m:2: compute shader 'k' has no \[numthreads"):
        build_manager(make_shader_dir({'m.tlang': "[shader('compute')]\nvoid k() {}\n"}))


def test_a_stage_that_tlang_rejects_fails_alone(gl_ctx, make_shader_dir):
    from tlang import ShaderManager

    d = make_shader_dir({'demo.tlang': """[program('bad', vertex='vs', fragment='fs_bad')]
[program('good', vertex='vs', fragment='fs_good')]
[shader('compute')] [numthreads(1, 1, 1)]
void cs_bad() { printf("%d"); }
[shader('compute')] [numthreads(1, 1, 1)]
void cs_good() {}
[shader('vertex')]
void vs() { gl_Position = vec4(0); }
[shader('fragment')]
void fs_bad() { printf("%d"); }
[shader('fragment')]
void fs_good() { gl_FragDepth = 0.5; }
"""})
    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), strict=False)
    assert [str(e).split()[0] for e in sm.failures['demo']] == ['demo:4:', 'demo:10:']
    shader = sm.get_shader('demo', allow_failed=True)
    assert not shader.ok and list(shader.kernels) == ['cs_good'] and list(shader.pipelines) == ['good']
    with pytest.raises(TlangAttributeError, match='demo:4:'):
        ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d))


def test_a_programs_stage_that_fails_to_compile_is_named(gl_ctx, make_shader_dir):
    from tlang import ShaderManager
    from tlang.errors import TlangCompileError

    d = make_shader_dir({'demo.tlang': """[program('p', vertex='vs', fragment='fs')]
[shader('vertex')]
void vs() { gl_Position = vec4(0); }
[shader('fragment')]
void fs() { gl_FragDepth = broken_ident; }
"""})
    with pytest.raises(TlangCompileError, match="demo:5: Failed to compile frag shader 'fs' of program 'p'") as exc_info:
        ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d))
    err = exc_info.value
    assert err.entry_point == 'fs' and 'FRAG' in err.stage
    assert 'broken_ident' in err.source


@pytest.mark.parametrize('attrs, line', [
    ("[glsl(uniform float a = broken_ident;)]\n", 1),
    ("[glsl(\n    uniform float a;\n    uniform float b = broken_ident;\n)]\n", 3),
    ("[glsl(\n    layout(local_size_x = 1) in;\n    uniform float b = broken_ident;\n)]\n", 3),
    ("[glsl(uniform float a;),\n glsl(\n    uniform float b = broken_ident;\n)]\n", 3),
])
def test_an_error_in_glsl_has_its_own_line(gl_ctx, make_shader_dir, attrs, line):
    from tlang import ShaderManager
    from tlang.errors import TlangCompileError

    size = '' if 'local_size' in attrs else '[numthreads(1, 1, 1)]\n'
    use = 'float x = a;' if 'float a = ' in attrs else 'float x = b;'
    d = make_shader_dir({'demo.tlang': f"{attrs}[shader('compute')]\n{size}void cs() {{ {use} }}\n"})
    with pytest.raises(TlangCompileError, match=f'^demo:{line}: '):
        ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d))
