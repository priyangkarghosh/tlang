# -------------------------------------------------------------
# @file          test_compile_ahead.py
# @description   Programs compiled side by side build, fail and leave GL as one at a time would.
# -------------------------------------------------------------

import pytest
from OpenGL import GL

from tlang import ShaderManager
from tlang.compiler import compile_ahead
from tlang.errors import TlangCompileError

pytestmark = pytest.mark.gl

KERNEL = """[buffer] uint data[];
[shader('compute'), numthreads(1, 1, 1)]
void {name}() {{ {body} }}
"""
DRAW = """[program('draw', vert='vs', frag='fs')]
[shader('vertex')]
void vs() { gl_Position = vec4(0.0); }
[shader('fragment')]
[glsl(out vec4 color;)]
void fs() { color = vec4(1.0); }
"""


@pytest.fixture
def made(gl_ctx, monkeypatch):
    """The programs that are compiled ahead."""
    if not any('parallel_shader_compile' in e for e in gl_ctx.extensions): pytest.skip('not supported')
    programs: list[int] = []
    create = GL.glCreateProgram

    def recorded():
        programs.append(create())
        return programs[-1]

    monkeypatch.setattr(compile_ahead.GL, 'glCreateProgram', recorded)
    return programs


def build(gl_ctx, d, **kwargs) -> ShaderManager:
    return ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), cache=False, **kwargs)


def test_kernels_and_programs_are_compiled_ahead_and_freed(gl_ctx, make_shader_dir, made):
    files = {f'{name}.tlang': KERNEL.format(name=name, body='data[0] = 1u;') for name in 'ab'}
    sm = build(gl_ctx, make_shader_dir({**files, 'c.tlang': DRAW}))

    assert len(made) == 3
    assert not any(GL.glIsProgram(program) for program in made)
    assert all(GL.glIsProgram(glo) for glo in (sm['a'].kernels['a'].glo, sm['c'].pipelines['draw'].glo))
    assert gl_ctx.error == 'GL_NO_ERROR'


def test_an_error_is_the_one_moderngl_finds(gl_ctx, make_shader_dir, made):
    files = {'good.tlang': KERNEL.format(name='good', body='data[0] = 1u;'),
             'bad.tlang': KERNEL.format(name='bad', body='data[0] = nothing;')}
    d = make_shader_dir(files)
    with pytest.raises(TlangCompileError, match='bad:3') as failed: build(gl_ctx, d)
    assert failed.value.entry_point == 'bad'

    sm = build(gl_ctx, d, strict=False)
    assert sm['good'].ok and not sm['bad'].ok
    assert len(made) == 4 and not any(GL.glIsProgram(program) for program in made)
    assert gl_ctx.error == 'GL_NO_ERROR'


def test_a_driver_that_cannot_compile_ahead_still_builds(gl_ctx, make_shader_dir, monkeypatch):
    def broken(*args): raise RuntimeError('no threads')
    monkeypatch.setattr(compile_ahead, '_start', broken)
    assert build(gl_ctx, make_shader_dir({'a.tlang': KERNEL.format(name='a', body='')}))['a'].ok


def test_an_earlier_gl_error_does_not_stop_it(gl_ctx, make_shader_dir, made):
    files = {f'{name}.tlang': KERNEL.format(name=name, body='data[0] = 1u;') for name in 'ab'}
    d = make_shader_dir(files)
    gl_ctx.enable_direct(0xFFFF)
    assert build(gl_ctx, d)['a'].ok
    assert len(made) == 2
