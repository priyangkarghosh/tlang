# -------------------------------------------------------------
# @file          test_arena.py
# @description   An Arena releases what was made inside it.
# -------------------------------------------------------------

import pytest
from OpenGL import GL

from tlang import Arena, Buffer, Double, List, Texture
from tlang.errors import TlangError
from tlang.runtime.binding_shadow import is_released

pytestmark = pytest.mark.gl

KERNEL = '''
[list] uint ids[];
[compute]
void fill() { ids.count = 1u; ids[0] = 2u; }
'''


def test_it_releases_what_was_made_inside(gl_ctx):
    before = Texture((4, 4))
    arena = Arena()
    with arena: light, items = Double(lambda: Texture((4, 4), 'rgba16f')), Buffer(16)
    after = Buffer(16)
    names = light.now.glo, light.last.glo

    arena.release()
    assert all(map(is_released, (*light, items)))
    assert not any(GL.glIsTexture(name) for name in names)
    assert not is_released(before) and not is_released(after)


def test_it_releases_programs_and_lists(gl_ctx, build_manager, make_shader_dir):
    arena = Arena()
    with arena:
        shaders = build_manager(make_shader_dir({'demo.tlang': KERNEL}))
        ids = List(shaders.layout('ids'), capacity=4)
    program = shaders.demo.fill.glo
    assert GL.glIsProgram(program)

    GL.glUseProgram(0)  # one in use is freed once another is
    arena.release()
    assert not GL.glIsProgram(program) and is_released(ids)


def test_an_inner_one_goes_with_the_outer(gl_ctx):
    outer = Arena()
    with outer:
        inner = Arena()
        with inner: first = Texture((4, 4))
        second = Texture((4, 4))

    # what it makes later goes too, though only it is entered then
    inner.release()
    assert is_released(first) and not is_released(second)
    with inner: third = Texture((4, 4))
    outer.release()
    assert is_released(second) and is_released(third)


def test_an_error_inside_releases_what_was_made(gl_ctx, build_manager, make_shader_dir):
    kept = Arena()
    with kept: before = Texture((4, 4))
    with pytest.raises(TlangError), Arena():
        made = Texture((4, 4))
        build_manager(make_shader_dir({'demo.tlang': '[compute]\nvoid f() { nothing(); }'}))
    assert is_released(made) and not is_released(before)

    assert not is_released(Texture((4, 4)))  # and none is entered any more
    kept.release()


def test_what_was_released_already_is_left_alone(gl_ctx):
    arena = Arena()
    with arena:
        source = Texture((4, 4), 'r32ui')
        view, items = source.view('rgb9_e5', linear=True), Buffer(16)
    items.release()
    source.release()
    arena.release()
    arena.release()
    assert is_released(view) and gl_ctx.error == 'GL_NO_ERROR'
