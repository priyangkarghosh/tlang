# -------------------------------------------------------------
# @file          test_arena.py
# @description   An Arena releases what was made inside it.
# -------------------------------------------------------------

import moderngl as mgl
import pytest
from OpenGL import GL

from tlang import Arena, Buffer, Double, Graph, List, PinnedBuffer, Texture
from tlang.errors import TlangCompileError, TlangError
from tlang.runtime import pinned_buffer
from tlang.runtime.binding_shadow import is_released

pytestmark = pytest.mark.gl

KERNEL = '''
[list] uint ids[];
[compute]
void fill() { ids.count = 1u; ids[0] = 2u; }
'''


PIPELINE = '''
uniform float gain = 1.0;
out vec4 colour;
[program('draw', vertex='corner', fragment='shade')]
[vertex] void corner() { gl_Position = vec4(gl_VertexID & 1, gl_VertexID >> 1, 0, 0.25); }
[fragment] void shade() { colour = vec4(gain); }
'''


@pytest.fixture
def made(gl_ctx, monkeypatch):
    """The programs and vertex arrays that moderngl makes."""
    out = []

    def watched(make):
        def call(*args, **kwargs):
            out.append(make(*args, **kwargs))
            return out[-1]
        return call

    for name in ('compute_shader', 'program', 'vertex_array'):
        monkeypatch.setattr(mgl.Context, name, watched(getattr(mgl.Context, name)))
    return out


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


class Broken:
    def __init__(self, arena, says): arena._owned.append(self); self.says = says
    def release(self): raise ValueError(self.says)


def test_what_fails_to_release_doesnt_keep_the_rest(gl_ctx):
    one, two = Arena(), Arena()
    with one: first = Texture((4, 4))
    Broken(one, 'a')
    with one: second = Buffer(16)
    with pytest.raises(ValueError, match='a'): one.release()
    assert is_released(first) and is_released(second)
    one.release()  # it owns nothing any more

    with two: third = Buffer(16)
    Broken(two, 'a')
    Broken(two, 'b')
    with pytest.raises(ExceptionGroup, match="couldn't release") as raised: two.release()
    assert [str(e) for e in raised.value.exceptions] == ['b', 'a'] and is_released(third)


def test_an_error_inside_is_the_one_raised(gl_ctx):
    with pytest.raises(KeyError, match='mine') as raised, Arena() as arena:
        Broken(arena, 'a')
        raise KeyError('mine')
    assert "ValueError('a')" in raised.value.__notes__[0]


def test_a_manager_is_released(gl_ctx, build_manager, make_shader_dir, made):
    shaders = build_manager(make_shader_dir({'demo.tlang': KERNEL, 'look.tlang': PIPELINE}))
    fill, draw, screen = shaders.demo.fill, shaders.look.draw, Texture((4, 4))
    ids, graph = List(shaders.layout('ids'), capacity=4), Graph()
    graph.dispatch(fill, ids=ids)
    graph.launch()
    draw.rasterize(3, to=screen)
    assert sum(not is_released(m) for m in made) == 3  # not what a graph asks the driver with

    shaders.release()
    shaders.release()
    assert all(map(is_released, made))
    with pytest.raises(TlangError, match="kernel 'fill' was released"): fill.dispatch(ids=ids)
    with pytest.raises(TlangError, match="kernel 'fill' was released"): fill.dispatch()
    with pytest.raises(TlangError, match="pipeline 'draw' was released"): draw.rasterize(3, to=screen)
    with pytest.raises(TlangError, match="pipeline 'draw' was released"): draw.bind(gain=1.0)
    with pytest.raises(TlangError, match="'fill' is in the graph and was released"): graph.launch()
    with pytest.raises(TlangError, match="'fill' was released"): Graph().dispatch(fill, ids=ids)
    assert gl_ctx.error == 'GL_NO_ERROR'


def test_a_manager_can_go_before_its_arena(gl_ctx, build_manager, make_shader_dir, made):
    arena = Arena()
    with arena: shaders = build_manager(make_shader_dir({'look.tlang': PIPELINE}))
    shaders.release()
    arena.release()
    assert all(map(is_released, made)) and gl_ctx.error == 'GL_NO_ERROR'


def test_an_arena_marks_the_kernels_it_releases(gl_ctx, build_manager, make_shader_dir, made):
    arena = Arena()
    with arena: shaders = build_manager(make_shader_dir({'look.tlang': PIPELINE}))
    arena.release()
    assert len(made) == 2 and all(map(is_released, made))
    with pytest.raises(TlangError, match='was released'): shaders.look.draw.bind(gain=1.0)


@pytest.mark.parametrize('strict', [True, False])
def test_a_build_that_fails_frees_its_programs(gl_ctx, build_manager, make_shader_dir, made, strict):
    folder = make_shader_dir({'a.tlang': KERNEL, 'b.tlang': PIPELINE,
                              'c.tlang': '[compute]\nvoid f() { nothing(); }'})
    if strict:
        with pytest.raises(TlangCompileError): build_manager(folder)
    else:
        shaders = build_manager(folder, strict=False)
        assert shaders.failures and not any(map(is_released, made))
        shaders.release()
    assert len(made) == 3 and all(map(is_released, made))


def test_a_pinned_buffer_belongs_to_its_arena(gl_ctx):
    arena = Arena()
    with arena:
        buffers = [PinnedBuffer(16), PinnedBuffer(gl_ctx, 16), PinnedBuffer(size=16),
                   PinnedBuffer(ctx=gl_ctx, size=16, read=False)]
        with Arena(): light = Texture((4, 4))
    assert [b.size for b in buffers] == [16] * 4
    names = [b.glo for b in buffers]
    arena.release()
    assert all(map(is_released, buffers)) and not any(GL.glIsBuffer(name) for name in names)
    assert is_released(light)


def test_what_a_texture_keeps_isnt_the_arenas(gl_ctx):
    light, arena = Texture((4, 4)), Arena()
    with arena: light.upload(bytes(64))
    arena.release()
    light.upload(bytes([1] * 64))
    assert light.read() == bytes([1] * 64)


def test_collecting_a_pinned_buffer_touches_no_gl(gl_ctx):
    # python may collect it on a thread with no context
    buffer = PinnedBuffer(16)
    name = buffer.glo
    del buffer
    assert GL.glIsBuffer(name) and not hasattr(pinned_buffer.PinnedBuffer, '__del__')
    GL.glDeleteBuffers(1, [name])


def test_a_pinned_buffer_needs_a_size(gl_ctx):
    for args in ((), (gl_ctx,), (gl_ctx, 1.5)):
        with pytest.raises(TlangError, match='takes a whole number of bytes'): PinnedBuffer(*args)
