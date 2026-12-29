# -------------------------------------------------------------
# @file          test_draw_vertices.py
# @description   Draws with a vertex array, alone and in a Graph.
# -------------------------------------------------------------

import moderngl as mgl
import numpy as np
import pytest
from OpenGL import GL

from tlang import Buffer, Double, Graph, Texture
from tlang.errors import TlangBindingError, TlangError

pytestmark = pytest.mark.gl

SHADER = """
uniform vec4 _colour = vec4(1.0);
uniform float clear = 0.0;
[buffer] vec4 corners[];
[buffer] uint commands[];

[varyings] struct Corner { vec4 place; };

[vertex] [in(Corner)]
void corner() { gl_Position = place; }

[fragment] [glsl(out vec4 colour;)]
void flat_() { colour = _colour; }

[fragment] [glsl(out vec4 colour;)]
void cleared() { colour = _colour + clear; }

[program('near', vertex='corner', fragment='flat_', depth='less')]
[program('added', vertex='corner', fragment='flat_', blend='add')]
[program('strip', vertex='corner', fragment='flat_', shape='triangle_strip')]
[program('names_clear', vertex='corner', fragment='cleared')]

[compute(1)]
void cover() {
    corners[0] = vec4(-1, -1, 0, 1); corners[1] = vec4(3, -1, 0, 1); corners[2] = vec4(-1, 3, 0, 1);
}

[compute(1)]
void order() { commands[0] = 3u; commands[1] = 1u; commands[2] = 0u; commands[3] = 0u; commands[4] = 0u; }
"""


@pytest.fixture
def k(make_shader_dir, build_manager):
    return build_manager(make_shader_dir({'main.tlang': SHADER}), version='460 core').main


def light() -> Texture: return Texture((8, 8), 'rgba32f')


def pixels(t: Texture) -> np.ndarray:
    return np.frombuffer(t.read(), np.float32).reshape(8, 8, 4)


def corners(depth: float, count: int = 3) -> np.ndarray:
    """A triangle over all of the target, or four corners of it."""
    at = [(-1, -1), (3, -1), (-1, 3)] if count == 3 else [(-1, -1), (1, -1), (-1, 1), (1, 1)]
    return np.array([(x, y, depth, 1) for x, y in at], np.float32)


def vertex_array(pipeline, buffer) -> mgl.VertexArray:
    return pipeline.ctx.vertex_array(pipeline.mglo, [(getattr(buffer, 'gl', buffer), '4f', 'place')])


def test_a_mesh_is_tested_by_its_programs_depth(gl_ctx, k):
    t, depth = light(), Texture((8, 8), 'depth')
    near, far = (vertex_array(k.near, gl_ctx.buffer(corners(z))) for z in (-0.5, 0.5))
    gl_ctx.disable(mgl.DEPTH_TEST)
    k.near.render(near, to=[t, depth], clear=True, _colour=(1, 1, 1, 1))
    k.near.render(far, to=[t, depth], _colour=(2, 2, 2, 2))
    assert (pixels(t) == 1).all()
    k.near.render(far, to=[t, depth], clear=True, _colour=(2, 2, 2, 2))
    k.near.render(near, to=[t, depth], _colour=(1, 1, 1, 1))
    assert (pixels(t) == 1).all()


def test_with_a_target_the_programs_shape_and_blending_apply(gl_ctx, k):
    t, other = light(), gl_ctx.framebuffer([gl_ctx.texture((4, 4), 4)])
    other.use()
    gl_ctx.enable(mgl.BLEND)
    gl_ctx.blend_equation = mgl.MAX
    vao = vertex_array(k.added, gl_ctx.buffer(corners(0)))
    for value in (1, 2): k.added.render(vao, to=t, clear=value == 1)
    assert (pixels(t) == 2).all()
    gl_ctx.blend_equation = mgl.FUNC_ADD

    vao = vertex_array(k.strip, gl_ctx.buffer(corners(0, 4)))
    k.strip.render(vao, to=t, clear=(5, 5, 5, 5), scissor=(0, 0, 4, 8))
    assert (pixels(t)[:, :4] == 1).all() and (pixels(t)[:, 4:] == 5).all()
    k.strip.render(vao, to=t, clear=True, viewport=(4, 0, 4, 8))
    assert not pixels(t)[:, :4].any() and (pixels(t)[:, 4:] == 1).all()
    assert gl_ctx.fbo is other


def test_without_a_target_gls_own_state_applies(gl_ctx, k):
    target = gl_ctx.framebuffer([gl_ctx.texture((8, 8), 4, dtype='f4')])
    target.use()
    target.clear()
    vao = vertex_array(k.near, gl_ctx.buffer(corners(0)))
    gl_ctx.enable_only(mgl.BLEND)
    gl_ctx.blend_func = mgl.ONE, mgl.ONE
    for _ in range(3): k.near.render(vao)
    gl_ctx.disable(mgl.BLEND)
    gl_ctx.blend_func = mgl.DEFAULT_BLENDING
    assert (np.frombuffer(target.read(components=4, dtype='f4'), np.float32) == 3).all()


def test_without_a_target_an_options_name_is_a_uniforms(gl_ctx, k):
    target = gl_ctx.framebuffer([gl_ctx.texture((8, 8), 4, dtype='f4')])
    target.use()
    vao = vertex_array(k.names_clear, gl_ctx.buffer(corners(0)))
    k.names_clear.render(vao, clear=0.5)
    assert (np.frombuffer(target.read(components=4, dtype='f4'), np.float32) == 1.5).all()
    with pytest.raises(TlangBindingError, match="'viewport', which no shader mentions. A draw takes it with to="):
        k.names_clear.render(vao, viewport=(0, 0, 4, 4))


def test_an_indirect_mesh_is_drawn_to_a_target(gl_ctx, k):
    t, commands = light(), Buffer(np.array([[0] * 5, [3, 1, 0, 0, 0]], np.uint32))
    vao = vertex_array(k.near, gl_ctx.buffer(corners(0)))
    target = [t, Texture((8, 8), 'depth')]
    k.near.render_indirect(vao, commands, count=1, to=target, clear=True)
    assert not pixels(t).any()
    k.near.render_indirect(vao, commands, count=1, first=1, to=target)
    assert (pixels(t) == 1).all()


def test_a_vertex_array_that_cant_be_drawn_is_refused(gl_ctx, k):
    data, t = gl_ctx.buffer(corners(0)), light()
    others, gone = vertex_array(k.added, data), vertex_array(k.near, data)
    gone.release()
    for draw in k.near.render, lambda vao, **o: Graph().render(k.near, vao, **o):
        with pytest.raises(TlangBindingError, match="another program's vertex array"): draw(others, to=t)
        with pytest.raises(TlangBindingError, match='was released'): draw(gone, to=t)
        with pytest.raises(TlangBindingError, match='renders a vertex array'): draw(data, to=t)
    vao = vertex_array(k.near, data)
    for draw in k.near.render_indirect, lambda *a, **o: Graph().render_indirect(k.near, *a, **o):
        with pytest.raises(TlangBindingError, match='has none at 20'): draw(vao, Buffer(20), first=1, to=t)
        with pytest.raises(TlangBindingError, match='Buffer of commands'): draw(vao, 3, to=t)


def test_a_mesh_in_a_graph_waits_for_its_vertices_and_commands(gl_ctx, k):
    t, data, commands, g = light(), Buffer(48), Buffer(20), Graph()
    vao = vertex_array(k.added, data)
    g.render_indirect(k.added, vao, commands, to=t, clear=True)
    g.dispatch(k.cover, corners=data)
    g.dispatch(k.order, commands=commands)
    g.render(k.added, vao, vertices=3, to=t)
    g.launch()
    assert (pixels(t) == 1).all()
    g.launch()
    assert (pixels(t) == 2).all()
    assert [row.split()[1:] for row in str(g).splitlines()] == [['added'], ['cover', 'order'], ['added']]
    assert '[FB|VTX]' in g.explain()


def test_an_indexed_mesh_in_a_graph_waits_for_its_indices(gl_ctx, k):
    data, index = gl_ctx.buffer(corners(0)), Buffer(np.zeros(4, np.uint32))
    vao = gl_ctx.vertex_array(k.added.mglo, [(data, '4f', 'place')], index.gl)
    t, g = light(), Graph()
    g.dispatch(k.order, commands=index)
    g.render(k.added, vao, to=t)
    g.launch()
    assert len(str(g).splitlines()) == 2


def test_meshes_in_a_graph_match_the_draws(gl_ctx, k):
    rng = np.random.default_rng(1)
    data = [gl_ctx.buffer(corners(z)) for z in (-0.5, 0.0, 0.5)]
    arrays = {p: [vertex_array(p, d) for d in data] for p in (k.near, k.added)}
    ours, theirs = ([light(), Texture((8, 8), 'depth')] for _ in range(2))
    for _ in range(20):
        g = Graph()
        for i in range(6):
            program = k.near if rng.random() < 0.6 else k.added
            vao = arrays[program][rng.integers(3)]
            options = dict(clear=i == 0, _colour=tuple(float(n) for n in rng.integers(1, 9, 4)))
            if rng.random() < 0.5: options['viewport'] = tuple(int(n) for n in rng.integers(0, 9, 4))
            if rng.random() < 0.5: options['scissor'] = tuple(int(n) for n in rng.integers(0, 9, 4))
            program.render(vao, to=theirs, **options)
            g.render(program, vao, to=ours, **options)
        g.launch()
        assert (pixels(ours[0]) == pixels(theirs[0])).all()


def test_a_mesh_waits_for_the_half_of_a_double_its_vertices_are_in(gl_ctx, k):
    d, t, g = Double(lambda: Buffer(48)), light(), Graph()
    held = d.now
    vao = vertex_array(k.added, held)
    g.swap(d)
    g.dispatch(k.cover, corners=d.last)
    g.render(k.added, vao, to=t, clear=True)
    for _ in range(3): g.launch()
    assert len(str(g).splitlines()) == 2


def test_a_mesh_released_after_it_was_added_is_named(gl_ctx, k):
    vao, g = vertex_array(k.added, gl_ctx.buffer(corners(0))), Graph()
    g.render(k.added, vao, to=light())
    g.launch()
    vao.release()
    with pytest.raises(TlangBindingError, match='released'): g.launch()


def test_a_mesh_in_a_graph_leaves_the_vertex_array_in_use(gl_ctx, k):
    vao, g = vertex_array(k.added, gl_ctx.buffer(corners(0))), Graph()
    g.render(k.added, vao, to=light())
    GL.glBindVertexArray(vao.glo)
    str(g)
    assert GL.glGetIntegerv(GL.GL_VERTEX_ARRAY_BINDING) == vao.glo
