# -------------------------------------------------------------
# @file          test_prepared_draw.py
# @description   Draws prepared once, and draws in a batch.
# -------------------------------------------------------------

import random

import moderngl as mgl
import numpy as np
import pytest
from OpenGL import GL

import tlang
from tlang import Buffer, Double, Graph, Texture
from tlang.errors import TlangBindingError, TlangError

pytestmark = pytest.mark.gl

SHADER = """
uniform float _level = 1.0;
uniform vec2 _pair = vec2(0.5, 0.25);
uniform sampler2D _tex;
uniform sampler2D _other;
[buffer] float items[];
[buffer] float seen[];

[varyings] struct Row { flat int row; };

[vertex] [out(Row)]
void column() {
    // a column of px for each instance
    row = gl_BaseInstance + gl_InstanceID;
    vec2 at = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    gl_Position = vec4((float(row) + at.x) / 4.0 - 1.0, at.y * 2.0 - 1.0, 0.0, 1.0);
}

[fragment] [in(Row)] [glsl(out vec4 colour;)]
void of_items() { colour = vec4(items[row], _level, _pair); }

[fragment] [in(Row)] [glsl(out vec4 colour;)]
void of_tex() { colour = _tex[ivec2(0)] + 10.0 * _other[ivec2(0)] + _level; }

[fragment] [in(Row)] [glsl(out vec4 colour;)]
void marks() { seen[row] = _level; colour = vec4(1.0); }

[program('plain', vertex='column', fragment='of_items', shape='triangle_strip')]
[program('added', vertex='column', fragment='of_items', shape='triangle_strip', blend='add')]
[program('textured', vertex='column', fragment='of_tex', shape='triangle_strip')]
[program('writes', vertex='column', fragment='marks', shape='triangle_strip')]

[compute(1)]
void doubled() { items[0] = 2.0 * _level; }
"""


@pytest.fixture
def k(make_shader_dir, build_manager):
    return build_manager(make_shader_dir({'main.tlang': SHADER}), version='460 core').main


def target(format='rgba32f') -> Texture:
    return Texture((8, 8), format)


def columns(t: Texture) -> np.ndarray:
    return np.frombuffer(t.read(), np.float32).reshape(8, 8, 4)[4]


def of(*values: float) -> Buffer:
    return Buffer(np.array(values, np.float32))


def filled(value: float) -> Texture:
    t = Texture((1, 1), 'rgba32f')
    t.clear(value)
    return t


def test_draws_from_the_first_instance(k):
    t = target()
    draw = k.plain.prepare(to=t, items=of(*range(8)))
    draw.rasterize(4, instances=2, first_instance=3)
    assert columns(t)[:, 0].tolist() == [0, 0, 0, 3, 4, 0, 0, 0]


def test_keeps_what_was_bound_when_it_was_prepared(k):
    t, tex, other = target(), filled(1), filled(2)
    k.textured.bind(_other=other)
    draw = k.textured.prepare(to=t, _tex=tex, _level=0.5)
    k.textured.rasterize(4, instances=8, to=target(), _tex=other, _other=tex, _level=100)
    draw.rasterize(4, instances=8)
    assert columns(t)[0, 0] == 1 + 20 + 0.5


def test_each_draw_has_uniforms_of_its_own(k):
    a, b, items = target(), target(), of(*range(8))
    first = k.plain.prepare(to=a, items=items, _level=2)
    second = k.plain.prepare(to=b, items=items, _level=3)
    second.bind(_pair=(7, 8))
    for _ in range(2):
        first.rasterize(4, instances=8)
        second.rasterize(4, instances=8)
    assert columns(a)[0].tolist() == [0, 2, 0.5, 0.25]
    assert columns(b)[0].tolist() == [0, 3, 7, 8]


def test_a_uniform_left_out_keeps_the_shaders_value(k):
    t, items = target(), of(*range(8))
    draw = k.plain.prepare(to=t, items=items)
    k.plain.rasterize(4, instances=8, to=target(), items=items, _level=9)
    draw.rasterize(4, instances=8)
    assert columns(t)[0, 1] == 1


def test_uniforms_given_to_a_draw_stay(k):
    t = target()
    draw = k.plain.prepare(to=t, items=of(*range(8)))
    draw.rasterize(4, instances=8, _level=4)
    draw.rasterize(4, instances=8)
    assert columns(t)[0, 1] == 4


def test_a_graph_between_draws_changes_neither(k):
    t, out, items = target(), target(), of(*range(8))
    draw = k.plain.prepare(to=t, items=items, _level=2)
    graph = Graph()
    graph.rasterize(k.plain, 4, instances=8, to=out, items=items)
    for _ in range(2):
        with tlang.batch():
            draw.rasterize(4, instances=8)
            graph.launch(_level=5)
            draw.rasterize(4, instances=8)
    assert columns(t)[0, 1] == 2 and columns(out)[0, 1] == 5


def test_a_buffer_that_grew_is_found_again(k):
    t, items = target(), of(1)
    draw = k.plain.prepare(to=t, items=items)
    draw.rasterize(4)
    items.fit(4096)
    items.write(np.full(8, 6, np.float32))
    draw.rasterize(4, instances=8)
    assert columns(t)[:, 0].tolist() == [6] * 8


def test_a_moderngl_buffer_that_grew_is_found_again(gl_ctx, k):
    t, items = target(), gl_ctx.buffer(np.float32(1).tobytes())
    draw = k.plain.prepare(to=t, items=items)
    draw.rasterize(4)
    items.orphan(4096)
    items.write(np.full(8, 6, np.float32).tobytes())
    draw.rasterize(4, instances=8)
    assert columns(t)[:, 0].tolist() == [6] * 8


def test_kernels_bind_their_own_after_it(k):
    mine, theirs = of(*[0] * 8), of(*[0] * 8)
    draw = k.plain.prepare(to=target(), items=mine)
    k.doubled.dispatch(1, items=theirs, _level=1)
    draw.rasterize(4, instances=8)
    k.doubled.dispatch(1, _level=3)
    assert np.frombuffer(mine.read(), np.float32)[0] == 0
    assert np.frombuffer(theirs.read(), np.float32)[0] == 6


def test_what_a_draw_wrote_is_ready_after_it(k):
    seen = of(*[0] * 8)
    k.writes.prepare(to=target(), seen=seen, _level=5).rasterize(4, instances=8)
    assert np.frombuffer(seen.read(), np.float32).tolist() == [5] * 8


def test_a_draw_without_all_it_needs_is_refused(k):
    with pytest.raises(TlangBindingError, match='_other'):
        k.textured.prepare(to=target(), _tex=filled(1))


def test_a_draw_with_a_double_is_refused(k):
    with pytest.raises(TlangBindingError, match='_tex'):
        k.textured.prepare(to=target(), _tex=Double(lambda: filled(1)), _other=filled(1))


def test_a_resource_given_later_is_refused(k):
    draw = k.textured.prepare(to=target(), _tex=filled(1), _other=filled(1))
    with pytest.raises(TlangBindingError, match="'_tex' when a draw is prepared"):
        draw.rasterize(4, _tex=filled(2))


def test_a_refused_bind_changes_nothing(k):
    t = target()
    draw = k.plain.prepare(to=t, items=of(*range(8)), _level=2)
    with pytest.raises(TlangError): draw.bind(_level=3, items=of(1))
    draw.rasterize(4, instances=8)
    assert columns(t)[0, 1] == 2


def test_a_name_that_no_shader_has_is_refused(k):
    draw = k.plain.prepare(to=target(), items=of(1))
    with pytest.raises(TlangError, match='_levle'): draw.rasterize(4, _levle=1)
    draw.rasterize(4, _tex=filled(1))  # another shader's


@pytest.mark.parametrize('of_what', ['resource', 'target', 'shaders'])
def test_a_draw_with_what_was_released_is_refused(k, make_shader_dir, build_manager, of_what):
    shaders = build_manager(make_shader_dir({'main.tlang': SHADER}), version='460 core')
    t, items = target(), of(1)
    draw = shaders.main.plain.prepare(to=t, items=items)
    draw.rasterize(4)
    {'resource': items, 'target': t, 'shaders': shaders}[of_what].release()
    with pytest.raises(TlangError, match='released'): draw.rasterize(4)


def test_clear_viewport_and_scissor(k):
    t, items = target(), of(*[1] * 8)
    draw = k.plain.prepare(to=t, items=items)
    with tlang.batch():
        draw.rasterize(4, instances=8, clear=(3, 3, 3, 3), scissor=(2, 0, 2, 8))
        assert columns(t)[:, 0].tolist() == [3, 3, 1, 1, 3, 3, 3, 3]
        draw.rasterize(4, instances=8, clear=(3, 3, 3, 3), viewport=(4, 0, 4, 8))
        assert columns(t)[:, 0].tolist() == [3, 3, 3, 3, 1, 1, 1, 1]
        draw.rasterize(4, instances=8)
    assert columns(t)[:, 0].tolist() == [1] * 8


def test_gl_is_as_it_was_after_a_batch(gl_ctx, k):
    before = gl_ctx.framebuffer([gl_ctx.texture((4, 4), 4)])
    before.use()
    items = of(*[1] * 8)
    with tlang.batch():
        k.added.prepare(to=target(), items=items).rasterize(4, scissor=(0, 0, 1, 1))
        k.plain.prepare(to=target('srgb8_alpha8'), items=items).rasterize(4, viewport=(0, 0, 1, 1))
    assert gl_ctx.fbo is before
    vao = gl_ctx.vertex_array(gl_ctx.program(
        vertex_shader='#version 450\nvoid main() { gl_Position = vec4('
                      'vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0, 0.0, 1.0); }',
        fragment_shader='#version 450\nout vec4 c; void main() { c = vec4(0.2); }'), [])
    for _ in range(2): vao.render(mgl.TRIANGLE_STRIP, 4)
    assert set(before.read(components=4)) == {51}  # neither blended nor encoded, over all of it


def test_a_graph_in_a_batch_leaves_the_draws_after_it_their_state(k):
    t, items = target(), of(*[1] * 8)
    draw = k.added.prepare(to=t, items=items)
    graph = Graph()
    graph.rasterize(k.plain, 4, instances=8, to=target(), items=items)
    with tlang.batch():
        draw.rasterize(4, instances=8)
        graph.launch()
        draw.rasterize(4, instances=8)
    assert columns(t)[:, 0].tolist() == [2] * 8


def test_only_srgb_targets_are_encoded_to(k):
    items = of(*[1] * 8)
    encoded = k.plain.prepare(to=target('srgb8_alpha8'), items=items)
    plain = k.plain.prepare(to=target(), items=items)
    with tlang.batch():
        encoded.rasterize(4)
        assert GL.glIsEnabled(GL.GL_FRAMEBUFFER_SRGB)
        plain.rasterize(4)
        assert not GL.glIsEnabled(GL.GL_FRAMEBUFFER_SRGB)
        encoded.rasterize(4)
    assert not GL.glIsEnabled(GL.GL_FRAMEBUFFER_SRGB)


def test_an_error_ends_the_batch(gl_ctx, k):
    before = gl_ctx.fbo
    draw = k.plain.prepare(to=target(), items=of(1))
    with pytest.raises(ZeroDivisionError):
        with tlang.batch():
            draw.rasterize(4)
            1 / 0
    assert gl_ctx.fbo is before


@pytest.mark.parametrize('seed', range(8))
def test_any_order_draws_what_plain_draws_do(k, seed):
    rng = random.Random(seed)
    items = [of(*[rng.random() for _ in range(8)]) for _ in range(2)]
    texs = [filled(rng.random()) for _ in range(3)]
    made = []
    for name in ('plain', 'added', 'textured'):
        for place in range(2):
            given = dict(items=rng.choice(items)) if name != 'textured' else \
                dict(_tex=rng.choice(texs), _other=rng.choice(texs))
            made.append((getattr(k, name), place, dict(given, _level=rng.random())))

    # a plain draw keeps the uniforms of the one before it, so each gives all of them
    steps = []
    for _ in range(40):
        run = dict(instances=rng.randint(0, 4), clear=rng.random() < 0.1)
        if rng.random() < 0.3: run['scissor'] = (rng.randint(0, 4), 0, 4, 8)
        steps.append((rng.randrange(len(made)), rng.randint(0, 4), run, rng.random()))

    def drawn(way: str) -> list[bytes]:
        to = [target(), target('rgba16f')]
        prepared = [p.prepare(to=to[place], **given) for p, place, given in made]
        counts = Buffer(16)

        def step(which: int, first: int, run: dict, chance: float) -> None:
            pipeline, place, given = made[which]
            if way == 'prepared' or way == 'mixed' and chance < 0.5:
                prepared[which].rasterize(4, first_instance=first, **run)
                return
            run = dict(run)
            counts.write(np.array([4, run.pop('instances'), 0, first], np.uint32))
            pipeline.rasterize_indirect(counts, to=to[place], **run, **given)
            if chance > 0.9: k.doubled.dispatch(1, items=of(0), _level=0)

        if way == 'plain':
            for s in steps: step(*s)
        else:
            with tlang.batch():
                for s in steps: step(*s)
        return [t.read() for t in to]

    plain = drawn('plain')
    assert any(map(any, plain))
    assert drawn('prepared') == plain
    assert drawn('mixed') == plain
