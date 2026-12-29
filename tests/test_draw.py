# -------------------------------------------------------------
# @file          test_draw.py
# @description   Textures, buffers that grow, and drawing to them, alone and in a Graph.
# -------------------------------------------------------------

import moderngl as mgl
import numpy as np
import pytest
from OpenGL import GL

import tlang
from tlang import Buffer, Double, Graph, Texture
from tlang.errors import TlangAttributeError, TlangBindingError, TlangError
from tlang.runtime import draw_targets, gl_raw, graph_passes, late_copies, texture
from tlang.runtime.binding_shadow import is_released
from tlang.runtime.gl_raw import drain_errors, get_integer
from tlang.runtime.pinned_buffer import create_pinned_buffer
from tlang.runtime.texture import FORMATS

pytestmark = pytest.mark.gl

SHADER = """
uniform vec4 _colour = vec4(1.0);
uniform float _depth = 0.0;
uniform sampler2D _tex;
[buffer] float items[];
[buffer] uint counts[];

[varyings] struct Place { vec2 at; };

[vertex] [out(Place)]
void placed() {
    at = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    gl_Position = vec4(at * 2.0 - 1.0, 0.0, 1.0);
}

[vertex]
void corner() {
    vec2 at = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0;
    gl_Position = vec4(at, _depth + 0.25 * float(gl_InstanceID), 1.0);
}

[fragment] [glsl(out vec4 colour;)]
void flat_() { colour = _colour; }

[fragment] [in(Place)] [glsl(out vec4 colour;)]
void ramp() { colour = vec4(at.x < 0.5 ? 1.0 : 2.0); }

[fragment] [glsl(out vec4 colour;)]
void listed() { colour = vec4(items[0]); }

[fragment] [glsl(out vec4 colour;)]
void sampled() { colour = _tex[ivec2(0)]; }

[fragment] [glsl(out vec4 colour;)]
void adds() { colour = _tex[ivec2(0)]; _tex[ivec2(0)] = colour + 1.0; }

[program('reads_and_writes', vertex='corner', fragment='adds', shape='triangle_strip')]
[program('plain', vertex='corner', fragment='flat_', shape='triangle_strip')]
[program('halves', vertex='placed', fragment='ramp', shape='triangle_strip')]
[program('added', vertex='corner', fragment='flat_', shape='triangle_strip', blend='add')]
[program('nearest', vertex='corner', fragment='flat_', shape='triangle_strip', depth='less')]
[program('farthest', vertex='corner', fragment='flat_', shape='triangle_strip', depth='greater')]
[program('from_list', vertex='corner', fragment='listed', shape='triangle_strip')]
[program('from_tex', vertex='corner', fragment='sampled', shape='triangle_strip')]

[compute(1)]
void fill() { items[0] = _colour.r; }

[compute(1)]
void count() { counts[0] = 4u; counts[1] = 1u; counts[2] = 0u; counts[3] = 0u; }

[compute(1)]
void peek() { items[1] = _tex[ivec2(0)].r; }

[compute(8, 8)]
void store() { _tex[ivec2(gl_GlobalInvocationID.xy)] = _colour; }
"""


@pytest.fixture
def k(make_shader_dir, build_manager):
    return build_manager(make_shader_dir({'main.tlang': SHADER}), version='450 core').main


def light(**kwargs) -> Texture:
    return Texture((8, 8), 'rgba32f', **kwargs)


def pixels(t: Texture) -> np.ndarray:
    return np.frombuffer(t.read(), np.float32).reshape(-1, 8, 8, 4)


def floats(b: Buffer) -> list[float]:
    return np.frombuffer(b.read(), np.float32).tolist()


@pytest.mark.parametrize('format', FORMATS)
def test_every_format_starts_as_zeros(gl_ctx, format):
    t = Texture((4, 4), format)
    assert not any(t.read())
    t.clear(1)
    assert any(t.read())
    assert gl_ctx.error == 'GL_NO_ERROR'


@pytest.mark.parametrize('format', FORMATS)
def test_every_format_clears_to_zeros(gl_ctx, format):
    t = Texture((4, 4), format)
    t.clear(1)
    t.clear()
    assert not any(t.read())
    assert gl_ctx.error == 'GL_NO_ERROR'


def test_a_clear_ignores_what_is_drawn_to_and_leaves_it(gl_ctx):
    t, screen = light(), gl_ctx.simple_framebuffer((8, 8), dtype='f4')
    screen.scissor = 2, 2, 3, 3
    screen.use()
    t.clear(1)
    t.clear()
    assert (pixels(t) == 0).all()
    assert gl_ctx.fbo is screen and screen.scissor == (2, 2, 3, 3)

    screen.clear(1, 1, 1, 1)
    written = np.frombuffer(screen.read(components=4, dtype='f4'), np.float32)
    assert written.sum() == 4 * 3 * 3


def test_a_clear_comes_after_what_shaders_wrote(k):
    t = light()
    for value in (0, 2, 0):
        k.store.dispatch_for(8, 8, _tex=t, _colour=(9, 9, 9, 9))
        t.clear(value)
        assert (pixels(t) == value).all()


@pytest.mark.parametrize('kind', [dict(size=(4, 4)), dict(size=(4, 4), layers=3), dict(size=(4, 4, 4)),
                                  dict(size=(4, 4), levels=3), dict(size=(4, 4), layers=2, levels=2)])
def test_every_kind(gl_ctx, kind):
    t = Texture(**kind, format='rgba16f', linear=True)
    assert not any(t.read())
    assert gl_ctx.error == 'GL_NO_ERROR'


def test_views_share_pixels_and_have_their_own_sampling_state(gl_ctx):
    t = Texture((4, 4), 'r32ui')
    t.clear(0x3f800000)
    v = t.view('r32f', linear=True, repeat=True)
    assert np.all(np.frombuffer(v.read(), np.float32) == 1)
    assert v.gl.filter == (mgl.LINEAR, mgl.LINEAR) and v.gl.repeat_x
    assert t.gl.filter == (mgl.NEAREST, mgl.NEAREST) and not t.gl.repeat_x
    v.clear(2)
    assert np.all(np.frombuffer(t.read(), np.uint32) == 0x40000000)
    v.release()
    assert GL.glIsTexture(t.glo)
    second = t.view('rgba8')
    names = t.glo, second.glo
    t.release()
    second.release()
    assert not any(GL.glIsTexture(name) for name in names)


@pytest.mark.parametrize('name', ['glTextureStorage2D', 'glTextureView', 'glTextureParameteri'])
def test_gl_gets_the_names_of_textures_as_ints(gl_ctx, monkeypatch, name):
    call, given = getattr(GL, name), []
    def checked(*args):
        given.extend(args)
        return call(*args)

    # PyOpenGL 4 refuses a ctypes object where GL wants a number
    monkeypatch.setattr(GL, name, checked)
    Texture((4, 4), 'r32ui').view('r32f').release()
    assert given and all(isinstance(value, int) for value in given)


def test_invalid_views_fail_before_gl(gl_ctx):
    t = Texture((4, 4), 'rgba8')
    with pytest.raises(TlangError, match='incompatible'): t.view('rgba16f')
    with pytest.raises(TlangError, match='nearest'): t.view('r32ui', linear=True)
    with pytest.raises(TlangError, match='plain 2D'): t.view('depth')
    t.release()
    with pytest.raises(TlangError, match='released'): t.view('rgba8')
    assert gl_ctx.error == 'GL_NO_ERROR'


def test_an_unknown_format_is_refused(gl_ctx):
    with pytest.raises(TlangError, match="no texture format 'rgba16x'"): Texture((4, 4), 'rgba16x')
    with pytest.raises(TlangError, match='only a plain 2D'): Texture((4, 4), 'srgb8_alpha8', layers=2)


@pytest.mark.parametrize('kwargs, says', [
    (dict(size=(0, 4)), r"two or three whole numbers, not \(0, 4\)"),
    (dict(size=(4.0, 4.0)), 'two or three whole numbers'),
    (dict(size=4), 'two or three whole numbers, not 4'),
    (dict(size=(10 ** 6, 1)), "the driver can't make <Texture rgba8 1000000x1>"),
    (dict(size=(4, 4), layers=-1), "can't have -1 layers"),
    (dict(size=(4, 4), levels=0), 'has 1 to 3 levels, not 0'),
    (dict(size=(4, 4), levels=4), 'has 1 to 3 levels, not 4'),
    (dict(size=(4, 4), format='r32ui', layers=2, levels=2), "of integers, as 'r32ui' is, has just one level"),
    (dict(size=(4, 4), format='depth', layers=2), "only a plain 2D texture can be 'depth'"),
    (dict(size=(4, 4, 4), format='depth'), "only a plain 2D texture can be 'depth'"),
    (dict(size=(4, 4), format='RGBA8'), "no texture format 'RGBA8'. Did you mean 'rgba8'?"),
    (dict(size=(4, 4), swizzle=None), "swizzle=None isn't four of 'RGBA01'"),
])
def test_a_texture_that_cant_be_is_refused(gl_ctx, kwargs, says):
    with pytest.raises(TlangError, match=says): Texture(**kwargs)
    assert gl_ctx.error == 'GL_NO_ERROR'


@pytest.mark.parametrize('kind, upload, says', [
    ({}, dict(pixels=np.zeros((8, 8, 4))), '8x8 pixels of <Texture rgba32f 8x8> are 1024 bytes, not 2048 of float64'),
    ({}, dict(pixels=bytes(1020)), 'are 1024 bytes, not 1020'),
    ({}, dict(pixels=bytes(1024), size=(4, 4)), '4x4 pixels of .* are 256 bytes, not 1024'),
    ({}, dict(pixels=bytes(256), size=(4, 4), at=(5, 0)), r"can't take pixels at=\(5, 0\), size=\(4, 4\), layer=0"),
    ({}, dict(pixels=bytes(256), size=(4, 4), at=(-1, 0)), "can't take pixels"),
    ({}, dict(pixels=bytes(1024), layer=1), "can't take pixels"),
    (dict(layers=2), dict(pixels=bytes(2048)), 'are 1024 bytes, not 2048'),
    (dict(layers=2), dict(pixels=bytes(1024), layer=2), "can't take pixels"),
    (dict(size=(8, 8, 2)), dict(pixels=bytes(1024), size=(8, 8)), 'a 3D texture is uploaded whole'),
])
def test_an_upload_that_doesnt_fit_is_refused(gl_ctx, kind, upload, says):
    with pytest.raises(TlangError, match=says): Texture(**dict(size=(8, 8), format='rgba32f') | kind).upload(**upload)


def test_a_level_it_doesnt_have_is_refused(gl_ctx):
    for n in (-1, 2, 'x'):
        with pytest.raises(TlangError, match=f'no level {n}: its levels go from 0 to 1'): light(levels=2).level(n)


@pytest.mark.parametrize('other', [dict(format='r8'), dict(size=(4, 4)), dict(size=(8, 8, 8))])
def test_a_copy_that_doesnt_fit_is_refused(gl_ctx, other):
    with pytest.raises(TlangError, match="can't copy 8x8 pixels of <Texture rgba32f 8x8>"):
        light().copy_to(Texture(**dict(size=(8, 8), format='rgba32f') | other))


@pytest.mark.parametrize('format', ['rgb10_a2', 'r11f_g11f_b10f'])
def test_a_kernel_writes_the_packed_formats(k, format):
    t, into = Texture((8, 8), format), Buffer(8)
    k.store.dispatch(_tex=t, _colour=(1, 0, 1, 1))
    k.peek.dispatch(_tex=t, items=into)
    assert floats(into)[1] == 1


def test_uploads_follow_one_another(gl_ctx):
    t = light()
    for n in range(8):
        t.upload(np.full((8, 8, 4), n, np.float32))
        assert (pixels(t) == n).all()
    t.upload(np.full((2, 3, 4), 99, np.float32), at=(1, 2), size=(3, 2))
    assert (pixels(t)[0, 2:4, 1:4] == 99).all() and (pixels(t) == 99).sum() == 24


@pytest.mark.parametrize('busy, made', [(False, 1), (True, 3)])
def test_uploads_hold_as_many_buffers_as_the_gpu_is_behind(gl_ctx, monkeypatch, busy, made):
    sizes = []
    def create(ctx, size, **options):
        sizes.append(size)
        return create_pinned_buffer(ctx, size, **options)

    monkeypatch.setattr(texture, 'create_pinned_buffer', create)
    monkeypatch.setattr(texture, 'is_busy', lambda _: busy)
    t = Texture((2, 2))
    for _ in range(5): t.upload(bytes(16))
    assert sizes == [16] * made


@pytest.mark.parametrize('format', FORMATS)
@pytest.mark.parametrize('kind', [{}, dict(layers=2)])
def test_every_format_is_read_as_it_was_uploaded(gl_ctx, format, kind):
    if kind and (FORMATS[format].internal or format == 'depth'): return
    t = Texture((5, 3), format, **kind)
    whole, part = len(t.read(layer=0)), len(t.read(size=(2, 1), layer=0))
    t.upload(bytes([64, 32, 64, 63] * whole)[:whole], layer=t.layers and 1)
    assert whole == 15 * part // 2 and t.read() == t.gl.read()
    assert t.read(layer=t.layers and 1) == t.gl.read()[-whole:] and any(t.read())
    assert gl_ctx.error == 'GL_NO_ERROR'


@pytest.mark.parametrize('format', [f for f, form in FORMATS.items() if not form.is_integer])
def test_the_levels_are_built_from_the_first(gl_ctx, format):
    t = Texture((8, 4), format, levels=4)
    t.clear(1)
    first, black = t.read(), Texture((8, 4), format, levels=4)
    black.upload(first)
    assert not any(black.read(level=1))
    black.build_levels()
    for level, size in enumerate([(8, 4), (4, 2), (2, 1), (1, 1)]):
        assert black.read(level=level) == first[:len(first) * size[0] * size[1] // 32]
    assert gl_ctx.error == 'GL_NO_ERROR'


def test_the_levels_of_layers_and_of_a_3d_texture_are_built(gl_ctx):
    for kind, last in (dict(size=(4, 4), layers=2), 2), (dict(size=(4, 4, 4)), 1):
        t = Texture(**kind, format='r32f', levels=3)
        t.upload(np.full(64 if last == 1 else 16, 6, np.float32), layer=t.layers and 1)
        t.build_levels()
        assert np.frombuffer(t.read(level=2), np.float32).tolist() == [0, 6][-last:]


def test_the_levels_of_integers_are_refused(gl_ctx):
    with pytest.raises(TlangError, match="the levels of <Texture r32ui 8x8> can't be built"):
        Texture((8, 8), 'r32ui', levels=2).build_levels()


def test_a_level_is_uploaded_read_and_copied(gl_ctx):
    a, b = light(levels=3), light(layers=2, levels=2)
    a.upload(np.full((2, 2, 4), 5, np.float32), level=1, at=(2, 1), size=(2, 2))
    half = np.frombuffer(a.read(level=1), np.float32).reshape(4, 4, 4)
    assert (half[1:3, 2:] == 5).all() and (half == 5).sum() == 16
    assert not any(a.read()) and not any(a.read(level=2))
    assert np.frombuffer(a.read(level=1, at=(1, 1), size=(2, 1)), np.float32).tolist() == [0] * 4 + [5] * 4

    a.copy_to(b, from_level=1, at=(4, 3), layer=1)
    assert (pixels(b)[1, 4:6, 6:] == 5).all() and (pixels(b) == 5).sum() == 16
    a.copy_to(b, from_level=1, level=1)
    assert b.read(level=1, layer=0) == a.read(level=1)

    b.copy_to(a, from_layer=1, corner=(6, 4), size=(2, 2), at=(1, 0))
    assert (pixels(a)[0, :2, 1:3] == 5).all() and (pixels(a) == 5).sum() == 16


@pytest.mark.parametrize('use, says', [
    (lambda t: t.read(level=2), 'no level 2'), (lambda t: t.read_late(level=2), 'no level 2'),
    (lambda t: t.upload(bytes(4), level=-1), 'no level -1'),
    (lambda t: t.copy_to(light(), from_level=2), 'no level 2'),
    (lambda t: t.copy_to(light(), level=1), "can't copy 8x8 pixels"),
    (lambda t: t.copy_to(light(), at=(1, 0)), r"can't copy .* at \(1, 0\): both"),
    (lambda t: t.copy_to(light(), from_layer=1), "can't copy"),
    (lambda t: t.read(layer=1), "can't give the pixels at=.*layer=1"),
    (lambda t: t.read(at=(4, 0), size=(1, 1), level=1), "can't give the pixels .*level=1"),
    (lambda t: t.read(size=(9, 1)), "can't give the pixels"),
    (lambda t: Texture((4, 4, 4)).read(layer=1), 'read whole'),
])
def test_pixels_that_arent_there_are_refused(gl_ctx, use, says):
    with pytest.raises(TlangError, match=says): use(light(levels=2))
    assert gl_ctx.error == 'GL_NO_ERROR'


def test_a_texture_is_read_late(gl_ctx):
    t, whole, corner = light(levels=2), [], []
    for n in range(1, 7):
        t.clear(n)
        whole.append(t.read_late())
        corner.append(t.read_late(level=1, at=(3, 3), size=(1, 1)))
    for reads, count in (whole, 256), (corner, 4):
        assert reads[:2] == [None] * 2
        assert [set(np.frombuffer(r, np.float32)) for r in reads[2:]] == [{1}, {2}, {3}, {4}]
        assert {len(r) for r in reads[2:]} == {4 * count}
    t.release()
    assert gl_ctx.error == 'GL_NO_ERROR'


@pytest.mark.parametrize('format, value, texel', [
    ('rgba32f', (1, 2.5, 3, 4), np.array([1, 2.5, 3, 4], np.float32)),
    ('rg8', (1, 0), np.array([255, 0], np.uint8)), ('r32i', [-7], np.array([-7], np.int32)),
    ('rgba16ui', np.arange(4), np.arange(4, dtype=np.uint16)),
    ('r11f_g11f_b10f', (1, 2, 4), np.array([1, 2, 4], np.float16)), ('depth', 1, np.float32([1])),
])
def test_a_texture_is_cleared_to_a_colour(gl_ctx, format, value, texel):
    t = Texture((4, 4), format, levels=2)
    t.clear(value)
    assert t.read() == texel.tobytes() * 16 and t.read(level=1) == texel.tobytes() * 4


@pytest.mark.parametrize('format, value, says', [
    ('r32ui', 1.5, 'cleared to a whole number'), ('rgba8i', (1, 2, 3, 4.0), 'whole number'),
    ('rgba8', (1, 2, 3), 'or to 4 in a tuple'), ('rgba8', 'red', "a number.*not to 'red'"),
    ('rgba8', None, 'not to None'), ('depth', (1, 1), 'or to 1 in a tuple'),
])
def test_a_clear_to_what_doesnt_fit_is_refused(gl_ctx, format, value, says):
    with pytest.raises(TlangError, match=says): Texture((4, 4), format).clear(value)


def test_a_level_is_drawn_to(k):
    t, flat, deep = light(levels=3), light(), Texture((8, 8), 'depth', levels=2)
    k.plain.rasterize(4, to=t.level(1), _colour=(1, 2, 3, 4))
    k.plain.rasterize(4, to=[t.level(2)], _colour=(5, 5, 5, 5), area=(0, 0, 1, 2))
    assert np.frombuffer(t.read(level=1), np.float32).tolist() == [1, 2, 3, 4] * 16
    assert np.frombuffer(t.read(level=2), np.float32).tolist() == ([5] * 4 + [0] * 4) * 2
    assert not any(t.read())

    to = [t.level(1), deep.level(1)]
    k.nearest.rasterize(4, to=to, clear=True, _depth=0.0, _colour=(1, 1, 1, 1))
    k.nearest.rasterize(4, to=to, _depth=0.5, _colour=(2, 2, 2, 2))
    assert set(np.frombuffer(t.read(level=1), np.float32)) == {1}
    assert np.frombuffer(deep.read(level=1), np.float32).tolist() == pytest.approx([0.5] * 16)

    # the next texture may have its name
    t.release()
    assert not any(t in map(draw_targets._texture_of, targets) for targets in draw_targets._framebuffers)
    k.plain.rasterize(4, to=flat, _colour=(1, 1, 1, 1))
    assert (pixels(flat) == 1).all()


def test_a_graph_draws_to_levels(k):
    ts, seen, g = Double(lambda: light(levels=3)), Buffer(8), Graph()
    g.swap(ts)
    g.rasterize(k.plain, 4, to=ts.now.level(1), _colour=(1, 1, 1, 1))
    g.rasterize(k.plain, 4, to=ts.now.level(2), _colour=(2, 2, 2, 2))
    g.dispatch(k.peek, _tex=ts.now, items=seen)
    for _ in range(2):
        g.launch()
        assert set(np.frombuffer(ts.now.read(level=1), np.float32)) == {1}
        assert set(np.frombuffer(ts.now.read(level=2), np.float32)) == {2}
        ts.now.clear()
    # two levels don't get in each other's way, and what reads the texture waits for both
    assert [row.split()[1:] for row in str(g).splitlines()] == [['plain', 'plain'], ['peek']]


def test_an_upload_takes_any_layout_of_memory(gl_ctx):
    t, values = light(), np.arange(2048, dtype=np.float32).reshape(8, 16, 16)
    t.upload(values[:, ::2, ::4].copy(order='F'))
    assert (pixels(t)[0] == values[:, ::2, ::4]).all()


def test_layers_are_written_and_copied_to(gl_ctx):
    a, t = light(layers=3), light()
    a.upload(np.full((8, 8, 4), 5, np.float32), layer=1)
    t.clear(7)
    t.copy_to(a, corner=(2, 2), size=(4, 4), layer=2)
    p = pixels(a)
    assert (p[0] == 0).all() and (p[1] == 5).all()
    assert (p[2, :4, :4] == 7).all() and (p[2] == 7).sum() == 64


def test_a_texture_binds_as_moderngls_do(k):
    t, b = light(), Buffer(8)
    k.store.dispatch_for(8, 8, _tex=t, _colour=(3, 0, 0, 0))
    k.peek.dispatch(_tex=t, items=b)
    assert floats(b) == [0, 3]


def test_a_buffer_that_grew_is_bound_again(k):
    b = Buffer(8)
    k.fill.dispatch(items=b, _colour=(2, 0, 0, 0))
    assert floats(b)[0] == 2
    assert not b.fit(8)
    assert b.fit(100) and b.size == 128
    assert not any(b.read())
    k.fill.dispatch()
    assert floats(b)[0] == 2


def test_a_graph_sees_that_a_buffer_grew(k):
    b, g = Buffer(8), Graph()
    g.dispatch(k.fill, items=b)
    for size in (8, 64, 4096):
        b.fit(size)
        b.clear()
        g.launch(_colour=(size, 0, 0, 0))
        assert floats(b)[0] == size


@pytest.mark.parametrize('use', [
    Buffer.read, Buffer.read_late, Buffer.clear, lambda b: b.write(bytes(4)),
])
def test_what_shaders_wrote_to_a_buffer_is_there_first(gl_ctx, monkeypatch, use):
    b, barriers = Buffer(4), []
    monkeypatch.setattr(mgl.Context, 'memory_barrier', lambda _, bits: barriers.append(bits))
    use(b)
    assert barriers == [mgl.BUFFER_UPDATE_BARRIER_BIT]


def test_late_reads_come_in_order(gl_ctx):
    b, seen = Buffer(4), []
    for n in range(8):
        b.write(np.uint32(n).tobytes())
        seen.append(b.read_late())
    assert seen[:2] == [None] * 2
    assert [int.from_bytes(s, 'little') for s in seen[2:]] == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize('parts', [
    [(4, 0), (4, 4)], [(4, 0), (4, 4), (4, 8)], [(4, 0), (8, 4)], [(4, 0), (8, 0), (-1, 0)],
])
def test_late_reads_of_several_parts_keep_apart(gl_ctx, parts):
    b, seen = Buffer(16), {part: [] for part in parts}
    held = [np.arange(4, dtype=np.uint32) + 10 * n for n in range(6)]
    for data in held:
        b.write(data)
        for size, offset in parts: seen[size, offset].append(b.read_late(size, offset))
    for (size, offset), reads in seen.items():
        end = 16 if size < 0 else offset + size
        assert reads == [None, None, *(data.tobytes()[offset:end] for data in held[:4])]
    b.release()


def test_late_reads_of_ever_other_parts_hold_a_bounded_number_of_buffers(gl_ctx, monkeypatch):
    made = []
    def create(*args, **options):
        made.append(create_pinned_buffer(*args, **options))
        return made[-1]

    monkeypatch.setattr(late_copies, 'create_pinned_buffer', create)
    b, seen = Buffer(400), []
    for n in range(100):
        b.read_late(4, 4 * n)
        seen.append(b.read_late(8))
    assert sum(not is_released(copy) for copy in made) <= late_copies.MOST_PARTS + 2
    assert all(seen[2:])  # one that is read every time stays
    b.release()
    assert all(map(is_released, made))


def test_repeated_launch_and_late_copy_avoid_driver_error_queries(k, monkeypatch):
    b, graph = Buffer(8), Graph()
    graph.dispatch(k.fill, items=b)

    def checked_call(*args):
        pytest.fail('a checked GL call can stall submission')

    # warm the graph and allocate all three staging buffers
    values = np.random.default_rng(71).integers(1, 256, size=20)
    with monkeypatch.context() as patch:
        for i, value in enumerate(values):
            if i == 3:
                patch.setattr(gl_raw, 'clear_stale_errors', checked_call)
                patch.setattr(GL, 'glCopyNamedBufferSubData', checked_call)
                patch.setattr(GL, 'glFlush', checked_call)
            graph.launch(_colour=(float(value), 0, 0, 0))
            result = b.read_late(4)
            if i < 2: assert result is None
            else: assert np.frombuffer(result, np.float32)[0] == values[i - 2]
    b.release()


def test_drawing_to_a_texture(k):
    t = light()
    k.plain.rasterize(4, to=t, _colour=(1, 2, 3, 4))
    assert (pixels(t) == [1, 2, 3, 4]).all()
    k.added.rasterize(4, to=t, _colour=(1, 1, 1, 1), instances=2)
    assert (pixels(t) == [3, 4, 5, 6]).all()
    k.added.rasterize(4, to=t, _colour=(1, 1, 1, 1), clear=True)
    assert (pixels(t) == 1).all()
    k.added.rasterize(4, to=t, _colour=(1, 1, 1, 1), clear=(5, 5, 5, 5), scissor=(0, 0, 4, 8))
    assert (pixels(t)[0, :, :4] == 6).all() and (pixels(t)[0, :, 4:] == 5).all()


def test_blending_ends_with_its_draw(k):
    t = light()
    k.added.rasterize(4, to=t)
    k.plain.rasterize(4, to=t)
    assert (pixels(t) == 1).all()


def test_a_draw_uses_its_own_blending_and_depth_test(gl_ctx, k):
    t, depth = light(), Texture((8, 8), 'depth')
    for program, value in (k.plain, 1), (k.plain, 1), (k.added, 2):
        gl_ctx.enable(mgl.BLEND | mgl.DEPTH_TEST)
        gl_ctx.blend_func, gl_ctx.blend_equation = mgl.ADDITIVE_BLENDING, mgl.MAX
        program.rasterize(4, to=[t, depth])
        assert (pixels(t) == value).all()
        assert not get_integer(GL.GL_BLEND) and not get_integer(GL.GL_DEPTH_TEST)
    gl_ctx.blend_equation = mgl.FUNC_ADD


def test_a_draw_in_a_scope_puts_its_framebuffer_back(gl_ctx, k):
    other = gl_ctx.framebuffer([gl_ctx.texture((8, 8), 4)])
    with gl_ctx.scope(other):
        k.plain.rasterize(4, to=light())
        assert get_integer(GL.GL_FRAMEBUFFER_BINDING) == other.glo
    other.release()


def draw_in_a_graph(k, t):
    g = Graph()
    g.rasterize(k.plain, 4, to=t)
    g.launch()


DRAWS = {
    'rasterize': lambda k, t: k.plain.rasterize(4, to=t),
    'indirect': lambda k, t: k.plain.rasterize_indirect(
        Buffer(np.array([4, 1, 0, 0], np.uint32)), to=t),
    'graph': draw_in_a_graph,
}


@pytest.fixture
def small_target(gl_ctx):
    yield lambda: gl_ctx.framebuffer([gl_ctx.texture((8, 8), 4)])
    gl_ctx.detect_framebuffer(0).use()
    drain_errors()


@pytest.mark.parametrize('draw', DRAWS.values(), ids=DRAWS)
@pytest.mark.parametrize('is_released', [False, True])
def test_a_scopes_framebuffer_is_put_back_without_a_ctx_fbo(
        gl_ctx, k, small_target, draw, is_released):
    other, gone, t = small_target(), small_target(), light()
    if is_released:
        gone.use()
        gone.release()
    else: gl_ctx.fbo = None

    with gl_ctx.scope(other):
        for _ in range(2):
            draw(k, t)
            assert get_integer(GL.GL_FRAMEBUFFER_BINDING) == other.glo
            assert gl_ctx.mglo.fbo is other.mglo
    assert (pixels(t) == 1).all()


@pytest.mark.parametrize('draw', DRAWS.values(), ids=DRAWS)
@pytest.mark.parametrize('is_first_draw', [False, True])
def test_a_released_framebuffer_is_not_put_back(gl_ctx, k, small_target, draw, is_first_draw):
    bystander, gone, t = small_target(), small_target(), light()
    if not is_first_draw: draw(k, t)
    gone.use()
    gone.release()
    # the first draw makes a framebuffer, which may take the name of the released one
    if not is_first_draw: GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, bystander.glo)

    draw(k, t)
    assert gl_ctx.error == 'GL_NO_ERROR'
    assert get_integer(GL.GL_FRAMEBUFFER_BINDING) == 0
    assert (pixels(t) == 1).all()


def test_the_depth_test(k):
    t, depth = light(), Texture((8, 8), 'depth')
    k.nearest.rasterize(4, to=[t, depth], clear=True, _depth=0.0, _colour=(1, 1, 1, 1))
    k.nearest.rasterize(4, to=[t, depth], _depth=0.5, _colour=(2, 2, 2, 2))
    assert (pixels(t) == 1).all()
    k.nearest.rasterize(4, to=[t, depth], _depth=-0.5, _colour=(3, 3, 3, 3))
    assert (pixels(t) == 3).all()


def test_a_greater_depth_test_clears_to_the_least(k):
    t, depth = light(), Texture((8, 8), 'depth')
    k.farthest.rasterize(4, to=[t, depth], clear=True, _depth=0.0)
    assert (pixels(t) == 1).all()


def test_a_draw_that_failed_puts_the_framebuffer_back(gl_ctx, k):
    other = gl_ctx.framebuffer([gl_ctx.texture((4, 4), 4)])
    other.use()
    with pytest.raises(Exception): k.plain.rasterize(4, to=light(), clear='red')
    assert gl_ctx.fbo is other


def test_an_array_is_drawn_to(k):
    t = light(layers=2)
    k.plain.rasterize(4, to=t)
    assert (pixels(t)[0] == 1).all()


def test_an_indirect_draw_after_one_at_an_offset(k):
    t, b = light(), Buffer(32)
    b.write(np.array([0, 0, 0, 0, 4, 1, 0, 0], np.uint32))
    k.plain.rasterize_indirect(b, 0, to=t)
    assert (pixels(t) == 0).all()
    k.plain.rasterize_indirect(b, 16, to=t)
    assert (pixels(t) == 1).all()


def test_a_draw_in_a_graph_waits_for_what_it_reads(k):
    t, seen, items, counts, g = light(), Buffer(8), Buffer(8), Buffer(16), Graph()
    g.dispatch(k.fill, items=items)
    g.dispatch(k.count, counts=counts)
    g.rasterize_indirect(k.from_list, counts, to=t, clear=True, items=items)
    g.dispatch(k.peek, _tex=t, items=seen)
    for n in (1, 2, 3):
        g.launch(_colour=(n, 0, 0, 0))
        assert floats(seen)[1] == n
    assert [row.split()[1:] for row in str(g).splitlines()] == \
        [['fill', 'count'], ['from_list'], ['peek']]


def test_a_draws_uniforms_in_a_graph(k):
    s, t, g = light(), light(), Graph()
    g.rasterize(k.plain, 4, to=s, _colour=(1, 1, 1, 1))
    g.rasterize(k.plain, 4, to=t, _colour=(2, 2, 2, 2))
    g.launch()
    assert (pixels(s) == 1).all() and (pixels(t) == 2).all()
    h = Graph()
    h.rasterize(k.plain, 4, to=s)
    for n in (3, 4):
        h.launch(_colour=(n,) * 4)
        assert (pixels(s) == n).all()


def test_a_double_drawn_to_in_a_graph(k):
    d, g = Double(light), Graph()
    g.swap(d)
    g.rasterize(k.from_tex, 4, to=d.now, _tex=d.last)
    g.dispatch_for(k.store, 8, 8, _tex=d.last, _colour=(9, 9, 9, 9))
    for _ in range(3):
        g.launch()
        assert (pixels(d.last) == 9).all()


def test_a_double_the_graph_doesnt_swap_stays_as_it_is(k):
    swapped, still, g = Double(light), Double(light), Graph()
    g.swap(swapped)
    g.dispatch_for(k.store, 8, 8, _tex=swapped.now, _colour=(1, 1, 1, 1))
    g.rasterize(k.reads_and_writes, 4, to=light(), _tex=still)
    for _ in range(3):
        g.launch()
        assert (pixels(still.now)[0, 0, 0] == 1).all() and not pixels(still.last).any()


def test_a_released_target_is_forgotten(gl_ctx, k):
    t = light()
    k.plain.rasterize(4, to=t)
    t.release()
    assert not any(t in targets for targets in draw_targets._framebuffers)
    with pytest.raises(TlangError, match='was released'): k.plain.rasterize(4, to=t)
    g, t = Graph(), light()
    g.rasterize(k.plain, 4, to=t)
    g.launch()
    t.release()
    with pytest.raises(TlangBindingError, match='released'): g.launch()


def test_a_released_target_isnt_in_use(gl_ctx, k):
    gl_ctx.fbo = None  # as in a context without a window
    t = light()
    k.plain.rasterize(4, to=t)
    t.release()
    gl_ctx.framebuffer([gl_ctx.texture((4, 4), 4)])
    assert gl_ctx.error == 'GL_NO_ERROR'


def test_it_may_follow_a_released_framebuffer(gl_ctx, k):
    other, t = gl_ctx.framebuffer([gl_ctx.texture((4, 4), 4)]), light()
    other.use()
    other.release()
    k.plain.rasterize(4, to=t)
    assert (pixels(t) == 1).all()


def test_the_framebuffer_before_it_is_used_again(gl_ctx, k):
    other = gl_ctx.framebuffer([gl_ctx.texture((4, 4), 4)])
    other.use()
    k.plain.rasterize(4, to=light())
    assert gl_ctx.fbo is other and gl_ctx.viewport == (0, 0, 4, 4)


def test_what_cant_be_drawn_to_is_refused(gl_ctx, k):
    with pytest.raises(TlangError, match='Textures or the screen'): k.plain.rasterize(4, to=Buffer(4))
    with pytest.raises(TlangError, match='Textures or the screen'):
        k.plain.rasterize(4, to=gl_ctx.texture((4, 4), 4))


@pytest.mark.parametrize('setting, says', [("blend='ad'", "not 'ad'. Did you mean 'add'"),
                                           ("depth='near'", "not 'near'"), ("cull='back'", "'cull'")])
def test_a_wrong_setting_is_refused(build_manager, make_shader_dir, setting, says):
    text = SHADER.replace("blend='add'", setting)
    with pytest.raises(TlangAttributeError, match=says):
        build_manager(make_shader_dir({'m.tlang': text}), version='450 core')


def test_the_screen_prints():
    assert repr(tlang.screen) == '<the screen>'


def test_consecutive_draws_in_a_graph_reuse_framebuffer_and_state(gl_ctx, k):
    other = gl_ctx.framebuffer([gl_ctx.texture((4, 4), 4)])
    other.use()
    t, g = light(), Graph(gl_ctx)
    g.rasterize(k.added, 4, to=t, clear=True, _colour=(1, 2, 3, 4))
    g.rasterize(k.added, 4, to=t, _colour=(10, 20, 30, 40))
    g.rasterize(k.added, 4, to=t, _colour=(100, 200, 300, 400))
    g.launch()

    use_fb_ops = [op for op in g._ops[0] if op[0] == g._use_fb]
    blend_ops = [op for op in g._ops[0] if op[0] == g._set_blend]
    assert len(use_fb_ops) == 1
    assert len(blend_ops) == 1
    assert gl_ctx.fbo is other
    assert np.allclose(pixels(t), (111, 222, 333, 444))


def test_a_viewport_fits_the_picture_and_a_scissor_crops_it(k):
    t = light()
    k.halves.rasterize(4, to=t, clear=True, viewport=(4, 0, 4, 8))
    assert (pixels(t)[0, :, :, 0] == [0, 0, 0, 0, 1, 1, 2, 2]).all()
    k.halves.rasterize(4, to=t, clear=True, scissor=(2, 0, 4, 8))
    assert (pixels(t)[0, :, :, 0] == [0, 0, 1, 1, 2, 2, 0, 0]).all()
    k.halves.rasterize(4, to=t, clear=True, viewport=(4, 0, 4, 8), scissor=(0, 0, 6, 8))
    assert (pixels(t)[0, :, :, 0] == [0, 0, 0, 0, 1, 1, 0, 0]).all()
    k.halves.rasterize(4, to=t, clear=True)
    assert (pixels(t)[0, :, :, 0] == [1, 1, 1, 1, 2, 2, 2, 2]).all()


def test_an_indirect_draw_takes_a_viewport_and_a_scissor(k):
    t, counts = light(), Buffer(np.array([4, 1, 0, 0], np.uint32))
    k.halves.rasterize_indirect(counts, to=t, viewport=(4, 0, 4, 8), scissor=(0, 0, 6, 8))
    assert (pixels(t)[0, :, :, 0] == [0, 0, 0, 0, 1, 1, 0, 0]).all()
    k.halves.rasterize_indirect(counts, to=t)
    assert (pixels(t)[0, :, :, 0] == [1, 1, 1, 1, 2, 2, 2, 2]).all()


def test_a_draws_viewport_ends_with_it(gl_ctx, k):
    other = gl_ctx.framebuffer([gl_ctx.texture((8, 8), 4)])
    other.viewport = 1, 2, 3, 4
    other.use()
    k.plain.rasterize(4, to=light(), viewport=(0, 0, 2, 2))
    assert tuple(GL.glGetIntegerv(GL.GL_VIEWPORT)) == (1, 2, 3, 4)
    k.plain.rasterize(4, to=other, viewport=(0, 0, 2, 2))
    assert other.viewport == tuple(GL.glGetIntegerv(GL.GL_VIEWPORT)) == (1, 2, 3, 4)
    with pytest.raises(Exception): k.plain.rasterize(4, to=other, viewport=(0, 0, 2, 2), clear='red')
    assert other.viewport == (1, 2, 3, 4)


def test_viewports_and_scissors_in_a_graph_match_the_draws(gl_ctx, k):
    rng = np.random.default_rng(8)

    def rect() -> tuple[int, ...] | None:
        return None if rng.random() < 0.4 else tuple(int(n) for n in rng.integers(0, 9, 4))

    for _ in range(20):
        ours, theirs, g = [light(), light()], [light(), light()], Graph()
        for _ in range(6):
            to, colour = rng.integers(2), tuple(float(n) for n in rng.integers(1, 9, 4))
            options = dict(viewport=rect(), scissor=rect(), clear=bool(rng.random() < 0.3))
            program = k.added if rng.random() < 0.5 else k.plain
            program.rasterize(4, to=theirs[to], _colour=colour, **options)
            g.rasterize(program, 4, to=ours[to], _colour=colour, **options)
        g.launch()
        for a, b in zip(ours, theirs): assert (pixels(a) == pixels(b)).all()


def test_area_is_the_old_name_of_scissor(k):
    t = light()
    for draw in (lambda **o: k.halves.rasterize(4, to=t, clear=True, **o),
                 lambda **o: Graph().rasterize(k.halves, 4, to=t, **o)):
        with pytest.warns(DeprecationWarning, match='called scissor=') as warned: draw(area=(2, 0, 4, 8))
        assert warned[0].filename == __file__
        with pytest.raises(TlangError, match='scissor= or area='):
            draw(area=(2, 0, 4, 8), scissor=(2, 0, 4, 8))
    assert (pixels(t)[0, :, :, 0] == [0, 0, 1, 1, 2, 2, 0, 0]).all()


@pytest.mark.parametrize('rect', [(0, 0, 4), 4, (0, 0, -1, 4), (0, 0, 'x', 4)])
def test_a_rectangle_that_isnt_one_is_refused(k, rect):
    for name in ('viewport', 'scissor'):
        with pytest.raises(TlangError, match=rf'{name}= is \(x, y, width, height\)'):
            k.plain.rasterize(4, to=light(), **{name: rect})


def test_a_uniform_named_as_an_argument_is_still_set(build_manager, make_shader_dir):
    source = SHADER.replace('_colour', 'viewport')
    plain, t = build_manager(make_shader_dir({'m.tlang': source}), version='450 core').m.plain, light()
    plain.rasterize(4, to=t, viewport=(1, 2, 3, 4), scissor=(0, 0, 4, 8))
    assert (pixels(t)[0, :, :4] == [1, 2, 3, 4]).all() and not pixels(t)[0, :, 4:].any()


def test_the_screen_is_drawn_to_at_the_size_it_was_told(gl_ctx, k, monkeypatch):
    window = gl_ctx.framebuffer([gl_ctx.texture((8, 8), 4, dtype='f4')])
    window.viewport = 0, 0, 4, 4  # as big as it was when the context was made
    monkeypatch.setattr(gl_ctx, '_screen', window)

    def covered() -> int:
        k.plain.rasterize(4, to=tlang.screen, clear=True)
        return int(np.frombuffer(window.read(components=1, dtype='f4'), np.float32).sum())

    assert tlang.screen.size == (4, 4) and covered() == 16
    tlang.screen.size = 8, 6
    assert tlang.screen.size == (8, 6) and covered() == 48
    gl_ctx.screen.viewport = 0, 0, 2, 2
    assert tlang.screen.size == (2, 2) and covered() == 4


def test_a_graph_draws_to_the_screen_at_its_size_of_the_moment(gl_ctx, k, monkeypatch):
    window = gl_ctx.simple_framebuffer((8, 8), dtype='f4')
    monkeypatch.setattr(gl_ctx, '_screen', window)
    g = Graph()
    g.rasterize(k.plain, 4, to=tlang.screen, clear=True)

    def covered():
        g.launch()
        return int(np.frombuffer(window.read(components=1, dtype='f4'), np.float32).sum())

    tlang.screen.size = 4, 4
    assert covered() == 16
    tlang.screen.size = 8, 6
    assert covered() == 48
    gl_ctx.screen.viewport = 0, 0, 2, 2
    assert covered() == 4


def test_a_depth_test_needs_a_depth(gl_ctx, k):
    t, counts = light(), Buffer(np.array([4, 1, 0, 0], np.uint32))
    for draw in (lambda: k.nearest.rasterize(4, to=t), lambda: k.nearest.rasterize(4, to=[t]),
                 lambda: k.nearest.rasterize_indirect(counts, to=t)):
        with pytest.raises(TlangBindingError, match="'nearest' has a depth.*add a depth"): draw()
    g = Graph()
    g.rasterize(k.nearest, 4, to=t)
    with pytest.raises(TlangBindingError, match="'nearest' has a depth test"): g.launch()
    k.plain.rasterize(4, to=t)


def test_the_screens_depth_is_asked_for_once(gl_ctx, k, monkeypatch):
    monkeypatch.setattr(gl_ctx, '_screen', gl_ctx.framebuffer([gl_ctx.texture((8, 8), 4)]))
    with pytest.raises(TlangBindingError, match='ask for a depth buffer when you make the window'):
        k.nearest.rasterize(4, to=tlang.screen)

    monkeypatch.setattr(gl_ctx, '_screen', gl_ctx.simple_framebuffer((8, 8)))
    k.nearest.rasterize(4, to=tlang.screen, clear=True)
    monkeypatch.setattr(GL, 'glGetNamedFramebufferAttachmentParameteriv',
                        lambda *_: pytest.fail('asked again'))
    k.nearest.rasterize(4, to=tlang.screen, clear=True)
    assert any(gl_ctx.screen.read())


def test_a_second_depth_texture_is_refused(k):
    depths = [Texture((8, 8), 'depth') for _ in range(2)]
    with pytest.raises(TlangError, match='one depth texture, and to= has 2'):
        k.nearest.rasterize(4, to=[light(), *depths])


@pytest.mark.parametrize('format, dtype', [
    ('r32ui', np.uint32), ('rgba32i', np.int32), ('rg8ui', np.uint8)])
def test_a_target_of_integers_is_cleared_to_a_colour(gl_ctx, k, format, dtype):
    t, g = Texture((4, 4), format), Graph()
    t.clear(9)
    k.plain.rasterize(0, to=t, clear=(7.0, 6, 5, 4))
    channels = len(format) - len(format.lstrip('rgba'))
    held = np.frombuffer(t.read(), dtype).reshape(-1, channels)
    assert (held == [7, 6, 5, 4][:channels]).all()
    g.rasterize(k.plain, 0, to=t, clear=True)
    g.launch()
    assert not any(t.read())
    assert gl_ctx.error == 'GL_NO_ERROR'


def test_integers_floats_and_depth_are_cleared_together(k):
    ids, colour, depth = Texture((8, 8), 'r32i'), light(), Texture((8, 8), 'depth')
    k.nearest.rasterize(0, to=[ids, colour, depth], clear=(-3, 0.5, 2, 1))
    assert (np.frombuffer(ids.read(), np.int32) == -3).all()
    assert (pixels(colour) == [-3, 0.5, 2, 1]).all()
    assert (np.frombuffer(depth.read(), np.float32) == 1).all()
    k.farthest.rasterize(0, to=[ids, colour, depth], clear=True)
    assert not any(depth.read())


def test_a_first_draw_that_writes_nothing_asks_the_driver_nothing(
    gl_ctx, make_shader_dir, build_manager, monkeypatch,
):
    source = """
[program('reads', vertex='corner', fragment='shows', shape='triangle_strip')]
[program('writes', vertex='corner', fragment='counts', shape='triangle_strip')]
[buffer] float shown[];
[buffer] uint counted[];
layout(location = 0) out vec4 colour;
[vertex] void corner() {
    gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0, 0.0, 1.0);
}
[fragment] void shows() { colour = vec4(shown[0]); }
[fragment] void counts() { atomicAdd(counted[0], 1u); colour = vec4(1.0); }
"""
    shader = build_manager(make_shader_dir({'first.tlang': source})).first
    asked, real = [], graph_passes.usage_of
    monkeypatch.setattr(graph_passes, 'usage_of', lambda a: (asked.append(a.name), real(a))[1])
    target = Texture((4, 4), 'rgba8')

    shader.reads.rasterize(4, to=target, shown=Buffer(np.ones(1, 'f4')))
    assert not asked and shader.reads._write_bits() == 0

    counted = Buffer(np.zeros(1, 'u4'))
    shader.writes.rasterize(4, to=target, counted=counted)
    assert shader.writes._write_bits() & mgl.SHADER_STORAGE_BARRIER_BIT
    assert np.frombuffer(counted.read(), 'u4')[0] == 16
