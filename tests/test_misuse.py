# -------------------------------------------------------------
# @file          test_misuse.py
# @description   What is said of buffers, uniforms and the rest that are used wrongly.
# -------------------------------------------------------------

import numpy as np
import pytest

import tlang
from tlang import Buffer, Double, Graph, Texture, invalidate_bindings
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.errors import TlangBindingError, TlangError

pytestmark = pytest.mark.gl

SHADER = """
[buffer] uint src[];
[buffer] uint dst[];
uniform int amount;
uniform vec2 pair;
uniform mat4 view;
uniform sampler2D tex;
layout(binding=0, offset=0) uniform atomic_uint hits;
layout(binding=0, offset=4) uniform atomic_uint misses;

[compute(1)] void copy() { dst[0] = src[0] + uint(amount); }
[compute(1)] void paired() { dst[0] = uint(pair.x * 10.0 + pair.y); }
[compute(1)] void seen() { dst[0] = uint(view[0].x); }
[compute(1)] void peek() { dst[0] = uint(tex[ivec2(0)].x); }
[compute(1)] void tally() { atomicCounterIncrement(hits); atomicCounterIncrement(misses); }
"""


@pytest.fixture
def k(gl_ctx, make_shader_dir, build_manager):
    yield build_manager(make_shader_dir({'main.tlang': SHADER}), version='450 core').main
    assert gl_ctx.error == 'GL_NO_ERROR'


def uints(*values: int) -> Buffer:
    return Buffer(np.array(values, np.uint32))


def first(b: Buffer) -> int:
    return int(np.frombuffer(b.read(4), np.uint32)[0])


# buffers

def test_a_buffers_size_may_be_numpys(gl_ctx):
    b = Buffer(np.int64(16))
    assert b.size == 16 and not any(b.read())
    assert b.fit(np.int64(20)) and b.size == 32


@pytest.mark.parametrize('size', [0, -1, 2 ** 31, b''])
def test_a_buffer_of_no_size_is_refused(gl_ctx, size):
    with pytest.raises(TlangError, match='a Buffer is 1 to 2147483647 bytes, not'): Buffer(size)


def test_a_buffer_takes_any_layout_of_memory(gl_ctx):
    values = np.arange(16, dtype=np.uint32)
    b = Buffer(values[::2])
    b.write(values[1::4], 16)
    assert np.frombuffer(b.read(), np.uint32).tolist() == [0, 2, 4, 6, 1, 5, 9, 13]


@pytest.mark.parametrize('use', [
    lambda b: b.read(32), lambda b: b.read(8, 12), lambda b: b.read(offset=-4), lambda b: b.read_late(32),
    lambda b: b.write(bytes(32)), lambda b: b.write(bytes(8), 12),
])
def test_bytes_past_a_buffers_end_are_refused(gl_ctx, use):
    with pytest.raises(TlangError, match='<Buffer of 16 bytes> has no'): use(Buffer(16))


def test_nothing_is_read_and_written(gl_ctx):
    b = Buffer(16)
    b.write(b'')
    assert b.read(0) == b''


# what was released

@pytest.mark.parametrize('use', [
    lambda: Buffer(16).read(), lambda: Buffer(16).write(bytes(4)), lambda: Buffer(16).fit(64),
])
def test_a_released_buffer_says_so(gl_ctx, monkeypatch, use):
    made = Buffer.__init__
    monkeypatch.setattr(Buffer, '__init__', lambda self, n: (made(self, n), self.release(), self.release())[0])
    with pytest.raises(TlangError, match='the Buffer was released'): use()


def test_a_released_texture_says_so(gl_ctx):
    t = Texture((4, 4))
    t.release()
    t.release()
    for use in (t.read, t.clear, lambda: t.upload(bytes(64)), lambda: t.copy_to(Texture((4, 4)))):
        with pytest.raises(TlangError, match='<Texture rgba8 4x4> was released'): use()


@pytest.mark.parametrize('raw', [False, True])
def test_a_kernel_isnt_run_with_what_was_released(k, raw):
    t, b = Texture((4, 4)), Buffer(16)
    k.peek.dispatch(tex=t.gl if raw else t, dst=b)
    t.gl.release() if raw else t.release()
    if raw: invalidate_bindings()
    for given in ({}, {'tex': t}):
        with pytest.raises(TlangBindingError, match="dispatched with 'tex', which was released"):
            k.peek.dispatch(**given)
    b.release()
    with pytest.raises(TlangBindingError, match="dispatched with 'dst', which was released"):
        k.peek.dispatch(tex=Texture((4, 4)))


def test_a_graph_isnt_launched_with_what_was_released(k):
    for before in (True, False):
        g, a, b = Graph(), uints(1), uints(2)
        g.dispatch(k.copy, src=a, dst=b, amount=1)
        if not before: g.launch()
        a.release()
        with pytest.raises(TlangBindingError, match='<Buffer, released> is in the graph'): g.launch()


# uniforms

@pytest.mark.parametrize('kernel, given, says', [
    ('paired', dict(pair=(1, 2, 3)), r"can't set the vec2 'pair' to \(1, 2, 3\)"),
    ('paired', dict(pair=3), "can't set the vec2 'pair' to 3"),
    ('copy', dict(amount=1.5), "can't set the int 'amount' to 1.5"),
    ('copy', dict(amount=None), "can't set the int 'amount' to None"),
    ('seen', dict(view=np.eye(4)), "can't set the mat4 'view' to [^:]*: a matrix is 16 numbers in a row"),
])
def test_a_uniform_that_doesnt_fit(k, kernel, given, says):
    kernel, rest = getattr(k, kernel), {'dst': uints(0), 'src': uints(0)}
    if kernel.name != 'copy': del rest['src']
    with pytest.raises(TlangBindingError, match=f"Kernel '{kernel.name}' {says}"): kernel.dispatch(**rest, **given)

    g = Graph()
    g.dispatch(kernel, **rest)
    for _ in range(2):
        with pytest.raises(TlangBindingError, match=says): g.launch(**given)
    g.clear()
    g.dispatch(kernel, **rest, **given)
    g.dispatch(kernel, **rest, **{name: (1, 2) for name in given})
    with pytest.raises(TlangBindingError, match="can't set the"): g.launch()


def test_a_counter_is_bound_by_one_that_shares_its_binding(k):
    b = uints(0, 0)
    for _ in range(2): k.tally.dispatch(hits=b)
    assert np.frombuffer(b.read(), np.uint32).tolist() == [2, 2]


# what GL would ignore

@pytest.mark.parametrize('kwargs', [dict(layers=2), dict(size=(4, 4, 2)), dict(format='rgba8ui')])
def test_a_texture_of_another_kind_than_the_sampler(k, kwargs):
    t = Texture(**dict(size=(4, 4)) | kwargs)
    with pytest.raises(TlangBindingError, match=r"got a <Texture .*> for 'tex', .* sampler \(sampler2D\)"):
        k.peek.bind(tex=t)


@pytest.mark.parametrize('place', [(4,), (-16,), (256,), (0, 0)])
def test_a_range_gl_cant_bind(k, place):
    b = Buffer(256)
    with pytest.raises(TlangBindingError, match="can't bind .* as 'src': it must start within it"):
        k.copy.bind(src=(b, *place))
    g = Graph()
    g.dispatch(k.copy, src=(b, *place), dst=Buffer(16), amount=1)
    with pytest.raises(TlangBindingError, match="can't bind .* as 'src'"): g.launch()


@pytest.mark.parametrize('groups', [(-1,), (1.0,), ((1, 1),), (None,)])
def test_a_wrong_number_of_groups(k, groups):
    given = dict(src=uints(0), dst=uints(0), amount=1)
    for run in (k.copy.dispatch, lambda *a, **b: Graph().dispatch(k.copy, *a, **b)):
        with pytest.raises(TlangError, match='takes whole numbers of work groups, not'): run(*groups, **given)


@pytest.mark.parametrize('counts, offset, says', [
    (4, 0, 'takes a buffer of counts, not 4'), ((1, 1), 0, 'a buffer of 8 has none at 0'),
    ((1, 1, 1), 2, 'has none at 2'), ((1, 1, 1), -4, 'has none at -4'),
])
def test_wrong_indirect_counts(k, counts, offset, says):
    given, counts = dict(src=uints(0), dst=uints(0), amount=1), uints(*counts) if counts != 4 else 4
    with pytest.raises(TlangBindingError, match=says): k.copy.dispatch_indirect(counts, offset, **given)
    g = Graph()
    g.dispatch_indirect(k.copy, counts, offset, **given)
    with pytest.raises(TlangBindingError, match=says): g.launch()


@pytest.mark.parametrize('size', [3, 12, 16, 4096])
def test_a_buffer_of_any_size_is_cleared(gl_ctx, size):
    b = Buffer(bytes([7]) * size)
    b.clear()
    assert b.read() == bytes(size)


# what would be ignored

def test_a_size_has_no_name(k):
    with pytest.raises(TlangError, match=r"given 'x'.*A size has no name"): k.copy.dispatch(x=8)


@pytest.mark.parametrize('wrong', [
    lambda g, k: g.dispatch('copy', 1), lambda g, k: g.dispatch_for('copy', 1),
    lambda g, k: g.rasterize(k.copy, 3, to=tlang.screen), lambda g, k: g.swap(uints(1)),
    lambda g, k: g.call(3), lambda g, k: g.call(print, reads=uints(1)),
])
def test_a_graph_says_what_it_takes(k, wrong):
    with pytest.raises(TlangError, match='a graph|reads= and writes='): wrong(Graph(), k)


def test_there_may_be_no_screen(gl_ctx):
    if gl_ctx.screen is not None: pytest.skip('there is a window')
    with pytest.raises(TlangError, match='no window'): tlang.screen.size
    with pytest.raises(TlangError, match='no window'): tlang.screen.size = 4, 4


def test_pixels_of_another_type(gl_ctx):
    with pytest.raises(TlangError, match="can't take pixels of int32"):
        Texture((2, 2), 'r32f').upload(np.zeros((2, 2), np.int32))


def test_a_doubles_or_a_levels_format_is_checked(gl_ctx, make_shader_dir, build_manager):
    source = 'uniform writeonly image2D _out;\n[compute]\nvoid k() { _out[ivec2(0)] = vec4(1.0); }\n'
    kernel = build_manager(make_shader_dir({'main.tlang': source})).main.k
    for wrong in Double(lambda: Texture((4, 4), 'r32ui')), Texture((4, 4), 'r32ui').level(0):
        with pytest.raises(TlangError): kernel.bind(_out=wrong)
    kernel.dispatch(_out=Double(lambda: Texture((4, 4), 'r32f')))
    kernel.dispatch(_out=Texture((4, 4), 'r32f').level(0))


PLAIN_GLSL = 'layout(local_size_x = 8) in;\nvoid main() {}\n'


def test_a_main_that_is_no_entry_point_is_warned_of(caplog):
    ShaderProcessor('ported', PLAIN_GLSL)
    assert 'ported:2' in caplog.text and 'Put [compute(8)] above it' in caplog.text


@pytest.mark.parametrize('src', [
    '[compute(8)] void main() {}', '[compute(8)] void k() {}\nvoid main() {}', 'void domain() {}',
    '// void main() {}\nvoid f() {}',
])
def test_no_other_main_is_warned_of(caplog, src):
    ShaderProcessor('fine', src)
    assert 'entry point' not in caplog.text
