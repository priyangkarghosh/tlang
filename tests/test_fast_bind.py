# -------------------------------------------------------------
# @file          test_fast_bind.py
# @description   `Kernel.bind` and `dispatch` fast paths: an unchanged rebind records nothing, a
#                changed one takes effect, a unit another kernel overwrote is rewritten before
#                the dispatch that needs it, and a dead resource is still caught.
# -------------------------------------------------------------

import struct

import numpy as np
import pytest

from tlang.errors import TlangBindingError
from tlang.runtime import kernel as kernel_module

SRC = '''\
uniform sampler2D tex;
uniform float scale;
uniform vec2 offset;
layout(std430) buffer Result { uint value; };

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_one() {
    value = uint(texelFetch(tex, ivec2(0, 0), 0).r * 255.0 + 0.5) * uint(scale) + uint(offset.x + offset.y);
}

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_two() {
    value = uint(texelFetch(tex, ivec2(0, 0), 0).r * 255.0 + 0.5) * uint(scale) + uint(offset.x + offset.y);
}
'''


@pytest.fixture
def rig(gl_ctx, make_shader_dir, build_manager):
    shader = build_manager(make_shader_dir({'fast.tlang': SRC})).get_shader('fast')
    made = []

    def texture(v):
        made.append(t := gl_ctx.texture((1, 1), 1, data=bytes([v])))
        return t

    def result():
        made.append(b := gl_ctx.buffer(reserve=4))
        return b

    yield shader.get_kernel('cs_one'), shader.get_kernel('cs_two'), texture, result
    for r in made: r.release()


def _read(buf) -> int:
    return struct.unpack('I', buf.read())[0]


@pytest.mark.gl
def test_unchanged_bind_records_nothing_and_changed_bind_takes_effect(rig):
    one, _, texture, result = rig
    tex, out = texture(10), result()
    one.bind(tex=tex, scale=2.0, offset=(0.0, 0.0), Result=out)
    one.dispatch()
    assert _read(out) == 20

    generation = kernel_module.texture_table_generation()
    one.bind(tex=tex, scale=2.0, offset=(0.0, 0.0), Result=out)
    assert one._bound_texture_generation == generation  # not forced stale
    one.dispatch()
    assert kernel_module.texture_table_generation() == generation  # nothing re-asserted
    assert _read(out) == 20

    one.bind(scale=3.0)
    one.dispatch()
    assert _read(out) == 30
    one.bind(tex=texture(7))
    one.dispatch()
    assert _read(out) == 21
    one.bind(offset=(1.0, 2.0))
    one.dispatch()
    assert _read(out) == 24


@pytest.mark.gl
def test_uniform_array_mutated_in_place_is_still_applied(rig):
    one, _, texture, result = rig
    out = result()
    offset = np.array([1.0, 1.0], dtype='f4')
    one.bind(tex=texture(1), scale=1.0, offset=offset, Result=out)
    one.dispatch()
    assert _read(out) == 3
    offset[:] = (4.0, 4.0)
    one.bind(offset=offset)
    one.dispatch()
    assert _read(out) == 9


@pytest.mark.gl
def test_unit_overwritten_by_another_kernel_is_rewritten(rig):
    one, two, texture, result = rig
    assert one.texture_units['tex'] == two.texture_units['tex']  # the two kernels share a unit
    t1, t2, out1, out2 = texture(5), texture(9), result(), result()
    for _ in range(3):
        one.bind(tex=t1, scale=1.0, offset=(0.0, 0.0), Result=out1)
        two.bind(tex=t2, scale=1.0, offset=(0.0, 0.0), Result=out2)
        one.dispatch()  # two's records are untouched, but the unit holds t2 after two's dispatch
        two.dispatch()
        assert (_read(out1), _read(out2)) == (5, 9)
    one.bind(tex=t1)  # unchanged, yet the unit holds t2
    one.dispatch()
    assert _read(out1) == 5


class _Mortal:
    """A texture stand-in that can report its own death."""

    def __init__(self, texture):
        self.texture, self.alive = texture, True

    def use(self, unit):
        self.texture.use(unit)


@pytest.mark.gl
def test_dead_resource_is_still_caught_after_unchanged_binds(rig):
    one, _, texture, result = rig
    out = result()
    mortal = _Mortal(texture(3))
    one.bind_ssbo('Result', out)
    one.set_uniforms(scale=1.0, offset=(0.0, 0.0))
    one.bind_texture('tex', mortal)
    one.dispatch()
    one.bind_texture('tex', mortal)
    one.dispatch()
    mortal.alive = False
    with pytest.raises(TlangBindingError, match="texture bound to 'tex' has been freed"):
        one.dispatch()
    one.bind_texture('tex', texture(3))  # rebinding something else clears it
    one.dispatch()


@pytest.mark.gl
def test_missing_required_texture_still_raises_and_allow_unbound_still_opts_out(rig):
    one, _, texture, result = rig
    one.bind_ssbo('Result', result())
    one.set_uniforms(scale=1.0, offset=(0.0, 0.0))
    with pytest.raises(TlangBindingError, match='required texture'):
        one.dispatch()
    one.dispatch(allow_unbound={'tex'})
