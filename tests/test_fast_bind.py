# -------------------------------------------------------------
# @file          test_fast_bind.py
# @description   `Kernel.bind` and `dispatch` fast paths: an unchanged rebind records nothing, a
#                changed one takes effect, a unit another kernel overwrote is rewritten before
#                the dispatch that needs it, and a dead resource is still caught.
# -------------------------------------------------------------

import random
import struct

import numpy as np
import pytest

from tlang import Buffer
from tlang.errors import TlangBindingError
from tlang.runtime.binding_shadow import TEXTURES

SRC = '''\
uniform sampler2D tex;
uniform float scale;
uniform vec2 offset;
layout(std430) buffer Result { uint value; };

[compute(1)]
void cs_one() {
    value = uint(texelFetch(tex, ivec2(0, 0), 0).r * 255.0 + 0.5) * uint(scale) + uint(offset.x + offset.y);
}

[compute(1)]
void cs_two() {
    value = uint(texelFetch(tex, ivec2(0, 0), 0).r * 255.0 + 0.5) * uint(scale) + uint(offset.x + offset.y);
}
'''


@pytest.fixture
def rig(gl_ctx, make_shader_dir, build_manager):
    shader = build_manager(make_shader_dir({'fast.tlang': SRC}))['fast']
    made = []

    def texture(v):
        made.append(t := gl_ctx.texture((1, 1), 1, data=bytes([v])))
        return t

    def result():
        made.append(b := gl_ctx.buffer(reserve=4))
        return b

    yield shader.kernels['cs_one'], shader.kernels['cs_two'], texture, result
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

    generation = TEXTURES.generation
    one.bind(tex=tex, scale=2.0, offset=(0.0, 0.0), Result=out)
    assert one._bound_texture_generation == generation  # not forced stale
    one.dispatch()
    assert TEXTURES.generation == generation  # nothing re-asserted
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


@pytest.mark.gl
def test_missing_required_texture_still_raises_and_allow_unbound_still_opts_out(rig):
    one, _, texture, result = rig
    one.bind(Result=result())
    one.bind(scale=1.0, offset=(0.0, 0.0))
    with pytest.raises(TlangBindingError, match='nothing bound for: tex'):
        one.dispatch()
    one.dispatch(allow_unbound={'tex'})


EDGES = (0, 1, -1, 2**31 - 1, 2**31, -2**31, -2**31 - 1, 2**32 - 1, 2**32, True, 0.5, -0.0, 1e30)


@pytest.mark.gl
def test_uniforms_are_set_as_moderngl_sets_them(gl_ctx, make_shader_dir, build_manager):
    types = [f'{scalar}{n}' for scalar in ('vec', 'ivec', 'uvec') for n in (2, 3, 4)]
    types += ['float', 'int', 'uint']
    declared = '\n'.join(f'uniform {t} u_{t};' for t in types)
    used = ' + '.join(f'float(u_{t}{"" if t in ("float", "int", "uint") else ".x"})' for t in types)
    source = f'{declared}\n[buffer] float result[];\n[compute(1)] void cs() {{ result[0] = {used}; }}'
    kernel = build_manager(make_shader_dir({'types.tlang': source})).types.cs

    rng = random.Random(7)
    for _ in range(600):
        glsl = rng.choice(types)
        name, n = f'u_{glsl}', int(glsl[-1]) if glsl[-1].isdigit() else 1
        value = tuple(rng.choice(EDGES) for _ in range(n)) if n > 1 else rng.choice(EDGES)
        uniform = kernel.mglo[name]
        before = uniform.read()
        try: uniform.value = value
        except Exception: expected = None
        else: expected = uniform.read()
        uniform.write(before)

        kernel._uniform_cache.pop(name, None)
        kernel._immutable_uniforms.pop(name, None)
        if expected is None:
            with pytest.raises(TlangBindingError): kernel.bind(**{name: value})
            assert uniform.read() == before
        else:
            kernel.bind(**{name: value})
            assert uniform.read() == expected, (glsl, value)


@pytest.mark.gl
def test_nothing_is_bound_if_a_later_value_does_not_fit(rig):
    one, _, texture, result = rig
    one.bind(tex=texture(1), scale=1.0, offset=(0.0, 0.0), Result=result())
    with pytest.raises(TlangBindingError): one.bind(scale=5.0, tex=3)
    with pytest.raises(TlangBindingError): one.bind(scale=5.0, offset=(texture(2), 1.0))
    assert one.mglo['scale'].value == 1.0


@pytest.mark.gl
def test_an_equal_tuple_of_textures_is_not_bound_again(rig, make_shader_dir, build_manager):
    _, _, texture, result = rig
    source = ('uniform sampler2D _layers[2];\n[buffer] float seen[];\n[compute(1)] void cs() {\n'
              '    seen[0] = texelFetch(_layers[0], ivec2(0), 0).r;\n'
              '    seen[1] = texelFetch(_layers[1], ivec2(0), 0).r;\n}\n')
    kernel = build_manager(make_shader_dir({'layers.tlang': source})).layers.cs
    a, b, seen = texture(51), texture(102), Buffer(8)

    kernel.dispatch(_layers=(a, b), seen=seen)
    kernel.bind(_layers=(a, b))
    assert kernel._bound_texture_generation == TEXTURES.generation
    kernel.dispatch(_layers=(b, a), seen=seen)
    assert np.frombuffer(seen.read(), 'f4') == pytest.approx([0.4, 0.2])


@pytest.mark.gl
def test_a_uniform_last_set_from_numpy_is_compared_as_any_other(rig, make_shader_dir, build_manager):
    one = rig[0]
    one.bind(scale=np.float32(1.0))
    with pytest.raises(TlangBindingError): one.bind(scale=(1.0, 2.0))

    source = 'uniform double x;\n[buffer] double seen[];\n[compute(1)] void cs() { seen[0] = x; }\n'
    kernel = build_manager(make_shader_dir({'exact.tlang': source})).exact.cs
    kernel.bind(x=np.float32(0.1))
    kernel.bind(x=0.1)
    assert kernel.mglo['x'].value == 0.1
