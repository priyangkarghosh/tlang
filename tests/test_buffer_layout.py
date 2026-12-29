# -------------------------------------------------------------
# @file          test_buffer_layout.py
# @description   A buffer's layout, from the shaders that declare it.
# -------------------------------------------------------------

import numpy as np
import pytest

from tlang.errors import TlangError

pytestmark = pytest.mark.gl

SRC = '''\
struct Args { uvec4 groups; uint seen; float gain; };
struct Look { vec3 outside; float from; ivec2 texel; float near; float w[3]; };
struct Looks { uvec4 groups; uint count; Look looks[]; };
struct Pair { vec2 a; float b; };
struct Mixed { mat3 turn; Pair pairs[2]; vec3 v[2]; bool on; Pair one; mat2 last; };

[buffer] Args args;
[buffer] Looks nearLooks;
[buffer] vec3 threes[];
[buffer] float floats[];
[buffer] Look items[];
[buffer] Mixed mixed;
layout(std430) buffer Raw { uint count; Pair fixedPairs[4]; float grid[][3]; };
layout(std140) uniform Globals { vec3 sun; float q; vec2 arr[3]; Pair s[2]; };
[buffer] uint unused[];

[compute(1)]
void fill() {
    args.groups = uvec4(1, 2, 3, 4);
    args.gain = 0.5;
    nearLooks.looks[1].texel = ivec2(7, 8);
    nearLooks.looks[1].w[2] = q + s[1].b + arr[1].x + sun.z;
    threes[1] = vec3(1, 2, 3);
    floats[2] = 6.0;
    items[1].near = 2.0;
    mixed.turn[1] = vec3(1, 2, 3);
    mixed.pairs[1].b = 4.0;
    mixed.v[1] = vec3(5, 6, 7);
    mixed.on = true;
    mixed.one.b = 8.0;
    mixed.last[1] = vec2(9, 10);
    fixedPairs[3].b = 11.0;
    grid[1][2] = 12.0;
}
'''
SIZES = {'args': None, 'nearLooks': 2, 'threes': 2, 'floats': 3, 'items': 2, 'mixed': None, 'Raw': 2}


@pytest.fixture
def shaders(build_manager, make_shader_dir):
    return build_manager(make_shader_dir({'m.tlang': SRC}))


@pytest.fixture
def filled(shaders, gl_ctx):
    """Each buffer as numpy reads it, after the kernel filled it."""
    buffers = {}
    for name, count in SIZES.items():
        buffers[name] = gl_ctx.buffer(reserve=shaders.layout(name).size(count))
        buffers[name].clear()

    layout = shaders.layout('Globals')
    assert shaders.layout('Globals') is layout
    uniforms = np.zeros((), layout.dtype)
    uniforms['sun'], uniforms['q'] = (1, 2, 3), 4
    uniforms['arr'][1][0], uniforms['s'][1]['b'] = 5, 6
    buffers['Globals'] = gl_ctx.buffer(uniforms.tobytes())
    assert buffers['Globals'].size == layout.size()
    shaders.fill.dispatch(**buffers)

    def read(name):
        layout, data = shaders.layout(name), buffers[name].read()
        start = layout.size(0) if SIZES.get(name) else 0
        return np.frombuffer(data, layout.dtype, offset=start)
    return read


def test_a_struct_reads_back(filled):
    args, = filled('args')
    assert args['groups'].tolist() == [1, 2, 3, 4] and args['gain'] == 0.5


def test_an_array_after_a_header_reads_back(filled):
    looks = filled('nearLooks')
    assert len(looks) == 2
    assert looks[1]['texel'].tolist() == [7, 8]
    assert looks[1]['w'].tolist() == [0, 0, 3 + 4 + 5 + 6]


def test_arrays_read_back(filled):
    assert filled('threes').reshape(2, -1)[1, :3].tolist() == [1, 2, 3]
    assert filled('floats').tolist() == [0, 0, 6]
    assert filled('items')['near'].tolist() == [0, 2]


def test_every_kind_of_member_reads_back(filled, gl_ctx):
    try: mixed, = filled('mixed')
    except TlangError as e:
        # Mesa leaves out most of `pairs`, which is an error and not a wrong layout
        if 'Mesa' not in gl_ctx.info['GL_VERSION']: raise
        pytest.skip(str(e))
    assert mixed['turn'][1, :3].tolist() == [1, 2, 3]
    assert mixed['pairs']['b'].tolist() == [0, 4]
    assert mixed['v'][1, :3].tolist() == [5, 6, 7]
    assert mixed['on'] == 1 and mixed['one']['b'] == 8
    assert mixed['last'][1].tolist() == [9, 10]


def test_an_array_of_arrays_reads_back(filled):
    assert filled('Raw').reshape(2, 3).tolist() == [[0, 0, 0], [0, 0, 12]]


def test_sizes_and_offsets(shaders):
    args, looks, raw = (shaders.layout(name) for name in ('args', 'nearLooks', 'Raw'))
    assert (args.offset('groups'), args.offset('seen'), args.offset('gain')) == (0, 16, 20)
    assert looks.offset('count') == 16
    assert looks.offset('looks') == looks.offset('looks.outside') == looks.size(0) == 32
    assert looks.offset('looks.near') == 32 + 24
    assert raw.offset('fixedPairs') == 8 and raw.size(5) - raw.size(4) == 12
    assert shaders.layout('threes').size(10) == 160


def test_a_size_takes_a_count_only_if_something_needs_it(shaders):
    with pytest.raises(TypeError, match='how many items'): shaders.layout('threes').size()
    with pytest.raises(TypeError, match='no array without a size'): shaders.layout('args').size(3)


def test_a_wrong_name_suggests_the_right_one(shaders):
    with pytest.raises(KeyError, match="Did you mean 'nearLooks'"): shaders.layout('nearLook')
    with pytest.raises(KeyError, match="Did you mean 'seen'"): shaders.layout('args').offset('sen')
    with pytest.raises(KeyError, match="no kernel or pipeline uses a buffer 'unused'"):
        shaders.layout('unused')


@pytest.mark.parametrize('ours, theirs', [(('a1', 'a2'), ('b1', 'b2')), (('go', 'run'), ('go', 'run'))])
def test_a_buffer_declared_two_ways_needs_its_module(build_manager, make_shader_dir, ours, theirs):
    buffer = '[buffer] {} data[];\n'
    kernel = "[compute(1)]\nvoid {}() {{ data[0] = {}(1); }}\n"
    shaders = build_manager(make_shader_dir({
        'a.tlang': buffer.format('float') + ''.join(kernel.format(name, 'float') for name in ours),
        'b.tlang': buffer.format('vec4') + ''.join(kernel.format(name, 'vec4') for name in theirs),
    }))
    with pytest.raises(KeyError, match='differently: get it from one of their modules'):
        shaders.layout('data')
    assert shaders.a.layout('data').size(3) == 12
    assert shaders.b.layout('data').size(3) == 48
