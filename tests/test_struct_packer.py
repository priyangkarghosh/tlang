# -------------------------------------------------------------
# @file          test_struct_packer.py
# @description   An `[extern] struct`'s packer: what it writes, read back through the struct's
#                dtype and by a kernel, and the errors for members that are missing or don't fit.
# -------------------------------------------------------------

import struct
from types import SimpleNamespace

import numpy as np
import pytest

from tlang import StructPacker
from tlang.compiler.plan import BuildOptions
from tlang.compiler.shader import Shader
from tlang.compiler.shader_group import ShaderGroup
from tlang.compiler.tree import TreePlanner
from tlang.errors import TlangAttributeError, TlangError

NO_GL = SimpleNamespace(info={}, extensions=set())
OPTIONS = BuildOptions(version='450 core')

SOURCE = '''\
struct Pair { vec2 a; float b; };
struct Inner { vec3 p; Pair q; };

[extern] struct Padded { float a; vec3 b; int c; bool d; uint e; };
[extern] struct Arrays { float a[3]; vec3 b[2]; int c[2][2]; double d; dvec3 e[2]; uint f; };
[extern] struct Matrices { float a; mat3 m; mat2x3 n; mat3x2 o; dmat2 d; };
[extern] struct Nested { float a; Inner one; Pair many[2]; Pair grid[2][2]; float last; };
[extern] struct Clash { uint offset; float pack; vec2 s0; float explain; int misfits; vec2 s2; };
'''
PADDED = {'a': 1.5, 'b': (2.0, 3.0, 4.0), 'c': -5, 'd': True, 'e': 7}
NESTED = {
    'a': 1.0,
    'one': {'p': (2.0, 3.0, 4.0), 'q': {'a': (5.0, 6.0), 'b': 7.0}},
    'many': [{'a': (8.0, 9.0), 'b': 10.0}, {'a': (11.0, 12.0), 'b': 13.0}],
    'grid': [[{'a': (14.0, 15.0), 'b': 16.0}, {'a': (17.0, 18.0), 'b': 19.0}],
             [{'a': (20.0, 21.0), 'b': 22.0}, {'a': (23.0, 24.0), 'b': 25.0}]],
    'last': 26.0,
}


def _group(sources: dict[str, str]) -> ShaderGroup:
    planner = TreePlanner(NO_GL, OPTIONS, {})
    plans = planner.plan(sources)
    assert not planner.failures, planner.failures
    return ShaderGroup('', {name: Shader(NO_GL, plan, OPTIONS) for name, plan in plans.items()})


@pytest.fixture(scope='module')
def shaders() -> ShaderGroup:
    return _group({'m': SOURCE})


def _packed(shaders: ShaderGroup, name: str, **members) -> np.void:
    """The second of three items, packed, read through the dtype. The others keep their bytes."""
    packer = shaders.packer(name)
    data = bytearray(b'\xff' * 3 * packer.size)
    packer.pack_into(data, packer.size, **members)
    assert data[:packer.size] == data[2 * packer.size:] == b'\xff' * packer.size
    return np.frombuffer(data, shaders.struct(name))[1]


def test_the_packer_writes_an_item_as_the_dtype_lays_it_out(shaders):
    packer = shaders.packer('Padded')
    assert isinstance(packer, StructPacker) and packer is shaders.packer('Padded')
    assert packer.size == shaders.struct('Padded').itemsize == 48

    item = _packed(shaders, 'Padded', **PADDED)
    values = (item['a'], item['b'].tolist(), item['c'], item['d'], item['e'])
    assert values == (1.5, [2, 3, 4], -5, 1, 7)


def test_an_array_is_a_sequence_of_its_scalars(shaders):
    item = _packed(shaders, 'Arrays', a=(1, 2, 3), b=range(4, 10), c=[10, 11, 12, 13], d=0.25,
                   e=np.arange(6.0), f=2**32 - 1)
    assert item['a'].tolist() == [1, 2, 3]
    assert item['b'][:, :3].tolist() == [[4, 5, 6], [7, 8, 9]]
    assert item['c'].tolist() == [[10, 11], [12, 13]]
    assert item['d'] == 0.25 and item['f'] == 2**32 - 1
    assert item['e'][:, :3].tolist() == [[0, 1, 2], [3, 4, 5]]


def test_a_matrix_is_its_scalars_column_by_column(shaders):
    item = _packed(shaders, 'Matrices', a=-1, m=range(9), n=range(6), o=range(6), d=(1, 2, 3, 4))
    assert item['m'][:, :3].tolist() == [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    assert item['n'][:, :3].tolist() == [[0, 1, 2], [3, 4, 5]]
    assert item['o'].tolist() == [[0, 1], [2, 3], [4, 5]]
    assert item['d'].tolist() == [[1, 2], [3, 4]] and item['d'].dtype == np.float64


def test_a_struct_is_a_mapping_of_its_members(shaders):
    item = _packed(shaders, 'Nested', **NESTED)
    assert item['one']['p'].tolist() == [2, 3, 4]
    assert item['one']['q']['a'].tolist() == [5, 6] and item['one']['q']['b'] == 7
    assert [(m['a'].tolist(), m['b']) for m in item['many']] == [([8, 9], 10), ([11, 12], 13)]
    assert item['grid'][1][0]['a'].tolist() == [20, 21] and item['grid'][1][1]['b'] == 25
    assert item['last'] == 26


def test_members_are_named_so_their_order_is_the_shaders():
    reordered = SOURCE.replace('float a; vec3 b; int c; bool d; uint e;',
                               'uint e; bool d; vec3 b; int c; float a;')
    for shaders in (_group({'m': SOURCE}), _group({'m': reordered})):
        item = _packed(shaders, 'Padded', **dict(reversed(PADDED.items())))
        assert {name: np.asarray(item[name]).tolist() for name in PADDED} == \
            {'a': 1.5, 'b': [2, 3, 4], 'c': -5, 'd': 1, 'e': 7}


def test_a_member_may_have_the_name_of_what_the_packer_uses(shaders):
    item = _packed(shaders, 'Clash', offset=1, pack=2, s0=(3, 4), explain=5, misfits=6, s2=(7, 8))
    assert [np.asarray(item[name]).tolist() for name in item.dtype.names] == \
        [1, 2, [3, 4], 5, 6, [7, 8]]


@pytest.mark.parametrize('members, error, message', [
    ({'a': 1.5, 'b': (2, 3, 4), 'c': -5, 'd': True}, TypeError,
     "Padded.pack_into() missing 1 required keyword-only argument: 'e'"),
    ({**PADDED, 'f': 1}, TypeError, "Padded.pack_into() got an unexpected keyword argument 'f'"),
    ({**PADDED, 'b': (1, 2)}, TlangError, "Padded.pack_into: 'b' (vec3) takes 3 scalars, not 2"),
    ({**PADDED, 'b': (1, 2, 3, 4)}, TlangError,
     "Padded.pack_into: 'b' (vec3) takes 3 scalars, not 4"),
    ({**PADDED, 'b': 2.0}, TlangError,
     "Padded.pack_into: 'b' (vec3) takes a sequence of 3 scalars, not 2.0"),
    ({**PADDED, 'c': 1.5}, TlangError,
     "Padded.pack_into: 'c' (int): required argument is not an integer"),
    ({**PADDED, 'e': -1}, TlangError,
     "Padded.pack_into: 'e' (uint): 'I' format requires 0 <= number"),
])
def test_a_member_missing_unknown_or_unfit_is_named(shaders, members, error, message):
    with pytest.raises(error) as raised:
        shaders.packer('Padded').pack_into(bytearray(48), 0, **members)
    assert str(raised.value).startswith(message)


@pytest.mark.parametrize('change, message', [
    ({'many': NESTED['many'][:1]}, "Nested.pack_into: 'many' has no item 1"),
    ({'one': {'p': (2, 3, 4)}}, "Nested.pack_into: 'one' has no member 'q'"),
    ({'grid': [NESTED['grid'][0], [{'a': (1, 2)}] * 2]},
     "Nested.pack_into: 'grid[1][0]' has no member 'b'"),
])
def test_a_struct_missing_a_member_or_an_item_is_named(shaders, change, message):
    with pytest.raises(TlangError) as raised:
        shaders.packer('Nested').pack_into(bytearray(256), 0, **{**NESTED, **change})
    assert str(raised.value) == message


def test_a_buffer_too_small_raises_as_a_struct_does(shaders):
    with pytest.raises(struct.error, match='pack_into requires a buffer of at least 48 bytes'):
        shaders.packer('Padded').pack_into(bytearray(40), 0, **PADDED)


def test_a_member_named_as_a_python_keyword_has_no_packer():
    shaders = _group({'m': '[extern] struct K { float from; vec2 b; };\n'})
    assert shaders.struct('K').names == ('from', 'b')
    with pytest.raises(TlangAttributeError) as raised: shaders.packer('K')
    assert str(raised.value) == ("m:1: [extern] struct 'K': a packer takes 'from' by name, which "
                                 "Python can't, as it's a keyword. Rename it")


KERNEL = '''\
[include(lib)]
[buffer] Nested items[];
[buffer] Matrices matrices[];
[buffer] float seen[];

[compute(1)]
void cs() {
    seen[0] = items[1].one.q.b;
    seen[1] = items[1].many[1].a.y;
    seen[2] = items[1].grid[1][0].a.x;
    seen[3] = items[1].last;
    seen[4] = matrices[0].m[1][2];      // column 1, row 2
    seen[5] = matrices[0].o[2].y;
    seen[6] = float(matrices[0].d[1][0]);
}
'''


@pytest.mark.gl
def test_gl_a_kernel_reads_what_the_packer_wrote(gl_ctx, make_shader_dir, build_manager):
    shaders = build_manager(make_shader_dir({'lib.tlang': SOURCE, 'main.tlang': KERNEL}))
    nested, matrices = shaders.packer('Nested'), shaders.packer('Matrices')
    items, rows = bytearray(2 * nested.size), bytearray(matrices.size)
    nested.pack_into(items, nested.size, **NESTED)
    matrices.pack_into(rows, 0, a=0, m=range(9), n=range(6), o=range(10, 16), d=(1, 2, 3, 4))

    seen = gl_ctx.buffer(reserve=7 * 4)
    shaders.main.cs.dispatch(items=gl_ctx.buffer(items), matrices=gl_ctx.buffer(rows), seen=seen)
    assert np.frombuffer(seen.read(), np.float32).tolist() == [7, 12, 20, 26, 5, 15, 3]
