# -------------------------------------------------------------
# @file          test_struct_dtype.py
# @description   An `[extern] struct`'s numpy dtype: std430's offsets, worked out by hand, and the
#                same dtype that the driver gives `layout()` for a buffer of the struct.
# -------------------------------------------------------------

from types import SimpleNamespace

import numpy as np
import pytest

from tlang.compiler.plan import BuildOptions
from tlang.compiler.shader import Shader
from tlang.compiler.shader_group import ShaderGroup
from tlang.compiler.tree import TreePlanner

NO_GL = SimpleNamespace(info={}, extensions=set())
OPTIONS = BuildOptions(version='450 core')

# each struct is a buffer's item, as `[buffer] Name itemsName[];`
STRUCTS = {
    'Scalars': 'float a; int b; uint c; bool d; double e;',
    'Vectors': 'vec2 a; vec3 b; float c; vec4 d; ivec3 e; uvec2 f; bvec3 g; float h;',
    'Doubles': 'float a; dvec2 b; dvec3 c; double d; dvec4 e;',
    'Matrices': 'float a; mat2 b; mat3 c; mat4 d; mat2x3 e; mat3x2 f; mat4x3 g; mat3x4 h;',
    'DoubleMatrices': 'float a; dmat2 b; dmat3 c; dmat2x3 d;',
    'Arrays': 'float a[3]; vec2 b[2]; vec3 c[2]; vec4 d[2]; mat3 e[2]; int f[5]; bool g[2]; '
              'double h[2]; dvec3 i[2];',
    'Inner': 'vec3 p; float w;',
    'Pair': 'vec2 a; float b;',
    'Nested': 'float a; Inner one; Pair two; Pair many[3]; float last;',
    'Deep': 'Nested n; vec3 v; Pair p[2];',
    'ArraysOfArrays': 'float a[2][3]; vec3 b[2][2]; Pair c[2][2]; float d;',
    'Single': 'float a;',
    'EndsInVec3': 'float a; vec3 b;',
    'ArrayOfOne': 'Pair p[1]; float a;',
}
SOURCE = ''.join(f'[extern] struct {name} {{ {members} }};\n' for name, members in STRUCTS.items())


def _offsets(dtype: np.dtype) -> dict[str, int]:
    return {name: dtype.fields[name][1] for name in dtype.names}


@pytest.fixture(scope='module')
def structs() -> ShaderGroup:
    planner = TreePlanner(NO_GL, OPTIONS, {})
    plans = planner.plan({'m': SOURCE})
    assert not planner.failures, planner.failures
    return ShaderGroup('', {'m': Shader(NO_GL, plans['m'], OPTIONS)})


def test_a_vec3_aligns_as_a_vec4_but_takes_three(structs):
    dtype = structs.struct('Vectors')
    offsets = {'a': 0, 'b': 16, 'c': 28, 'd': 32, 'e': 48, 'f': 64, 'g': 80, 'h': 92}
    assert _offsets(dtype) == offsets
    assert dtype['b'].shape == (3,) and dtype.itemsize == 96


def test_a_double_aligns_to_8_and_a_dvec3_to_32(structs):
    dtype = structs.struct('Doubles')
    assert _offsets(dtype) == {'a': 0, 'b': 16, 'c': 32, 'd': 56, 'e': 64}
    assert dtype['c'].base == np.dtype('f8') and dtype.itemsize == 96


def test_a_matrix_is_its_columns_each_padded_as_a_vector(structs):
    dtype = structs.struct('Matrices')
    assert {name: dtype[name].shape for name in 'bcdefgh'} == {
        'b': (2, 2), 'c': (3, 4), 'd': (4, 4), 'e': (2, 4), 'f': (3, 2), 'g': (4, 4), 'h': (3, 4)}
    assert _offsets(dtype)['c'] == 32


def test_an_array_has_its_stride_in_its_last_axis(structs):
    dtype = structs.struct('Arrays')
    shapes = {name: dtype[name].shape for name in dtype.names}
    assert shapes == {'a': (3,), 'b': (2, 2), 'c': (2, 4), 'd': (2, 4), 'e': (2, 3, 4), 'f': (5,),
                      'g': (2,), 'h': (2,), 'i': (2, 4)}


def test_a_struct_in_an_array_is_padded_and_alone_is_not(structs):
    dtype = structs.struct('Nested')
    assert _offsets(dtype) == {'a': 0, 'one': 16, 'two': 32, 'many': 48, 'last': 96}
    assert dtype['one'].itemsize == 16 and dtype['two'].itemsize == 12
    assert dtype['many'].base.itemsize == 16 and dtype.itemsize == 112


def test_the_struct_itself_is_padded_as_an_item_of_an_array(structs):
    assert structs.struct('EndsInVec3').itemsize == 32
    assert structs.struct('Single').itemsize == 4


def test_a_buffer_of_the_dtype_round_trips(structs):
    dtype = structs.struct('Deep')
    items = np.zeros(3, dtype)
    items[2]['n']['many'][1]['b'] = 7.0
    assert np.frombuffer(items.tobytes(), dtype)[2]['n']['many'][1]['b'] == 7.0


@pytest.mark.gl
def test_gl_each_is_the_dtype_that_the_driver_lays_out(gl_ctx, make_shader_dir, build_manager):
    buffers = ''.join(f'[buffer] {name} items{name}[];\n' for name in STRUCTS)
    copies = ''.join(f'    items{name}[0] = items{name}[1];\n' for name in STRUCTS)
    kernel = f'{buffers}\n[compute(1)]\nvoid cs() {{\n{copies}}}\n'
    shaders = build_manager(make_shader_dir({'m.tlang': SOURCE + kernel}))

    different = [name for name in STRUCTS
                 if shaders.struct(name) != shaders.layout(f'items{name}').dtype]
    assert different == []
