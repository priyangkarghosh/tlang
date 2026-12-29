# -------------------------------------------------------------
# @file          test_extern_types.py
# @description   What Python reads of a shader's `[extern]`s: `[extern] enum` as an IntEnum,
#                `[extern] struct` as a numpy dtype and an `[extern]` constant's value, from a
#                manager or a group, and the errors for what isn't `[extern]` or isn't alike.
# -------------------------------------------------------------

import struct
from dataclasses import dataclass
from enum import IntEnum
from types import SimpleNamespace

import numpy as np
import pytest

from tlang.compiler import build_cache
from tlang.compiler.plan import BuildOptions
from tlang.compiler.shader import Shader
from tlang.compiler.shader_group import ShaderGroup
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.compiler.tree import TreePlanner
from tlang.errors import TlangAttributeError, TlangSyntaxError

# for a build of modules with no kernels, which links nothing
NO_GL = SimpleNamespace(info={}, extensions=set())
OPTIONS = BuildOptions(version='430 core')

GRID = '''\
[extern] enum Held : int {
    SPANS,      // a comment
    MEDIUM,
};
[extern] enum Fan : uint { AIR = 1u, PLANE = 2u, BOTH = 0x3 };
enum Shape { OUTLINE, CIRCLE };

[extern] int CELL_PAD;
[extern] float SCALE = 0.5;
[extern(precompile=[1, 2])] int mode;
const int LANES = 4;

struct Plain { int a; };

// the cell's header
[extern]
struct CellHeader {
    int interiorShape;
    uint shapeStart;
    Held held;
    uint _pad0 = 0u;
};
'''


@dataclass
class Look:
    gain: float
    on: bool
    extra: str = 'ignored'


def _group(sources: dict[str, str], constants: dict | None = None) -> ShaderGroup:
    planner = TreePlanner(NO_GL, OPTIONS, constants or {})
    plans = planner.plan(sources)
    assert not planner.failures, planner.failures
    return ShaderGroup('', {name: Shader(NO_GL, plan, OPTIONS) for name, plan in plans.items()})


def _failure(sources: dict[str, str], module: str) -> Exception:
    planner = TreePlanner(NO_GL, OPTIONS, {'CELL_PAD': 2})
    planner.plan(sources)
    (error,) = planner.failures[module]
    return error


@pytest.fixture
def shaders() -> ShaderGroup:
    return _group({'toaster.grid': GRID}, {'CELL_PAD': 2})


# enums


def test_an_extern_enum_is_an_int_enum(shaders):
    held = shaders.enum('Held')
    assert issubclass(held, IntEnum) and held.__name__ == 'Held'
    assert [(v.name, v.value) for v in held] == [('SPANS', 0), ('MEDIUM', 1)]
    assert held.MEDIUM == 1


def test_a_uint_enum_has_the_numbers_written(shaders):
    assert [int(v) for v in shaders.enum('Fan')] == [1, 2, 3]


def test_a_value_may_name_an_earlier_one():
    enum = '[extern] enum Step { A = 2, B, C = A, D = Step.B };\n'
    step = _group({'m': enum}).enum('Step')
    numbers = {name: int(value) for name, value in step.__members__.items()}
    assert numbers == {'A': 2, 'B': 3, 'C': 2, 'D': 3}
    assert step.C is step.A  # an alias, as Python's enums have


def test_one_declaration_gives_one_class(shaders):
    assert shaders.enum('Held') is shaders.toaster.grid.enum('Held') is shaders.enum('Held')


def test_an_extern_enum_is_still_glsl():
    process = ShaderProcessor('m', '[extern] enum Held { SPANS, MEDIUM };\n')
    text = ''.join(line.data for _, line in sorted(process.src_map.items()))
    assert 'const int tlang_Held_MEDIUM = 1;' in text


@pytest.mark.parametrize('src, message', [
    ('[extern] enum E { A = 1 << 2 };\n',
     "m:1: [extern] enum 'E': Python can't tell the number of 'E.A'. Make it a number, or an "
     "earlier value of its own"),
    ('[extern] enum E { A = {{ N }} };\n', "Python can't tell the number of 'E.A'"),
    ('[extern(precompile=[1])] enum E { A };\n',
     "[extern] enum E: only a constant takes precompile=[...]"),
])
def test_an_extern_enum_python_cant_read_is_an_error(src, message):
    with pytest.raises(TlangAttributeError) as error: ShaderProcessor('m', src)
    assert message in str(error.value)


def test_an_extern_needs_a_name_after_enum_or_struct():
    with pytest.raises(TlangAttributeError, match="expected 'Type NAME;', 'enum Name"):
        ShaderProcessor('m', '[extern] struct { int a; };\n')


# constants


def test_a_constant_is_the_value_given_or_its_default(shaders):
    assert shaders.constant('CELL_PAD') == 2
    assert shaders.constant('SCALE') == 0.5


def test_a_struct_constant_is_a_dict_of_its_members():
    src = 'struct Look { float gain; bool on; };\n[extern] Look look;\n'
    shaders = _group({'m': src}, {'look': Look(2.0, True)})
    assert shaders.constant('look') == {'gain': 2.0, 'on': True}


def test_a_precompiled_constant_is_read_from_its_variant(shaders):
    with pytest.raises(KeyError, match=r"'mode' is precompiled for each of \[1, 2\]: pick one, "
                                       r"as in shaders\.toaster\.grid\[1\]\.constant\('mode'\)"):
        shaders.constant('mode')
    assert shaders.toaster.grid[2].constant('mode') == 2


# structs


def test_an_extern_struct_is_its_std430_dtype(shaders):
    dtype = shaders.struct('CellHeader')
    assert dtype.names == ('interiorShape', 'shapeStart', 'held', '_pad0')
    assert [dtype.fields[n][0] for n in dtype.names] == [np.dtype('i4'), np.dtype('u4'),
                                                         np.dtype('i4'), np.dtype('u4')]
    assert dtype.itemsize == 16


def test_a_struct_may_hold_those_of_its_includes():
    lib = 'struct Inner { vec3 p; float w; };\n'
    main = '[include(lib)]\n[extern] struct Outer { float a; Inner inner[2]; Inner one; };\n'
    dtype = _group({'lib': lib, 'main': main}).struct('Outer')
    assert [dtype.fields[n][1] for n in dtype.names] == [0, 16, 48]
    assert dtype['inner'].shape == (2,) and dtype['inner'].base.itemsize == 16
    assert dtype.itemsize == 64


@pytest.mark.parametrize('size', ['3', '0x3', '3u', '{{ N }}', 'LANES', 'Kind.COUNT', 'EXTERN'])
def test_an_array_may_be_sized_by_a_number_or_a_constant_that_is_one(size):
    src = ('[extern] int EXTERN = 3;\nconst int LANES = 3;\nenum Kind { A, B, C, COUNT };\n'
           f'[extern] struct S {{ float w[{size}]; }};\n')
    assert _group({'m': src}, {'N': 3}).struct('S')['w'].shape == (3,)


@pytest.mark.parametrize('src, message', [
    ('const int N = 2 * 2;\n[extern] struct S { float w[N]; };\n',
     "m:2: [extern] struct 'S': 'float w[N]': Python can't tell the size [N]. Make it a number, a "
     "{{ }} value or a const int that is a number"),
    ('[extern] struct S { sampler2D t; };\n',
     "m:1: [extern] struct 'S': 'sampler2D t': numpy has no type for a 'sampler2D'"),
    ('struct Inner { float16_t h; };\n[extern] struct S { Inner i; };\n',
     "m:2: [extern] struct 'S': 'float16_t h': numpy has no type for a 'float16_t'"),
])
def test_an_extern_struct_python_cant_lay_out_fails_its_module(src, message):
    error = _failure({'m': src}, 'm')
    assert isinstance(error, TlangAttributeError) and str(error) == message


# what isn't [extern], or isn't there


@pytest.mark.parametrize('kind, name, message', [
    ('enum', 'Shape', "toaster.grid:6: enum 'Shape' isn't an [extern], so Python can't read it: "
                      "write '[extern] enum Shape { ... };'"),
    ('struct', 'Plain', "toaster.grid:13: struct 'Plain' isn't an [extern], so Python can't read "
                        "it: write '[extern] struct Plain { ... };'"),
    ('constant', 'LANES', "toaster.grid:11: constant 'LANES' isn't an [extern], so Python can't "
                          "read it: declare it as one, such as '[extern] int LANES = 4;'"),
])
def test_what_isnt_extern_says_it_needs_to_be(shaders, kind, name, message):
    with pytest.raises(TlangAttributeError) as error: getattr(shaders, kind)(name)
    assert str(error.value) == message


def test_a_wrong_name_suggests_the_right_one(shaders):
    with pytest.raises(KeyError, match="no \\[extern\\] enum 'Hold'. Did you mean 'Held'"):
        shaders.enum('Hold')
    with pytest.raises(KeyError, match="no \\[extern\\] struct 'CellHeader' under 'toaster.other'"):
        _group({'toaster.grid': GRID, 'toaster.other': '\n'}, {'CELL_PAD': 2}) \
            .toaster.other.struct('CellHeader')


def test_a_failed_module_is_named_when_nothing_is_found():
    planner = TreePlanner(NO_GL, OPTIONS, {})
    plans = planner.plan({'good': '\n', 'bad': 'int f() {\n'})
    shaders = ShaderGroup('', {n: Shader(NO_GL, p, OPTIONS) for n, p in plans.items()},
                          planner.failures)
    with pytest.raises(KeyError, match="as module 'bad' failed to build"):
        shaders.constant('X')


# two modules


def test_alike_declarations_in_two_modules_are_one():
    enum = '[extern] enum Held { SPANS, MEDIUM };\n[extern] int TILE = 8;\n'
    shaders = _group({'a': enum, 'b': enum})
    assert [int(v) for v in shaders.enum('Held')] == [0, 1]
    assert shaders.constant('TILE') == 8


@pytest.mark.parametrize('kind, name, a, b', [
    ('enum', 'Held', '[extern] enum Held { SPANS, MEDIUM };', '[extern] enum Held { SPANS };'),
    ('struct', 'S', '[extern] struct S { float a; };', '[extern] struct S { int a; };'),
    ('constant', 'TILE', '[extern] int TILE = 8;', '[extern] int TILE = 16;'),
])
def test_unlike_declarations_need_their_module(kind, name, a, b):
    shaders = _group({'x.a': a, 'x.b': b, 'y': '\n'})
    def read(group: ShaderGroup): return getattr(group, kind)(name)

    with pytest.raises(KeyError) as error: read(shaders)
    assert (f"'x.a' and 'x.b' declare {kind} '{name}' differently: get it from one of them, as in "
            f"shaders.x.a.{kind}('{name}')") in str(error.value)
    assert read(shaders.x.a) != read(shaders.x.b)


def test_a_module_doesnt_have_what_it_includes():
    lib = '[extern] enum Held { SPANS, MEDIUM };\n'
    shaders = _group({'lib': lib, 'other.main': '[include(lib)]\n'})
    assert shaders.enum('Held').MEDIUM == 1
    with pytest.raises(KeyError, match="no \\[extern\\] enum 'Held' under 'other'"):
        shaders.other.enum('Held')


# the build cache


def test_the_cache_keeps_what_python_reads():
    planner = TreePlanner(NO_GL, OPTIONS, {'CELL_PAD': 2})
    record = build_cache.TreeRecord(planner.plan({'toaster.grid': GRID}), [], [])
    decoded = build_cache.decode_record(build_cache.encode_record(record, 'k' * 64), 'k' * 64)
    assert decoded == record
    plan = decoded.shaders['toaster.grid']
    assert set(plan.enums) == {'Held', 'Fan'} and set(plan.structs) == {'CellHeader'}
    assert plan.hidden['constant'] == {'LANES': 11}


# what a kernel computes


KERNEL = '''\
[include(toaster.grid)]
[buffer] CellHeader cells[];

[compute(1)]
void cs() {
    cells[1] = CellHeader(-3, uint(CELL_PAD) + 5u, Held.MEDIUM);
}
'''


@pytest.mark.gl
def test_gl_python_reads_what_a_kernel_writes(gl_ctx, make_shader_dir, build_manager):
    shaders = build_manager(make_shader_dir({'toaster/grid.tlang': GRID, 'main.tlang': KERNEL}),
                            {'CELL_PAD': 2})
    dtype, held = shaders.struct('CellHeader'), shaders.enum('Held')
    assert dtype == shaders.layout('cells').dtype

    cells = gl_ctx.buffer(reserve=2 * dtype.itemsize)
    cells.clear()
    shaders.main.cs.dispatch(cells=cells)
    written = np.frombuffer(cells.read(), dtype)[1]
    assert written['interiorShape'] == -3
    assert written['shapeStart'] == shaders.constant('CELL_PAD') + 5
    assert held(written['held']) is held.MEDIUM


@pytest.mark.gl
def test_gl_a_cache_hit_reads_the_same(gl_ctx, make_shader_dir):
    from tlang import ShaderManager
    folder = make_shader_dir({'toaster/grid.tlang': GRID, 'main.tlang': KERNEL})

    def build() -> ShaderManager:
        return ShaderManager(folder, {'CELL_PAD': 2}, ctx=gl_ctx, version='430 core')

    fresh, hit = build(), build()
    assert (fresh.cache_status, hit.cache_status) == ('miss', 'memo')
    assert hit.enum('Held') is fresh.enum('Held')
    assert hit.struct('CellHeader') == fresh.struct('CellHeader')
    assert hit.constant('SCALE') == 0.5
