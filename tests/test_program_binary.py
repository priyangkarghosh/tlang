# -------------------------------------------------------------
# @file          test_program_binary.py
# @description   Programs loaded from binaries are as moderngl's own, and a bad binary is compiled
#                again.
# -------------------------------------------------------------

import os
import struct
from pathlib import Path

import pytest

from tlang import ShaderManager
from tlang.compiler import program_binary
from tlang.compiler.entry_store import BinaryStore
from tlang.compiler.glsl_scan import code_only
from tlang.errors import TlangCompileError
from tlang.compiler.program_binary import ProgramBinary, load_program, read_binary, takes_binaries

KERNEL = '''#version 450
layout(local_size_x = 1) in;
struct Pair { vec2 a; int b[2]; };
uniform Pair pairs[2];
uniform mat3x2 turn[2];
uniform float gain = 3.0;
uniform uvec3 grid[2][2];
layout(binding = 5) uniform sampler2D colours[2];
layout(binding = 3, rgba8) uniform writeonly image2D picture;
layout(std140, binding = 4) uniform Frame { vec4 tint; float time; };
layout(std140) uniform Each { float x; } each[2];
layout(std430, binding = 6) buffer Out { float data[]; };
layout(std430) buffer More { float more[]; } others[2];
void main() {
    data[0] = gain + time + each[0].x + each[1].x + others[0].more[0] + others[1].more[0];
    data[1] = pairs[1].a.x + float(pairs[0].b[1]) + turn[1][2].y + float(grid[1][1].z);
    imageStore(picture, ivec2(0), texelFetch(colours[1], ivec2(0), 0) + tint);
}
'''
VERTEX = '''#version 450
in vec3 place; in mat2 lean[2]; layout(location = 9) in uint kind;
uniform vec2 shift;
out float shade;
void main() {
    shade = float(kind);
    gl_Position = vec4(place.xy * lean[1] + shift, gl_VertexID, gl_InstanceID);
}
'''
FRAGMENT = '''#version 450
in float shade; uniform vec4 colour; layout(location = 1) out vec4 result;
void main() { result = colour * shade; }
'''


@pytest.fixture
def compiles(gl_ctx, monkeypatch):
    """What is compiled from source, by tlang or by moderngl for it."""
    if not takes_binaries(): pytest.skip('the driver has no program binaries')
    from tlang.compiler import compile_ahead
    from tlang.compiler.shader import Shader
    seen: list[str] = []
    start, compile_one = compile_ahead._start, Shader._compile
    monkeypatch.setattr(compile_ahead, '_start', lambda ctx, artifacts, *rest: (
        seen.extend(a.name for a in artifacts.values()), start(ctx, artifacts, *rest))[1])
    monkeypatch.setattr(Shader, '_compile', lambda self, plan: (
        seen.append(f'moderngl {plan.name}'), compile_one(self, plan))[1])
    return seen


def fields(member) -> dict:
    kept = vars(member).keys() - {'program_obj', 'ctx'}
    return {name: getattr(member, name) for name in kept}


@pytest.mark.gl
@pytest.mark.parametrize('sources', [(KERNEL,), (VERTEX, FRAGMENT)], ids=['kernel', 'program'])
def test_a_loaded_program_is_as_moderngl_makes_it(gl_ctx, sources):
    if not takes_binaries(): pytest.skip('the driver has no program binaries')
    is_kernel = len(sources) == 1
    own = gl_ctx.compute_shader(*sources) if is_kernel else gl_ctx.program(*sources)
    loaded = load_program(gl_ctx, read_binary(own.glo), is_kernel)

    assert list(loaded) == list(own)
    for name in own:
        assert type(loaded[name]) is type(own[name]) and fields(loaded[name]) == fields(own[name])
        assert loaded[name].program_obj == loaded.glo
        if hasattr(own[name], 'ctx'): assert loaded[name].ctx is own[name].ctx
        if hasattr(own[name], 'value'): assert loaded[name].value == own[name].value
    if not is_kernel:
        assert loaded._attribute_locations == own._attribute_locations
        assert loaded._attribute_types.keys() == own._attribute_types.keys()
        assert (loaded._geom, loaded._subroutines, loaded.is_transform) == \
            (own._geom, own._subroutines, own.is_transform)


@pytest.mark.gl
def test_a_loaded_program_draws_from_a_vertex_array(gl_ctx):
    if not takes_binaries(): pytest.skip('the driver has no program binaries')
    own = gl_ctx.program(
        '#version 450\nin vec2 place; void main() { gl_Position = vec4(place, 0.0, 1.0); }',
        '#version 450\nuniform vec4 colour; out vec4 c; void main() { c = colour; }')
    program = load_program(gl_ctx, read_binary(own.glo), False)
    program['colour'] = 1.0, 0.0, 1.0, 1.0
    corners = gl_ctx.buffer(struct.pack('6f', -1, -1, 3, -1, -1, 3))
    vao = gl_ctx.vertex_array(program, corners, 'place')
    target = gl_ctx.simple_framebuffer((2, 2), 4)
    target.use()
    vao.render()
    assert target.read(components=4) == bytes((255, 0, 255, 255)) * 4


SHADERS = {f'{name}.tlang': f'''[buffer] uint data[];
uniform float gain = 2.0;
[compute(1)] void {name}() {{ data[0] = {value}u * uint(gain) / 2u; }}
''' for name, value in (('a', 7), ('b', 8))}


def build(gl_ctx, d, **kwargs) -> ShaderManager:
    # as another process would find it
    from tlang.compiler.build_cache import BuildCache
    BuildCache.clear_memo()
    return ShaderManager(ctx=gl_ctx, dir=str(d), **kwargs)


def result(gl_ctx, sm, name) -> int:
    out = gl_ctx.buffer(reserve=4)
    sm[name].kernels[name].dispatch(data=out)
    return struct.unpack('I', out.read())[0]


@pytest.mark.gl
def test_only_what_changed_is_compiled(gl_ctx, make_shader_dir, compiles):
    d = make_shader_dir(SHADERS)
    first = build(gl_ctx, d)
    assert sorted(compiles) == ['a', 'b']
    compiles.clear()

    again = build(gl_ctx, d)
    assert again.cache_status == 'disk' and not compiles
    assert [result(gl_ctx, again, name) for name in 'ab'] == [7, 8]
    assert again['a'].kernels['a'].glo != first['a'].kernels['a'].glo

    (Path(d) / 'b.tlang').write_text(SHADERS['b.tlang'].replace('8u', '9u'))
    edited = build(gl_ctx, d)
    assert edited.cache_status == 'miss' and compiles == ['b']
    assert [result(gl_ctx, edited, name) for name in 'ab'] == [7, 9]


@pytest.mark.gl
def test_a_comment_or_a_moved_line_compiles_nothing(gl_ctx, make_shader_dir, compiles):
    d = Path(make_shader_dir(SHADERS))
    build(gl_ctx, d)
    compiles.clear()
    commented = SHADERS['b.tlang'].replace('data[0] =', 'data[0]  =  /* 8 */')
    (d / 'b.tlang').write_text('// why\n\n' + commented)
    sm = build(gl_ctx, d)
    assert sm.cache_status == 'miss' and not compiles and result(gl_ctx, sm, 'b') == 8

    # and an error still has its line
    (d / 'b.tlang').write_text('// why\n\n' + SHADERS['b.tlang'].replace('8u', 'nothing'))
    with pytest.raises(TlangCompileError, match=r'b:5'): build(gl_ctx, d)


@pytest.mark.gl
def test_a_moved_line_that_the_shader_reads_is_compiled(gl_ctx, make_shader_dir, compiles):
    line = '[buffer] uint data[];\n[compute(1)] void k() { data[0] = uint(__LINE__); }\n'
    d = Path(make_shader_dir({'k.tlang': line}))
    first = result(gl_ctx, build(gl_ctx, d), 'k')
    compiles.clear()
    (d / 'k.tlang').write_text('\n\n' + line)
    assert result(gl_ctx, build(gl_ctx, d), 'k') == first + 2 and compiles == ['k']


@pytest.mark.gl
@pytest.mark.parametrize('damage', [
    lambda blob: b'', lambda blob: blob[:-1], lambda blob: blob[:60] + b'\0' + blob[61:] + b'\0',
], ids=['empty', 'cut', 'changed'])
def test_a_damaged_entry_is_compiled_again(gl_ctx, make_shader_dir, compiles, damage):
    d = make_shader_dir(SHADERS)
    build(gl_ctx, d)
    compiles.clear()
    entries = list(Path(os.environ['TLANG_CACHE_DIR']).glob('*.program'))
    assert len(entries) == 2
    entries[0].write_bytes(damage(entries[0].read_bytes()))

    sm = build(gl_ctx, d)
    assert len(compiles) == 1 and [result(gl_ctx, sm, name) for name in 'ab'] == [7, 8]
    compiles.clear()
    build(gl_ctx, d)
    assert not compiles


@pytest.mark.gl
def test_a_refused_binary_is_compiled_again(gl_ctx, make_shader_dir, compiles, monkeypatch):
    d = make_shader_dir(SHADERS)
    build(gl_ctx, d)
    compiles.clear()
    get = BinaryStore.get
    monkeypatch.setattr(BinaryStore, 'get', lambda self, keys: {
        key: ProgramBinary(binary.format, b'of another driver')
        for key, binary in get(self, keys).items()})
    sm = build(gl_ctx, d)
    assert compiles == ['moderngl a', 'moderngl b']
    assert [result(gl_ctx, sm, name) for name in 'ab'] == [7, 8] and gl_ctx.error == 'GL_NO_ERROR'

    # and is not tried on every start
    assert not list(Path(os.environ['TLANG_CACHE_DIR']).glob('*.program'))


@pytest.mark.gl
@pytest.mark.parametrize('patch', [
    lambda m: m.setattr(program_binary, '_moderngl', None),
    lambda m: m.setattr('tlang.compiler.compile_ahead.takes_binaries', lambda: False),
], ids=['another moderngl', 'no binaries'])
def test_it_builds_where_binaries_do_not_work(gl_ctx, make_shader_dir, compiles, monkeypatch, patch):
    patch(monkeypatch)
    sm = build(gl_ctx, make_shader_dir(SHADERS))
    assert [result(gl_ctx, sm, name) for name in 'ab'] == [7, 8]
    assert {'moderngl a', 'moderngl b'} <= set(compiles)


@pytest.mark.gl
def test_without_the_cache_no_binary_is_kept(gl_ctx, make_shader_dir, compiles):
    build(gl_ctx, make_shader_dir(SHADERS), cache=False)
    assert sorted(compiles) == ['a', 'b']
    assert not list(Path(os.environ['TLANG_CACHE_DIR']).glob('*'))


def test_code_only_keeps_what_decides_the_program():
    src = ('#version 450\n#line 3 "a"\n  #define X 1 // one\n'
           '/* a\nb */ float f = X;\n\n# line 9\nint g;\n')
    assert code_only(src) == '#version 450\n#define X 1\nfloat f = X;\nint g;'
    assert code_only(src + 'int h = __LINE__;') == src + 'int h = __LINE__;'


def test_the_store_gives_back_what_it_was_given(tmp_path):
    store, binaries = BinaryStore(tmp_path), {'k' * 64: ProgramBinary(36385, bytes(range(256)) * 9)}
    assert store.get(binaries) == {}
    store.put(binaries)
    assert store.get(['j' * 64, *binaries]) == binaries
