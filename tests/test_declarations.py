# -------------------------------------------------------------
# @file          test_declarations.py
# @description   Every way GLSL lets a block, sampler or image be declared gets its own binding.
# @license       MIT
# -------------------------------------------------------------

import pytest

from tlang.compiler.binding_registry import allocate
from tlang.compiler.dead_code import remove_dead_blocks, remove_dead_globals
from tlang.compiler.declarations import normalize_declarations, resolve_bindings
from tlang.errors import TlangBindingError
from tlang.shader_stages import ShaderStage


class Ctx:
    info = {'GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS': 8, 'GL_MAX_UNIFORM_BUFFER_BINDINGS': 8,
            'GL_MAX_TEXTURE_IMAGE_UNITS': 8, 'GL_MAX_IMAGE_UNITS': 8,
            'GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS': 8, 'GL_MAX_COMPUTE_UNIFORM_BLOCKS': 8}


def allocated(src: str):
    src = normalize_declarations(resolve_bindings(src, 'm'))
    patched, bindings = allocate(Ctx(), 'k', {ShaderStage.COMP: src}, {})
    return patched[ShaderStage.COMP], bindings.buffers, bindings.uniform_blocks


@pytest.mark.parametrize('declared, expected', [
    ('buffer A { uint a[]; };', 'layout(binding = 0) buffer A { uint a[]; };'),
    ('readonly buffer A { uint a[]; };', 'layout(binding = 0) readonly buffer A { uint a[]; };'),
    ('readonly layout(std430) buffer A { uint a[]; };',
     'layout(binding = 0, std430) readonly buffer A { uint a[]; };'),
    ('layout(std430) layout(row_major) buffer A { mat4 a[]; };',
     'layout(binding = 0, std430, row_major) buffer A { mat4 a[]; };'),
    ('layout(std430)\n// a comment\nbuffer A { uint a[]; };',
     'layout(binding = 0, std430) \n\nbuffer A { uint a[]; };'),
    ('layout(std430)\n  buffer A\n{ uint a[]; };', 'layout(binding = 0, std430) buffer A { uint a[]; };'),
    ('uniform A { float a; };', 'layout(binding = 0) uniform A { float a; };'),
])
def test_a_block_gets_a_binding(declared, expected):
    src, buffers, uniforms = allocated(declared)
    assert src.split() == expected.split()
    assert buffers | uniforms == {'A': 0}
    assert src.count('\n') == declared.count('\n')


@pytest.mark.parametrize('declared', [
    'uniform sampler2D a, b;', 'uniform highp sampler2D a;\nuniform sampler2D b;', 'uniform sampler2D a[2],\n b;',
])
def test_a_sampler_gets_a_unit(declared):
    src = normalize_declarations(declared)
    assert set(allocate(Ctx(), 'k', {ShaderStage.COMP: src}, {})[1].textures) == {'a', 'b'}
    assert src.count('\n') == declared.count('\n')


def test_a_removed_declaration_takes_its_qualifiers():
    src = ('readonly layout(std430) buffer A { uint a[]; };\n'
           'readonly uniform image2D img;\nlayout(std430) buffer B { uint b[]; };\nvoid main() { b[0] = 1u; }\n')
    src = remove_dead_globals(remove_dead_blocks(normalize_declarations(src)))
    assert 'readonly' not in src


def test_shared_memory_goes_where_nothing_names_it():
    src = ('shared uint total;\nshared vec3 each[8], spare;\nshared uint unused[4], other;\n'
           'void main() { total = uint(each[0].x); }\n')
    out = remove_dead_globals(src)
    assert 'shared uint total;' in out and 'shared vec3 each[8], spare;' in out and 'unused' not in out
    assert out.count('\n') == src.count('\n')


@pytest.mark.parametrize('define', ['#define SLOT 3\n', 'const int SLOT = 3;\n'])
def test_a_binding_may_be_a_name(define):
    src, buffers, _ = allocated(f'{define}layout(std430, binding = SLOT) buffer A {{ uint a[]; }};\n')
    assert buffers == {'A': 3} and 'binding = 3)' in src


@pytest.mark.parametrize('binding', ['MISSING', '1 + 2'])
def test_a_binding_that_is_not_a_number_raises(binding):
    with pytest.raises(TlangBindingError, match='a binding is a number'):
        allocated(f'layout(std430, binding = {binding}) buffer A {{ uint a[]; }};\n')


@pytest.mark.parametrize('src', [
    'layout(std430, binding = 2) readonly buffer A { uint a[]; };\n',
    'layout(std140) uniform A { float a; } inst;\n',
    'layout(rgba8, binding = 1) writeonly uniform image2D img;\n',
    'uniform sampler2D tex[4];\nuniform vec3 a, b;\n',
    '// buffer A { uint a[]; };\n',
])
def test_a_plain_declaration_is_left_as_it_is(src):
    assert normalize_declarations(resolve_bindings(src, 'm')) == src


@pytest.mark.gl
def test_a_buffer_without_a_layout_has_one_binding_in_every_kernel(gl_ctx, make_shader_dir):
    from tlang import ShaderManager

    d = make_shader_dir({'demo.tlang': """buffer Zed { float z[]; };
buffer Abe { float a[]; };
[compute(1)]
void cs_both() { z[0] = a[0]; }
[compute(1)]
void cs_zed() { z[0] = 1.0; }
"""})
    shader = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d))['demo']
    assert shader.kernels['cs_both'].bindings['Zed'] == shader.kernels['cs_zed'].bindings['Zed']
