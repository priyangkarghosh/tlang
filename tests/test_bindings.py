# -------------------------------------------------------------
# @file          test_bindings.py
# @description   Everything an artifact declares is bound in one call, and checked in one once
#                it is linked.
# @license       MIT
# -------------------------------------------------------------

from types import SimpleNamespace

import pytest

from tlang.compiler.binding_registry import Bindings, allocate, finish_link, rank_buffers
from tlang.shader_stages import ShaderStage

SRC = '''#version 430 core
layout(std430) buffer Out { float o[]; };
layout(std140) uniform Frame { float time; };
uniform sampler2D maps[2];
uniform sampler2D unused;
layout(r32f) uniform image2D img;
uniform atomic_uint hits;
layout(binding = 3) uniform atomic_uint idle;
layout(local_size_x = 1) in;
void main() {
    o[0] = time + texture(maps[0], vec2(0)).x + texture(maps[1], vec2(0)).x;
    imageStore(img, ivec2(0), vec4(atomicCounterIncrement(hits)));
}
'''


def test_one_call_binds_every_kind():
    patched, bindings = allocate(SimpleNamespace(info={}), 'k', {ShaderStage.COMP: SRC}, {'Out': 5})
    assert bindings == Bindings(
        buffers={'Out': 5}, uniform_blocks={'Frame': 0}, textures={'maps': 0, 'unused': 1},
        images={'img': 0}, counters={'idle': (3, 0), 'hits': (0, 0)},
    )
    src = patched[ShaderStage.COMP]
    assert 'layout(binding = 5, std430) buffer Out' in src
    assert 'layout(binding = 0, std140) uniform Frame' in src
    assert 'layout(binding = 0, offset = 0) uniform atomic_uint hits' in src


def test_the_most_declared_buffer_ranks_first():
    shared, other = 'buffer S { uint s; };', 'buffer A { uint a; };'
    assert rank_buffers([shared, f'{shared}\n{other}']) == {'S': 0, 'A': 1}


@pytest.mark.gl
def test_a_linked_program_has_the_bindings_it_uses(gl_ctx):
    patched, bindings = allocate(gl_ctx, 'k', {ShaderStage.COMP: SRC}, {})
    program = gl_ctx.compute_shader(patched[ShaderStage.COMP])
    used = finish_link(program, 'k', bindings)
    assert used == Bindings(
        buffers={'Out': 0}, uniform_blocks={'Frame': 0}, textures={'maps': (0, 1)},
        images={'img': 0}, counters={'hits': (0, 0)},
    )
    assert program['Out'].binding == 0 and bindings.textures == {'maps': 0, 'unused': 1}


@pytest.mark.gl
@pytest.mark.parametrize('decl, use, message', [
    ('#define BLOCK(n) buffer B##n { float b##n[]; }\nBLOCK(x);', 'bx[0]', "didn't find block 'Bx'"),
    ('#define BLOCK(n) layout(std140) uniform U##n { float u##n; }\nBLOCK(x);', 'o[1] = ux; o[0]',
     "didn't find block 'Ux'"),
    ('buffer A { float a[]; } arr[2];', 'arr[0].a[0] = arr[1].a[0]; o[0]', 'an array of blocks'),
])
def test_a_block_tlang_cannot_bind_is_an_error(gl_ctx, make_shader_dir, decl, use, message):
    from tlang import ShaderManager
    from tlang.errors import TlangBindingError

    d = make_shader_dir({'m.tlang': f"""{decl}
buffer Out {{ float o[]; }};
[shader('compute')]
[numthreads(1, 1, 1)]
void cs() {{ {use} = 1.0; }}
"""})
    with pytest.raises(TlangBindingError, match=message):
        ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d))
