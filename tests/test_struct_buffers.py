# -------------------------------------------------------------
# @file          test_struct_buffers.py
# @description   Buffers declared from a plain struct that ends in a runtime-sized array:
#                `struct S { uint count; uvec4 items[]; };` in the structs part of a file,
#                then `[buffer] S name;`. The link-time rewrite (compiler/struct_blocks.py)
#                blanks the struct and emits the block of its members with the instance
#                `name`, keeping line count. GL-free tests check the text; the GL tests prove
#                it compiles, binds by `name` and reads/writes through `name.member`,
#                including a struct from an [include]d module.
# -------------------------------------------------------------

import struct

import pytest

from tlang.compiler.struct_blocks import expand_struct_buffers


SHORTHAND_TEXT = '''\
struct Segments { uint count; uvec4 items[]; };
struct Plain { vec4 a; };
layout(std430) buffer segs__blk {
    coherent Segments segs;
};
layout(std430) buffer plain__blk {
    Plain plain;
};
'''


def test_struct_ending_in_a_runtime_array_becomes_the_block_with_an_instance():
    out = expand_struct_buffers(SHORTHAND_TEXT)
    assert 'struct Segments' not in out
    assert 'coherent uint count; coherent uvec4 items[];\n} segs;' in out


def test_line_count_is_kept():
    out = expand_struct_buffers(SHORTHAND_TEXT)
    assert out.count('\n') == SHORTHAND_TEXT.count('\n')


def test_struct_without_a_runtime_array_is_left_alone():
    out = expand_struct_buffers(SHORTHAND_TEXT)
    assert 'struct Plain { vec4 a; };' in out
    assert '    Plain plain;\n};' in out


def test_struct_inside_a_block_or_function_is_not_taken():
    src = '''\
layout(std430) buffer B { struct Inner { uint n; uint m[]; } inner; };
void f() { }
'''
    assert expand_struct_buffers(src) == src


def test_commented_struct_is_ignored():
    src = '// struct S { uint n; uint m[]; };\n'
    assert expand_struct_buffers(src) == src


def test_text_without_such_structs_is_unchanged():
    src = 'layout(std430) buffer xs__blk {\n    uint xs[];\n};\n'
    assert expand_struct_buffers(src) is src


GL_LIB_SRC = '''\
struct Counts { uint total; uint pad; uint values[]; };
'''

GL_MAIN_SRC = '''\
[include(lib)]

struct Pairs { uint pairCount; uvec2 pairs[]; };

[buffer] Counts counts;
[buffer] Pairs pairList;
[buffer] Pairs pairListPrev;

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_sum() {
    uint sum = 0u;
    for (uint i = 0u; i < uint(counts.values.length()); i++) sum += counts.values[i];
    counts.total = sum;

    pairList.pairCount = pairListPrev.pairCount + 1u;
    pairList.pairs[0] = pairListPrev.pairs[0] * 2u;
}
'''


@pytest.mark.gl
def test_gl_struct_buffers_bind_by_instance_and_dispatch(gl_ctx, make_shader_dir):
    d = make_shader_dir({'lib.tlang': GL_LIB_SRC, 'main.tlang': GL_MAIN_SRC})
    from tlang import ShaderManager

    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), strict=True)
    kernel = sm.get_shader('main').get_kernel('cs_sum')
    assert {'counts', 'pairList', 'pairListPrev'} <= set(kernel.bindings)

    counts = gl_ctx.buffer(struct.pack('6I', 0, 0, 1, 2, 3, 4))
    pairs = gl_ctx.buffer(struct.pack('4I', 0, 0, 0, 0))
    prev = gl_ctx.buffer(struct.pack('4I', 6, 0, 5, 7))
    kernel.bind_ssbo('counts', counts)
    kernel.bind_ssbo('pairList', pairs)
    kernel.bind_ssbo('pairListPrev', prev)
    kernel.dispatch(1, 1, 1)

    assert struct.unpack('6I', counts.read())[0] == 10
    assert struct.unpack('4I', pairs.read()) == (7, 0, 10, 14)

    for b in (counts, pairs, prev): b.release()


def test_member_comments_are_dropped_when_members_are_joined():
    src = '''\
struct Args {
    uint a;   // the first (a's comment)
    /* block */ uint b;
    uint items[];
};
layout(std430) buffer args__blk {
    Args args;
};
'''
    out = expand_struct_buffers(src)
    assert 'uint a; uint b; uint items[];\n} args;' in out
    assert '//' not in out.split('args__blk')[1]
