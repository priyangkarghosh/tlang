# -------------------------------------------------------------
# @file          test_access_scan.py
# @description   What access_scan calls a write. Missing one is a race, so it must err toward writes.
# -------------------------------------------------------------

import pytest

from tlang.compiler.access_scan import written_images, written_members

BLOCK = 'layout(std430, binding = 0) buffer Data { uint count; uint data[]; };\n'
NAMED = 'layout(std430, binding = 0) buffer Args { uint count; uvec4 groups[]; } args;\n'


def writes(body: str, head: str = BLOCK, before: str = '') -> set[str]:
    (members,) = written_members(f'#version 460\n{head}{before}void main() {{\n{body}\n}}\n').values()
    return members


@pytest.mark.parametrize('body', [
    'data[i] = 1u;', 'data[i] += 1u;', 'data[i] <<= 1;', 'data[i]++;', '++data[i];', '--data[i];',
    'data[f(g[i], 2)] = 1u;', 'data[data2[i]].x = 1.0;', 'data [ i ] . xy = v;',
    'atomicAdd(data[i], 1u);', 'x = atomicMax(data[i], 4u);', 'atomicCompSwap(data[g(i, 2)], 0u, 1u);',
    'data[i]\n    = 1u;', '(data[i]) = 1u;', '( ( data[i] ).x )++;', 'uaddCarry(1u, 2u, data[i]);', 'x = modf(y, data[i]);',
])
def test_writes(body):
    assert 'data' in writes(body)


@pytest.mark.parametrize('body', [
    'x = data[i];', 'if (data[i] == 1u) x = 2;', 'x = data[i] + 1u;', 'bool b = data[i] <= 3u;', 'x = f(data[i]);',
    '// data[i] = 1u;', '/* data[i] = 1u; */', 'x[data[i]] = 1u;', 'atomicAdd(other[data[i]], 1u);',
    'x = data.length();', 'thing.data = 1;', 'if (a) (x) = data[i];', 'x = (data[i]);', 'uaddCarry(data[i], 2u, y);',
])
def test_reads(body):
    assert 'data' not in writes(body)


def test_members_are_told_apart():
    assert writes('count = data[0];') == {'count'}
    assert writes('args.groups[i].x = args.count;', NAMED) == {'groups'}
    assert writes('args.count = args.groups[i].x;', NAMED) == {'count'}


def test_a_local_of_an_instance_members_name_is_not_it():
    assert writes('uint count = 3u; count += args.count;', NAMED) == set()


def test_out_arguments_are_writes():
    fill = 'void fill(int n, out uint v, inout uint w) { v = w; }\n'
    assert 'data' in writes('fill(1, data[i], x);', before=fill)
    assert 'data' in writes('fill(1, x, data[g(i, 2)]);', before=fill)
    assert 'data' not in writes('fill(data[i], x, y);', before=fill)


def test_a_macro_that_names_it_is_a_write():
    assert 'data' in writes('PUT(i)', before='#define PUT(i) data[i] = 1u\n')


def test_an_argument_of_a_macro_is_a_write():
    assert writes('INC(count);', before='#define INC(x) \\\n    x += 1u\n') == {'count'}


def test_a_macro_over_several_lines_that_names_it_is_a_write():
    assert writes('INC;', before='#define INC \\\n    count += 1u\n') == {'count'}


def test_an_element_of_a_block_array_is_a_write():
    assert writes('args[at[i]].count = 1u;', NAMED.replace('args;', 'args[2];')) == {'count'}


def test_an_image_a_macro_names_is_written():
    src = '#define PUT(p, v) imageStore(img, p, v)\nlayout(rgba8) uniform image2D img;\nvoid main() { PUT(q, w); }\n'
    assert written_images(src) == {'img'}


def test_a_write_in_a_helper_counts():
    assert 'data' in writes('put();', before='void put() { data[0] = 1u; }\n')


def test_images():
    head = ''.join(f'layout(rgba8) {q} uniform image2D {n};\n' for q, n in (
        ('readonly', 'a'), ('writeonly', 'b'), ('', 'c'), ('', 'd'), ('', 'e')))
    body = ('x = imageLoad(a, p); imageStore(b, p, x); x = imageLoad(c, p); s = imageSize(c); imageStore(d, p, x);'
            'f(e);')
    assert written_images(f'#version 460\n{head}void main() {{ {body} }}') == {'b', 'd', 'e'}
