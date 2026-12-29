# -------------------------------------------------------------
# @file          test_access_scan.py
# @description   What access_scan calls a write. Missing one is a race, so it must err toward writes.
# -------------------------------------------------------------

import pytest

from tlang.compiler.access_scan import merge_writes, scan_writes

BLOCK = 'layout(std430, binding = 0) buffer Data { uint count; uint data[]; };\n'
NAMED = 'layout(std430, binding = 0) buffer Args { uint count; uvec4 groups[]; } args;\n'


def writes(body: str, head: str = BLOCK, before: str = '') -> set[str]:
    (members,) = scan_writes(f'#version 450\n{head}{before}void main() {{\n{body}\n}}\n')[0].values()
    return {name for name, written in members.items() if written}


def images(head: str, body: str) -> set[str]:
    return set(scan_writes(f'#version 450\n{head}void main() {{ {body} }}')[1])


@pytest.mark.parametrize('body', [
    'data[i] = 1u;', 'data[i] += 1u;', 'data[i] <<= 1;', 'data[i]++;', '++data[i];', '--data[i];',
    'data[f(g[i], 2)] = 1u;', 'data[data2[i]].x = 1.0;', 'data [ i ] . xy = v;',
    'atomicAdd(data[i], 1u);', 'x = atomicMax(data[i], 4u);', 'atomicCompSwap(data[g(i, 2)], 0u, 1u);',
    'data[i]\n    = 1u;', '(data[i]) = 1u;', '((data[i]).p).x = 1.0;', 'uaddCarry(a, b, data[i]);',
    'umulExtended(a, b, hi, (data[i]));', 'x = frexp(v, data[i]);', 'x = modf(v, data[i]);',
    '( ( data[i] ).x )++;', '(' + ' ' * 100 + 'data[i]) = 1u;', '++' + ' ' * 20 + 'data[i];',
])
def test_writes(body):
    assert 'data' in writes(body)


@pytest.mark.parametrize('body', [
    'x = data[i];', 'if (data[i] == 1u) x = 2;', 'x = data[i] + 1u;', 'bool b = data[i] <= 3u;', 'x = f(data[i]);',
    '// data[i] = 1u;', '/* data[i] = 1u; */', 'x[data[i]] = 1u;', 'atomicAdd(other[data[i]], 1u);',
    'x = data.length();', 'thing.data = 1;', 'x = (data[i]) + 1u;', 'if ((data[i]) == 1u) x = 2;',
    'x = min((data[i]), 2u);', 'if (a) (x) = data[i];', 'x = (data[i]);', 'uaddCarry(data[i], 2u, y);',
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
    assert 'data' in writes('fill(1, data[i], x);', before='uint one() { return 1u; } ' + fill)
    assert 'data' in writes('fill(1, (data[i]), x);', before=fill)
    assert 'data' in writes('fill(1, x, data[g(i, 2)]);', before=fill)
    assert 'data' not in writes('fill(data[i], x, y);', before=fill)
    sized = 'void fill(int n[N(2, 3)], out uint v[N(2, 3)], int m) {}\n'
    assert 'data' in writes('fill(x, data, y);', before=sized)
    assert 'data' not in writes('fill(x, y, data[i]);', before=sized)


def test_a_macro_that_names_it_is_a_write():
    assert 'data' in writes('PUT(i)', before='#define PUT(i) data[i] = 1u\n')


def test_an_argument_of_a_macro_is_a_write():
    assert writes('INC(count);', before='#define INC(x) \\\n    x += 1u\n') == {'count'}


def test_a_macro_over_several_lines_that_names_it_is_a_write():
    assert writes('INC;', before='#define INC \\\n    count += 1u\n') == {'count'}


@pytest.mark.parametrize('define', [
    '#define PUT(b, i) b[i] = 1u\n', '#define PUT(b, i) \\\n    b[i] = 1u\n', '#define PUT(b, i) atomicAdd(b[i], 1u)\n',
    '#define OUT out\nvoid PUT(OUT uint v, int n) { v = 1u; }\n',
    '#define PUT(dst, v) dst = v\n',
])
def test_a_macro_it_is_given_to_is_a_write(define):
    assert 'data' in writes('PUT(data, 0);', before=define)


@pytest.mark.parametrize('define, body', [
    ('#define IS =', 'data[i] IS 1u;'), ('#define INC ++', 'INC data[i];'), ('#define BUF(n) n##ta', 'BUF(da)[i] = 1u;'),
])
def test_a_macro_that_hides_the_write_itself(define, body):
    assert 'data' in writes(body, before=define + '\n')


def test_a_macro_that_names_the_instance_is_a_write():
    assert 'groups' in writes('A.groups[i].x = 1u;', NAMED, before='#define A args\n')
    assert 'groups' in writes('A.groups[i].x = 1u;', NAMED, before='#define A \\\n    args\n')


def test_an_element_of_an_array_of_blocks_is_a_write():
    many = NAMED.replace('args;', 'args[3];')
    assert 'groups' in writes('args[pick[at[0]]].groups[i].x = 1u;', many)


def test_a_write_in_a_helper_counts():
    assert 'data' in writes('put();', before='void put() { data[0] = 1u; }\n')


def test_images():
    head = ''.join(f'layout(rgba8) {q} uniform image2D {n};\n' for q, n in (
        ('readonly', 'a'), ('writeonly', 'b'), ('', 'c'), ('', 'd'), ('', 'e')))
    body = ('x = imageLoad(a, p); imageStore(b, p, x); x = imageLoad(c, p); s = imageSize(c); imageStore(d, p, x);'
            'f(e);')
    assert images(head, body) == {'b', 'd', 'e'}


def test_an_image_is_read_only_by_its_qualifier_not_its_name():
    assert images('layout(rgba8) uniform image2D readonlyMap;\n', 'imageStore(readonlyMap, p, x);') == {'readonlyMap'}


def test_a_macro_that_names_an_image_is_a_write():
    head = 'layout(rgba8) uniform image2D a;\n#define PUT(x) imageStore(a, p, x)\n'
    assert images(head, 'x = imageLoad(a, p); PUT(x);') == {'a'}
    assert images('#define PUT(p, x) imageStore(a, p, x)\n' + head.split('\n')[0] + '\n', 'PUT(p, x);') == {'a'}


def test_struct_buffer_fields_are_told_apart():
    head = (
        'struct Args { uvec4 a; uvec4 b; uint count; };\n'
        'layout(std430, binding = 0) buffer ArgsBlk { Args args; };\n'
    )
    assert writes('args.b.y = args.a.x + float(args.count);', head) == {'args.b.y'}
    assert writes('atomicAdd(args.count, 1u);', head) == {'args.count'}
    assert writes('x = args.a.x + args.b.x;', head) == set()
    # whole-struct write marks the root member
    fill = 'void reset(out Args a) { a.count = 0u; }\n'
    assert writes('reset(args);', head, before=fill) == {'args'}


def test_local_variable_shadowing_a_buffer_member_is_not_a_write(caplog):
    # multi-declarator local with the buffer's name
    with caplog.at_level('WARNING', logger='tlang.compiler.access_scan'):
        assert writes('int e = 1, data = 2; data += e;') == set()
    assert any("shadows buffer member 'data'" in r.message for r in caplog.records)
    # function parameter with the buffer's name
    helper = 'int f(int data) { data += 1; return data; }\n'
    assert writes('int x = f(int(data[0]));', before=helper) == set()
    # inner-block shadow ends at its closing brace
    assert writes('{ int data = 1; data += 2; } data[0] = 3u;') == {'data'}
    # writing the buffer inside a local's initializer still counts
    assert writes('int x = (data[0] = 1u);') == {'data'}
    # for-loop header shadow covers the loop body, never leaking past it
    assert writes('for (int data = 0; data < 2; data++) { data += 1; }') == set()
    assert writes('for (int data = 0; data < 2; data++) {} data[0] = 1u;') == {'data'}


def test_local_shadowing_an_image_warns_and_is_not_a_write(caplog):
    head = 'layout(rgba8) uniform image2D a;\n'
    with caplog.at_level('WARNING', logger='tlang.compiler.access_scan'):
        assert images(head, 'vec4 x = imageLoad(a, p); { int a = 1; a += 2; }') == set()
    assert any("shadows image 'a'" in r.message for r in caplog.records)


def test_struct_field_with_buffer_member_name_does_not_warn(caplog):
    head = 'struct Span { int data; };\n' + BLOCK
    with caplog.at_level('WARNING', logger='tlang.compiler.access_scan'):
        assert writes('Span s; s.data = 1; data[0] = 2u;', head) == {'data'}
    assert not caplog.records


def test_a_program_writes_what_any_of_its_stages_does():
    vertex = {'Data': {'a': True, 'b': False}}, ['seen']
    fragment = {'Data': {'a': False, 'b': False}, 'More': {'c': True}}, ['lit']
    assert merge_writes([vertex, fragment]) == (
        {'Data': {'a': True, 'b': False}, 'More': {'c': True}}, ['lit', 'seen'])


@pytest.mark.parametrize('members', ['uint a; MORE uint b;', 'uint a; MORE', 'MORE'])
def test_a_block_whose_members_a_macro_declares_is_written(members):
    src = (f'#version 450\n#define MORE uint more;\nlayout(std430) buffer Data {{ {members} }};\n'
           'void main() { more = 1u; }\n')
    assert any(scan_writes(src)[0]['Data'].values())


def test_a_macro_as_an_array_size_writes_nothing():
    src = ('#version 450\n#define N 4\nlayout(std430) buffer Data { uint a[N]; };\n'
           'void main() { uint x = a[0]; }\n')
    assert scan_writes(src)[0] == {'Data': {'a': False}}
