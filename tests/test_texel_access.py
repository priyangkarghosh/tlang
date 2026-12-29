# -------------------------------------------------------------
# @file          test_texel_access.py
# @description   `field[q]` reads a texel, and `field[q] = v;` writes one.
# -------------------------------------------------------------

import struct

import pytest

from tlang.compiler.texel_access import rewrite_texels
from tlang.errors import TlangSyntaxError

UNITS = """\
uniform sampler2D _a;
uniform usampler2D _b;
uniform sampler2DArray _layers;
uniform sampler2D _shares[6];
uniform samplerBuffer _list;
uniform samplerCube _sky;
uniform sampler2DShadow _shadow;
uniform sampler2DMS _many;
layout(rgba16f) uniform image2D _out;
layout(r32ui) uniform uimage2D _ids;
layout(r32i) uniform iimage3D _signed;
layout(rgba16f) uniform image2D _outs[3];
"""


def rewritten(code: str) -> str:
    """`code` as it comes out, without the declarations."""
    return rewrite_texels(UNITS + code, 'm')[0].removeprefix(UNITS)


def body(code: str) -> str:
    return rewritten(f'void main() {{ {code} }}\n').removeprefix('void main() { ').removesuffix(' }\n')


@pytest.mark.parametrize('code, glsl', [
    ('vec4 v = _a[q];', 'vec4 v = texelFetch(_a, q, 0);'),
    ('float v = _a[q].r;', 'float v = texelFetch(_a, q, 0).r;'),
    ('float v = _a[q][1];', 'float v = texelFetch(_a, q, 0)[1];'),
    ('v = _a [ q ] ;', 'v = texelFetch(_a ,  q , 0) ;'),
    ('v = _layers[ivec3(q, 2)];', 'v = texelFetch(_layers, ivec3(q, 2), 0);'),
    ('v = _list[i];', 'v = texelFetch(_list, i);'),
    ('v = _out[q] + _out[q + 1];', 'v = imageLoad(_out, q) + imageLoad(_out, q + 1);'),
    # in another's place
    ('v = _a[_b[q].xy];', 'v = texelFetch(_a, texelFetch(_b, q, 0).xy, 0);'),
    ('v = _a[ivec2(x[i], _b[ivec2(y[j], 0)].r)];',
     'v = texelFetch(_a, ivec2(x[i], texelFetch(_b, ivec2(y[j], 0), 0).r), 0);'),
    # an array's own index comes first
    ('v = _shares[i][q];', 'v = texelFetch(_shares[i], q, 0);'),
    ('v = _shares[_b[q].r][q];', 'v = texelFetch(_shares[texelFetch(_b, q, 0).r], q, 0);'),
    ('v = texture(_shares[i], uv);', 'v = texture(_shares[i], uv);'),
    ('_outs[i][q] = v;', 'imageStore(_outs[i], q, tlang_vec4(v));'),
    # over several lines
    ('v = _a[\n  ivec2(x,\n        y)\n];', 'v = texelFetch(_a, \n  ivec2(x,\n        y)\n, 0);'),
    # compared, not written
    ('if (_b[q].r == 1u && _b[q] != w) v = 1;',
     'if (texelFetch(_b, q, 0).r == 1u && texelFetch(_b, q, 0) != w) v = 1;'),
    ('if (_b[q].r <= 1u || _b[q].r >= 2u) v = 1;',
     'if (texelFetch(_b, q, 0).r <= 1u || texelFetch(_b, q, 0).r >= 2u) v = 1;'),
])
def test_a_read(code, glsl):
    assert body(code) == glsl


@pytest.mark.parametrize('code, glsl', [
    ('_out[q] = v;', 'imageStore(_out, q, tlang_vec4(v));'),
    ('_ids[q] = 3u;', 'imageStore(_ids, q, tlang_uvec4(3u));'),
    ('_signed[q] = ivec2(1, 2);', 'imageStore(_signed, q, tlang_ivec4(ivec2(1, 2)));'),
    ('_out[q] = _out[q] * _a[q].r;',
     'imageStore(_out, q, tlang_vec4(imageLoad(_out, q) * texelFetch(_a, q, 0).r));'),
    ('_out[_b[q].xy] = v;', 'imageStore(_out, texelFetch(_b, q, 0).xy, tlang_vec4(v));'),
    ('_out[q] = vec4(f(a, b[1]), g(c), 0, 1);', 'imageStore(_out, q, tlang_vec4(vec4(f(a, b[1]), g(c), 0, 1)));'),
    ('_out[q] = a ? b : c;', 'imageStore(_out, q, tlang_vec4(a ? b : c));'),
    ('_out[q] = a == b ? c : d;', 'imageStore(_out, q, tlang_vec4(a == b ? c : d));'),
    # with no braces
    ('if (x) _out[q] = v; else _out[p] = w;',
     'if (x) imageStore(_out, q, tlang_vec4(v)); else imageStore(_out, p, tlang_vec4(w));'),
    ('for (int i = 0; i < 4; i++) _out[q + i] = v;',
     'for (int i = 0; i < 4; i++) imageStore(_out, q + i, tlang_vec4(v));'),
    ('for (;; _out[q] = v) {}', 'for (;; imageStore(_out, q, tlang_vec4(v))) {}'),
    # after a comma
    ('_out[q] = v, _out[p] = w;',
     'imageStore(_out, q, tlang_vec4(v)), imageStore(_out, p, tlang_vec4(w));'),
    ('int i = 0, j; x = f(a, b), _out[q] = v;',
     'int i = 0, j; x = f(a, b), imageStore(_out, q, tlang_vec4(v));'),
    ('for (int i = 0; i < 4; i++, _out[q] = v) {}',
     'for (int i = 0; i < 4; i++, imageStore(_out, q, tlang_vec4(v))) {}'),
    ('if (x) {} i++, _out[q] = v;', 'if (x) {} i++, imageStore(_out, q, tlang_vec4(v));'),
    ('if (x) y = 1; else i++, _out[q] = v;', 'if (x) y = 1; else i++, imageStore(_out, q, tlang_vec4(v));'),
    ('do _out[q] = v; while (x);', 'do imageStore(_out, q, tlang_vec4(v)); while (x);'),
    # over several lines
    ('_out[q]\n    = a\n    + b;', 'imageStore(_out, q, tlang_vec4(\na\n    + b));'),
    ('_out[q] = vec4(a,  // the first; of two\n    b);',
     'imageStore(_out, q, tlang_vec4(vec4(a,  // the first; of two\n    b)));'),
    ('_out[q] = a  // why\n    ;', 'imageStore(_out, q, tlang_vec4(a))  // why\n    ;'),
])
def test_a_write(code, glsl):
    assert body(code) == glsl


@pytest.mark.parametrize('code', [
    'v = texelFetch(_a, q, 2);',
    'imageStore(_out, q, v);',
    'v = texture(_a, uv);',
    'v = b._a[q];',  # a member
    'v = b . _a[q];',
    'v = x_a[q] + _ab[q];',
    'v = _sky[q];',
    'v = _many[q];',
    'v = _shadow[q];',
    '// v = _a[q];\n',
    '/* _out[q] = v; */',
    'float _a[4]; _a[1] = 2.0;',
    'vec4 _out[2], x; _out[0] = x;',
    'vec4 x, _out[2]; _out[0] = x;',
    'vec4 x = f(a, b), _out[2] = vec4[2](x, x); _out[0] = x;',
    'float x[2] = {1.0, 2.0}, _a[2] = {3.0, 4.0}; _a[0] = x[1];',
    'const highp vec4 x = v, _a[1] = vec4[1](x); y = _a[0];',
    'if (z) {} vec4[2] x, _a = x; _a[0] = v;',
    'for (int i = 0, _b[2] = int[2](1, 2); i < _b[1]; i++) {}',
])
def test_the_rest_is_left_alone(code):
    assert body(code) == code


def test_comments_among_the_code_stay():
    assert body('v = _a[q]; // was _b[q]\n') == 'v = texelFetch(_a, q, 0); // was _b[q]\n'


def test_a_parameter_is_read_as_its_type():
    assert rewritten('vec4 f(sampler2D tex, ivec2 q) { return tex[q]; }\n') == (
        'vec4 f(sampler2D tex, ivec2 q) { return texelFetch(tex, q, 0); }\n')
    assert rewritten('void f(writeonly uimage2D img, vec4 tex[4]) { img[q] = 1u; tex[0] = x; }\n') == (
        'void f(writeonly uimage2D img, vec4 tex[4]) { imageStore(img, q, tlang_uvec4(1u)); tex[0] = x; }\n')
    assert rewritten('vec4 f(in sampler2D tex[2]) { return tex[1][q]; }\n') == (
        'vec4 f(in sampler2D tex[2]) { return texelFetch(tex[1], q, 0); }\n')


def test_a_parameter_is_its_functions_own():
    code = 'vec4 f(sampler2D tex) { return tex[q]; }\nfloat g(float tex[2]) { return tex[1]; }\n'
    assert rewritten(code) == code.replace('return tex[q]', 'return texelFetch(tex, q, 0)')


def test_a_parameter_hides_a_unit():
    code = 'float f(float _a[4]) { return _a[1]; }\nvec4 g() { return _a[q]; }\n'
    assert rewritten(code) == code.replace('_a[q]', 'texelFetch(_a, q, 0)')
    # one of another kind
    assert rewritten('vec4 f(image2D _a) { return _a[q]; }\n') == 'vec4 f(image2D _a) { return imageLoad(_a, q); }\n'


@pytest.mark.parametrize('code', [
    'struct S { vec4 _a[4]; };\n', 'struct S { float n, _a[4]; };\n', 'buffer B { vec4 _a[4]; } b;\n', 'void f(vec4 _a[2]);\n',
])
def test_a_declaration_of_another_thing_is_left_alone(code):
    main = 'void main() { v = _a[q]; }\n'
    assert rewritten(code + main) == code + main.replace('_a[q]', 'texelFetch(_a, q, 0)')


def test_a_local_hides_a_unit_in_its_function():
    code = 'float f() { float _a[4]; return _a[1]; }\nvec4 g() { return _a[q]; }\n'
    assert rewritten(code) == code.replace('_a[q]', 'texelFetch(_a, q, 0)')


def test_macros():
    assert rewritten('#define AT(q) _a[q].rgb  // _b[q]\n') == '#define AT(q) texelFetch(_a, q, 0).rgb  // _b[q]\n'
    assert rewritten('#define PUT(q, v) _out[q] = v\nvoid main() { PUT(p, w); }\n') == (
        '#define PUT(q, v) imageStore(_out, q, tlang_vec4(v))\nvoid main() { PUT(p, w); }\n')
    assert rewritten('#define PUT _out[q] = \\\n  a + \\\n  b\nvoid main() { PUT; }\n') == (
        '#define PUT imageStore(_out, q, tlang_vec4(\\\n  a + \\\n  b))\nvoid main() { PUT; }\n')


@pytest.mark.parametrize('code, words', [
    ('_out[q] += v;', 'in place'),
    ('_out[q] >>= v;', 'in place'),
    ('_out[q]++;', 'in place'),
    ('--_ids[q];', 'in place'),
    ('_outs[1][q] -= v;', 'in place'),
    ('_out[q].r = 1.0;', 'whole texel'),
    ('_out[q][0] = 1.0;', 'whole texel'),
    ('_a[q].r = v;', "'_a' is a sampler2D, which takes a whole texel"),
    ('_a[q] *= v;', r"'_a' is a sampler2D, .* in place, .* write it with '='$"),
    ('_out[q] = _ids[q] = v;', "texel of '_ids' has no value .* a statement of its own"),
    ('_out[q] = _outs[1][q] = _ids[q] = v;', "texel of '_outs' has no value"),
    ('x = _out[q] = v;', "texel of '_out' has no value"),
    ('_out[q] = f(_ids[q] = v);', "texel of '_ids' has no value"),
    ('_shares[1][q] = v;', "'_shares' is a sampler2D array, which can't be written"),
])
def test_a_write_that_cannot_be_says_why(code, words):
    src = f'#version 450\n#line 1 "lib"\n{UNITS}#line 7 "m"\nvoid main() {{\n    {code}\n}}\n'
    with pytest.raises(TlangSyntaxError, match=words) as error:
        rewrite_texels(src, 'x')
    assert str(error.value).startswith('m:8: ')


def test_only_the_functions_that_a_write_needs_come_along():
    assert rewrite_texels(UNITS + 'void main() { v = _out[q]; }', 'm')[1] == ''
    needed = rewrite_texels(UNITS + 'void main() { _out[q] = 1.0; }', 'm')[1]
    assert needed.count('vec4 tlang_vec4(') == 5 and 'uvec4' not in needed


def test_no_access_leaves_the_source():
    assert rewrite_texels(UNITS + 'void main() {}', 'm') == (UNITS + 'void main() {}', '', {})


@pytest.mark.parametrize('declared, image, vector', [
    ('uniform sampler2D _f;', 'uniform writeonly image2D tlang_img_f;', 'vec4'),
    ('layout(binding = 2) uniform sampler3D _f;', 'uniform writeonly image3D tlang_img_f;', 'vec4'),
    ('uniform isampler2DArray _f;', 'uniform writeonly iimage2DArray tlang_img_f;', 'ivec4'),
    ('uniform usampler2D _f;', 'uniform writeonly uimage2D tlang_img_f;', 'uvec4'),
])
def test_a_sampler_that_is_written_gets_an_image(declared, image, vector):
    src, needed, written = rewrite_texels(f'{declared}\nvoid main() {{ _f[q] = _f[p] + 1; }}\n', 'm')
    assert src == (f'{declared} {image}\n'
                   f'void main() {{ imageStore(tlang_img_f, q, tlang_{vector}(texelFetch(_f, p, 0) + 1)); }}\n')
    assert f'{vector} tlang_{vector}(' in needed and written == {'tlang_img_f': '_f'}


def test_the_size_of_a_sampler_that_is_written():
    code = ('vec4 f(sampler2D _a) { return _a[textureSize(_a, 0) - 1]; }\n'
            'void main() { _a[q + textureSize( _a, 0)] = 1; p = textureSize(_a, 1) + textureSize(_b, 0); }\n')
    assert rewrite_texels(UNITS + code, 'm').src.endswith(
        'vec4 f(sampler2D _a) { return texelFetch(_a, textureSize(_a, 0) - 1, 0); }\n'
        'void main() { imageStore(tlang_img_a, q + imageSize(tlang_img_a), tlang_vec4(1)); '
        'p = textureSize(_a, 1) + textureSize(_b, 0); }\n')


def test_a_macro_may_write_a_sampler():
    code = '#define PUT(q, v) _a[q] = v\nvoid main() { PUT(p, w); }\n'
    src, _, written = rewrite_texels(UNITS + code, 'm')
    assert '#define PUT(q, v) imageStore(tlang_img_a, q, tlang_vec4(v))\n' in src and written == {'tlang_img_a': '_a'}


def test_a_sampler_parameter_cannot_be_written():
    with pytest.raises(TlangSyntaxError, match="'tex' is a sampler2D parameter, which can't be written"):
        rewrite_texels('void f(sampler2D tex) { tex[q] = v; }\n', 'm')


LIB = """\
vec4 doubled(sampler2D tex, ivec2 at) { return tex[at] * 2.0; }
"""

KERNEL = """\
[include(lib)]
uniform sampler2D _in;
uniform sampler2D _both[2];
layout(rgba32f) uniform image2D _result;
layout(r32ui) uniform uimage2D _count;
layout(std430) buffer Out { vec4 o[]; };

#define SEEN(q) _in[q].r

[compute]
void read() {
    ivec2 q = ivec2(1, 0);
    o[0] = _in[q];
    o[1] = doubled(_in, q);
    for (int i = 0; i < 2; i++) o[2 + i] = _both[i][q];
    o[4] = vec4(SEEN(q), _in[ivec2(_in[q].r - 2.0, 0)].rgb);
}

[compute]
void write() {
    _result[ivec2(0)] = 1.0;
    _result[ivec2(1, 0)] = vec2(2.0, 3.0);
    if (true) _result[ivec2(2, 0)] =
        vec3(4.0);
    _result[ivec2(3, 0)] = vec4(5.0);
    _result[ivec2(4, 0)] = ivec2(6, 7);
    _result[ivec2(5, 0)] = _result[ivec2(3, 0)] + 1;
    _count[ivec2(0)] = 7;
    _count[ivec2(1, 0)] = 3 > 2;
}
"""


@pytest.mark.gl
def test_texels_on_the_gpu(gl_ctx, build_manager, make_shader_dir):
    m = build_manager(make_shader_dir({'lib.tlang': LIB, 'm.tlang': KERNEL})).m
    field = gl_ctx.texture((2, 1), 4, struct.pack('8f', 8, 9, 10, 11, 2, 3, 4, 5), dtype='f4')
    other = gl_ctx.texture((2, 1), 4, struct.pack('8f', *range(8)), dtype='f4')
    out = gl_ctx.buffer(reserve=80)
    m.read.dispatch(1, Out=out, _in=field, _both=[field, other])
    assert struct.unpack('20f', out.read()) == (
        2, 3, 4, 5, 4, 6, 8, 10, 2, 3, 4, 5, 4, 5, 6, 7, 2, 8, 9, 10)

    result = gl_ctx.texture((6, 1), 4, struct.pack('24f', *[-1] * 24), dtype='f4')
    count = gl_ctx.texture((2, 1), 1, dtype='u4')
    m.write.dispatch(1, _result=result, _count=count)
    gl_ctx.memory_barrier()
    assert struct.unpack('24f', result.read()) == (
        1, 1, 1, 1, 2, 3, 0, 0, 4, 4, 4, 0, 5, 5, 5, 5, 6, 7, 0, 0, 6, 6, 6, 6)
    assert struct.unpack('2I', count.read()) == (7, 1)


@pytest.mark.gl
def test_writes_after_a_comma_on_the_gpu(gl_ctx, build_manager, make_shader_dir):
    m = build_manager(make_shader_dir({'m.tlang': '''
uniform writeonly image2D _a;
uniform writeonly image2D _b;
[compute(1)] void k() {
    ivec2 q = ivec2(0);
    _a[q] = 1.0, _b[q] = vec4(2);
    for (int i = 1; i < 3; _a[q + ivec2(i, 0)] = i, _b[q + ivec2(i, 0)] = i * 2, i++) {}
}
'''})).m
    a, b = (gl_ctx.texture((3, 1), 1, dtype='f4') for _ in range(2))
    m.k.dispatch(_a=a, _b=b)
    assert struct.unpack('3f', a.read()) == (1, 1, 2) and struct.unpack('3f', b.read()) == (2, 2, 4)


@pytest.mark.gl
def test_a_sampler_that_is_only_written_goes(gl_ctx, build_manager, make_shader_dir):
    sm = build_manager(make_shader_dir({'m.tlang': '''
uniform sampler2D _in;
uniform sampler2D _out;

[compute]
void k() { _out[textureSize(_out, 0) - 1] = _in[ivec2(0)] * 2.0; }
'''}))
    kernel = sm['m'].kernels['k']
    assert set(kernel.texture_units) == {'_in'}
    (unit,) = kernel.image_units.values()

    field, out = (gl_ctx.texture((1, 1), 4, struct.pack('4f', 1, 2, 3, 4), dtype='f4') for _ in range(2))
    out.bind_to_image(unit, read=False, write=True)
    field.use(kernel.texture_units['_in'])
    kernel.mglo.run()
    gl_ctx.memory_barrier()
    assert struct.unpack('4f', out.read()) == (2, 4, 6, 8)
