# -------------------------------------------------------------
# @file          test_struct_args.py
# @description   A struct's constructor with named arguments, and its members' defaults: the calls
#                they become, what is left alone, their errors, and a kernel that makes them.
# -------------------------------------------------------------

from types import SimpleNamespace

import numpy as np
import pytest

from tlang.compiler.plan import BuildOptions
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.compiler.struct_args import StructScope, declare_structs
from tlang.compiler.tree import TreePlanner
from tlang.errors import SourceLocation, TlangAttributeError, TlangError, TlangSyntaxError
from tlang.shader_source_line import ShaderSourceLine
from tlang.shader_stages import ShaderStage

# for a build that fails before it links
NO_GL = SimpleNamespace(info={}, extensions=set())

LIB = '''\
struct CellHeader {
    int interiorShape; uint shapeStart; uint shapeCount; uint _pad0 = 0u; uint _pad1 = 0u;
};
struct S { int a; int b = 2; int c; };
'''


def _planner(
    sources: dict[str, str], constants: dict | None = None, options: BuildOptions | None = None,
) -> tuple[TreePlanner, dict]:
    planner = TreePlanner(NO_GL, options or BuildOptions(version='430 core'), constants or {})
    return planner, planner.plan(sources)


def _source(sources: dict[str, str], **kwargs) -> str:
    planner, plans = _planner(sources, **kwargs)
    assert not planner.failures, planner.failures
    (artifact,) = plans['main'].artifacts
    return artifact.sources[ShaderStage.COMP]


def _code(glsl: str) -> str:
    """The GLSL without its #line directives and the printf functions."""
    kept = (line for line in glsl.splitlines() if not line.startswith(('#line', 'void printf')))
    return '\n'.join(kept)


def _error(sources: dict[str, str]) -> TlangError:
    planner, _ = _planner(sources)
    (error,) = planner.failures['main']
    return error


def _kernel(body: str, above: str = '', include: str = 'lib') -> str:
    head = f'[include({include})]\n{above}[buffer] int out_[];\n'
    return f'{head}\n[compute(1)]\nvoid cs() {{\n{body}\n}}\n'


def _lowered(body: str, above: str = '') -> str:
    return _code(_source({'lib': LIB, 'main': _kernel(body, above)}))


def _scope(lib: str) -> StructScope:
    lines = {i: ShaderSourceLine('lib', line) for i, line in enumerate(lib.splitlines(True), 1)}
    return StructScope(declare_structs(lines))


def _at(_: int) -> SourceLocation:
    return SourceLocation('main', 1)


# the declaration


def test_a_default_leaves_the_struct():
    process = ShaderProcessor('lib', LIB)
    text = ''.join(line.data for _, line in sorted(process.src_map.items()))
    assert text.splitlines() == [
        'struct CellHeader {',
        '    int interiorShape; uint shapeStart; uint shapeCount; uint _pad0; uint _pad1;',
        '};',
        'struct S { int a; int b; int c; };',
    ]
    header = process.structs[0]
    assert [(m.name, m.default) for m in header.members] == [
        ('interiorShape', None), ('shapeStart', None), ('shapeCount', None), ('_pad0', '0u'),
        ('_pad1', '0u')]


def test_a_default_may_take_lines_and_comments():
    src = ('struct T {\n    vec2 a = vec2(0.0,   // x\n                  1.0),\n         b;\n'
           '    float w[2] = float[2](1.0, 2.0);\n};\n')
    process = ShaderProcessor('lib', src)
    text = ''.join(line.data for _, line in sorted(process.src_map.items()))
    assert text == 'struct T {\n    vec2 a\n,\n         b;\n    float w[2];\n};\n'
    assert [(m.name, m.default, m.line) for m in process.structs[0].members] == [
        ('a', 'vec2(0.0, 1.0)', 2), ('b', None, 4), ('w', 'float[2](1.0, 2.0)', 5)]


# the calls


@pytest.mark.parametrize('written, lowered', [
    ('CellHeader(1, 2u, 3u)', 'CellHeader(1, 2u, 3u, 0u, 0u)'),
    ('CellHeader(1, shapeCount=3u, shapeStart=2u)', 'CellHeader(1, 2u, 3u, 0u, 0u)'),
    ('CellHeader(1, shapeCount = 3u, shapeStart = 2u, _pad1 = 9u)',
     'CellHeader(1, 2u, 3u, 0u, 9u)'),
    ('S(1, c=3)', 'S(1, 2, 3)'),
    ('S(c=3, a=1)', 'S(1, 2, 3)'),
    ('S(a=f(1, 2), c=v[0])', 'S(f(1, 2), 2, v[0])'),
    ('S(1, c=x <= 2 ? 1 : 0)', 'S(1, 2, x <= 2 ? 1 : 0)'),
    ('S(1,c=3).b > 0 ? S(a=1, c=2) : S(0,0,0)', 'S(1, 2, 3).b > 0 ? S(1, 2, 2) : S(0,0,0)'),
    ('S[2](S(c=1, a=0), S(1, 2, 3))', 'S[2](S(0, 2, 1), S(1, 2, 3))'),
])
def test_a_call_becomes_glsls(written, lowered):
    scope = _scope(LIB)
    assert scope.lower(f'x = {written};', _at) == f'x = {lowered};'


@pytest.mark.parametrize('written', [
    'S( 1 ,2,  3 )',                                     # complete, as it is
    'CellHeader(1, 2u, 3u, 0u, 0u)',
    'S(x == 1 ? 1 : 0, y != 2, z >= 3)',                 # not named
    'S(i += 1, j -= 1, k <<= 1)',
    'vec4(x = 1.0)', 'f(x = 1)', 'T(a = 1)',             # not a struct's
    'obj.S(a = 1)', 'obj . S(a = 1)',                    # a member
    'layout(x = 1) S(a = 1)', 'int S(int a = 1)',        # not an expression
    '/* S(a = 1) */ // S(c = 1)',                        # comments
    'printf("S(a=1) %d", 1)',                            # strings
    'S make(int a = 1)', 'S x; struct S2 { S s; }',
])
def test_what_isnt_such_a_call_is_left_as_it_is(written):
    assert _scope(LIB).lower(written, _at) == written


def test_a_complete_kernel_is_left_as_it_is():
    written = 'S s = S( 1 ,2,\n  3 ); // S(a=1)\nCellHeader h = CellHeader(1, 2u, 3u, 0u, 0u);'
    main = _kernel(written)
    glsl = _code(_source({'lib': LIB, 'main': main}))
    assert written in glsl


def test_a_call_over_several_lines_keeps_them():
    body = '''\
    S s = S(
        c = 3,     // the last
        a = 1
    );
    int after = 0;'''
    lines = _source({'lib': LIB, 'main': _kernel(body)}).splitlines()
    start = lines.index('    S s = S(')
    # four lines, as written
    expected = ['    S s = S(', '        1', '    , 2,', '        3);', '    int after = 0;']
    assert lines[start:start + 5] == expected


def test_a_call_in_a_macro_keeps_its_line_breaks():
    above = '#define MK(x) S(c = x, \\\n                a = 1)\n'
    glsl = _code(_source({'lib': LIB, 'main': _kernel('S s = MK(5);', above)}))
    assert '#define MK(x) S(\\\n                1, 2, x)' in glsl


def test_the_calls_in_a_module_text_and_a_raw_declaration():
    main = '''\
[include(lib)]
const S K = S(c=5, a=4);
[buffer] int out_[];

[compute(1)] [glsl(const S L = S(a=1, c=1);)]
void cs() { out_[0] = K.b + L.c; }
'''
    glsl = _code(_source({'lib': LIB, 'main': main}))
    assert 'const S K = S(4, 2, 5);' in glsl and 'const S L = S(1, 2, 1);' in glsl


def test_an_extern_struct_is_made_from_python_and_named_in_glsl():
    main = '''\
struct Trace { int steps; float relax; };
[extern] Trace trace;
[buffer] float out_[];

[compute(1)]
void cs() { Trace t = Trace(relax=2.0, steps=trace.steps); out_[0] = t.relax; }
'''
    glsl = _code(_source({'main': main}, constants={'trace': {'steps': 4, 'relax': 1.5}}))
    assert 'const Trace trace = Trace(4, 1.5);' in glsl
    assert 'Trace t = Trace(4, 2.0);' in glsl  # its member read as its literal


def test_an_extern_of_a_struct_with_defaults_takes_every_member():
    main = '''\
struct Trace { int steps; float relax = 1.0; };
[extern] Trace trace;
[buffer] float out_[];

[compute(1)]
void cs() { out_[0] = Trace(steps=1).relax + trace.relax; }
'''
    glsl = _code(_source({'main': main}, constants={'trace': {'steps': 4, 'relax': 1.5}}))
    assert 'const Trace trace = Trace(4, 1.5);' in glsl and 'Trace(1, 1.0).relax' in glsl


# defaults


def test_an_enum_default_and_member():
    lib = ('enum Profile { AIR, RADIAL };\n'
           'struct Look { Profile kind = Profile.RADIAL; float ior; };\n')
    main = _kernel('Look a = Look(ior=1.0), b = Look(Profile.AIR, 2.0);')
    glsl = _code(_source({'lib': lib, 'main': main}))
    assert 'struct Look { int kind; float ior; };' in glsl
    assert 'Look a = Look(tlang_Profile_RADIAL, 1.0), b = Look(tlang_Profile_AIR, 2.0);' in glsl


def test_a_member_named_as_an_enum_is_named_in_a_call():
    lib = 'enum Profile { AIR };\nstruct T { int Profile; int b = 1; };\n'
    glsl = _code(_source({'lib': lib, 'main': _kernel('T t = T(Profile = Profile.AIR);')}))
    assert 'T t = T(tlang_Profile_AIR, 1);' in glsl


def test_a_default_that_makes_a_struct():
    lib = LIB + 'struct Outer { S inner = S(a=1, c=3); int n; };\n'
    main = _kernel('Outer o = Outer(n=4), p = Outer(inner=S(5, 6, 7), n=1);')
    glsl = _code(_source({'lib': lib, 'main': main}))
    assert 'Outer o = Outer(S(1, 2, 3), 4), p = Outer(S(5, 6, 7), 1);' in glsl


def test_an_array_member_and_its_default():
    lib = 'struct W { float w[2] = float[2](1.0, 2.0); int n; };\n'
    main = _kernel('W a = W(n=1), b = W(float[2](3.0, 4.0), 2);')
    glsl = _code(_source({'lib': lib, 'main': main}))
    assert 'W a = W(float[2](1.0, 2.0), 1), b = W(float[2](3.0, 4.0), 2);' in glsl


def test_a_default_comes_before_a_member_without_one():
    lib = 'struct D { int a = 1; int b; };\n'
    glsl = _code(_source({'lib': lib, 'main': _kernel('D d = D(b=2), e = D(3, 4);')}))
    assert 'D d = D(1, 2), e = D(3, 4);' in glsl
    assert "'b' isn't given" in str(_error({'lib': lib, 'main': _kernel('D d = D(3);')}))


def test_templates_in_a_default_and_a_call():
    lib = 'struct T { int a = {{ N }}; int b; };\n'
    sources = {'lib': lib, 'main': _kernel('T t = T(b={{ M }});')}
    glsl = _code(_source(sources, constants={'N': 3, 'M': 4}))
    assert 'struct T { int a; int b; };' in glsl and 'T t = T(3, 4);' in glsl


def test_a_struct_through_two_includes():
    main = _kernel('S s = S(1, c=3);', include='mid')
    sources = {'lib': LIB, 'mid': '[include(lib)]\n', 'main': main}
    assert 'S s = S(1, 2, 3);' in _code(_source(sources))


def test_an_include_doesnt_see_the_structs_of_the_module_that_includes_it():
    lib = 'int helper() { return T(a = 1).a; }\n'
    main = 'struct T { int a; int b = 1; };\n' + _kernel('out_[0] = helper();')
    assert 'return T(a = 1).a;' in _source({'lib': lib, 'main': main})


def test_a_printf_keeps_its_text():
    options = BuildOptions(version='430 core')
    glsl = _code(_source({'lib': LIB, 'main': _kernel('printf("S(a=1) %d\\n", S(1, c=3).b);')},
                         options=options))
    assert 'S(1, 2, 3).b' in glsl
    assert options.printf_table.snapshot()[0] == ['S(a=1) %d\n']


# errors


@pytest.mark.parametrize('call, message', [
    ('S(a=1, 3)', "main:6: S(...): a positional argument can't follow a named one"),
    ('S(1, a=1, c=2)', "main:6: S(...): 'a' is given twice"),
    ('S(1, c=1, c=2)', "main:6: S(...): 'c' is given twice"),
    ('S(1, q=2, c=3)',
     "main:6: 'S(q=...)': struct 'S' has no member 'q'. Its members are a, b and c."),
    ('S(1, cc=2)', "struct 'S' has no member 'cc'. Its members are a, b and c. Did you mean 'c'?"),
    ('S(x = 1, c = 2)', "'S(x=...)': struct 'S' has no member 'x'"),
    ('S(1, 2, 3, 4)', "main:6: S(...): struct 'S' has 3 members, but 4 arguments are given"),
    ('S(1)', "main:6: S(...): 'c' isn't given, and has no default"),
    ('CellHeader(1, shapeStart=2u)',
     "main:6: CellHeader(...): 'shapeCount' isn't given, and has no default"),
])
def test_a_wrong_call_says_what_is_wrong(call, message):
    error = _error({'lib': LIB, 'main': _kernel(f'int x; x = {call}.a;')})
    assert isinstance(error, TlangAttributeError) and message in str(error)


def test_an_error_has_the_line_of_its_argument():
    body = 'S s = S(\n    a = 1,\n    q = 2);'
    assert str(_error({'lib': LIB, 'main': _kernel(body)})).startswith('main:8: ')


@pytest.mark.parametrize('src, error, message', [
    ('struct T { int a = ; };', TlangSyntaxError, "demo:1: struct 'T': 'a =' has no default"),
    ('struct T { int a; int b = a + 1; };', TlangAttributeError,
     "struct 'T': the default of 'b' names the member 'a', which it can't see"),
    ('struct T { uint n = 0u; uint items[]; };', TlangAttributeError,
     "struct 'T' ends in a runtime-sized array, so GLSL has no constructor of it, and 'n' can't"),
    ('struct T { int a = 1; };\n#if 0\nstruct T { int a; };\n#endif', TlangAttributeError,
     "struct 'T' is declared twice, at demo:1 and at demo:3"),
    ('struct T { int a = 1; int f(int x) = 2; };', TlangSyntaxError,
     "struct 'T': expected 'Type name;' or 'Type name = default;', found 'int f(int x) = 2'"),
    ('struct T { int a = 1; int f(); };', TlangSyntaxError,
     "struct 'T': tlang can't read 'int f()'"),
    ('[varyings] struct V { flat int k = 1; };', TlangSyntaxError,
     "struct 'V': 'k = 1': a [varyings] struct's members can't have defaults"),
    ('[buffer] struct B { uint a = 0u; };', TlangSyntaxError,
     "struct 'B': 'a = 0u': a [buffer] struct's members can't have defaults"),
    ('void f() { struct L { int a = 1; }; }', TlangSyntaxError,
     "demo:1: struct 'L' is declared in 'f', so its members can't have defaults"),
])
def test_a_wrong_declaration_says_what_is_wrong(src, error, message):
    with pytest.raises(error) as raised:
        ShaderProcessor('demo', f'{src}\n')
    assert message in str(raised.value)


def test_a_runtime_sized_struct_has_no_named_call():
    lib = 'struct R { uint n; uint items[]; };\n'
    error = _error({'lib': lib, 'main': _kernel('R r = R(n = 1u);')})
    message = "R(...): struct 'R' ends in a runtime-sized array, so GLSL has no constructor of it"
    assert message in str(error)


def test_a_struct_with_no_defaults_is_left_to_the_driver_when_short():
    assert 'S2 s = S2(1);' in _code(_source({'lib': 'struct S2 { int a; int b; };\n',
                                             'main': _kernel('S2 s = S2(1);')}))


# what a kernel reads

GL_LIB = '''\
enum Profile { AIR, UNIFORM, RADIAL = 7 };
struct CellHeader {
    int interiorShape;
    uint shapeStart;
    uint shapeCount;
    uint _pad0 = 0u;
    uint _pad1 = 41u;
};
struct Look { Profile kind = Profile.RADIAL; float w[2] = float[2](0.5, 1.5); int n; };
struct PlainHeader { int interiorShape; uint shapeStart; uint shapeCount; uint _pad0; uint _pad1; };
struct PlainLook { int kind; float w[2]; int n; };
'''

GL_MAIN = '''\
[include(lib)]
[buffer] CellHeader cells[];
[buffer] Look looks[];
[buffer] PlainHeader plains[];
[buffer] PlainLook plainLooks[];

[compute(1)]
void cs_fill() {
    int interior = 3;
    uint start = 4u, written = 5u;
    cells[0] = CellHeader(interior, start, written);
    cells[1] = CellHeader(interior, shapeCount=written, shapeStart=start);
    cells[2] = CellHeader(
        interiorShape = -1,
        shapeStart = 6u,
        shapeCount = 7u,
        _pad1 = 8u
    );
    looks[0] = Look(n=1);
    looks[1] = Look(Profile.UNIFORM, n=2, w=float[2](2.5, 3.5));
    plains[0] = PlainHeader(0, 0u, 0u, 0u, 0u);
    plainLooks[0] = PlainLook(0, float[2](0.0, 0.0), 0);
}
'''


def _run(gl_ctx, shaders) -> tuple[np.ndarray, np.ndarray]:
    cells, looks = shaders.layout('cells'), shaders.layout('looks')
    out = {name: gl_ctx.buffer(reserve=shaders.layout(name).size(3))
           for name in ('cells', 'looks', 'plains', 'plainLooks')}
    shaders.main.cs_fill.dispatch(1, **out)
    return (np.frombuffer(out['cells'].read(), cells.dtype, offset=cells.size(0)),
            np.frombuffer(out['looks'].read(), looks.dtype, offset=looks.size(0)))


@pytest.mark.gl
def test_a_kernel_makes_structs_by_name_and_by_default(gl_ctx, build_manager, make_shader_dir):
    shaders = build_manager(make_shader_dir({'lib.tlang': GL_LIB, 'main.tlang': GL_MAIN}))
    cells, looks = _run(gl_ctx, shaders)
    assert cells['interiorShape'].tolist() == [3, 3, -1]
    assert cells['shapeStart'].tolist() == [4, 4, 6]
    assert cells['shapeCount'].tolist() == [5, 5, 7]
    assert cells['_pad0'].tolist() == [0, 0, 0]
    assert cells['_pad1'].tolist() == [41, 41, 8]
    assert looks['kind'][:2].tolist() == [7, 1]
    assert looks['w'][:2].tolist() == [[0.5, 1.5], [2.5, 3.5]]
    assert looks['n'][:2].tolist() == [1, 2]


@pytest.mark.gl
def test_a_default_doesnt_change_a_layout(gl_ctx, build_manager, make_shader_dir):
    shaders = build_manager(make_shader_dir({'lib.tlang': GL_LIB, 'main.tlang': GL_MAIN}))
    for name, plain in (('cells', 'plains'), ('looks', 'plainLooks')):
        layout, other = shaders.layout(name), shaders.layout(plain)
        assert layout.size(3) == other.size(3)
        assert layout.dtype == other.dtype
        assert [layout.offset(f'{name}.{m}') for m in layout.dtype.names] == \
            [other.offset(f'{plain}.{m}') for m in other.dtype.names]
    assert shaders.layout('cells').size(1) == 20 and shaders.layout('looks').size(1) == 16


@pytest.mark.gl
def test_a_changed_default_is_built_again(gl_ctx, build_manager, make_shader_dir):
    def pads(lib: str) -> list[int]:
        shaders = build_manager(make_shader_dir({'lib.tlang': lib, 'main.tlang': GL_MAIN}))
        return _run(gl_ctx, shaders)[0]['_pad1'].tolist()

    assert pads(GL_LIB) == [41, 41, 8]
    assert pads(GL_LIB.replace('_pad1 = 41u', '_pad1 = 42u')) == [42, 42, 8]


@pytest.mark.gl
def test_a_driver_error_in_a_named_argument_has_its_line(gl_ctx, build_manager, make_shader_dir):
    from tlang import TlangCompileError

    main = GL_MAIN.replace('shapeCount = 7u,', 'shapeCount = undefinedThing,')
    with pytest.raises(TlangCompileError) as raised:
        build_manager(make_shader_dir({'lib.tlang': GL_LIB, 'main.tlang': main}))
    assert str(raised.value.location) == 'main:16'
