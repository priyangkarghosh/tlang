# -------------------------------------------------------------
# @file          test_enums.py
# @description   `enum Name { A, B };`: the constants its values become, its name as a type, what a
#                module that includes it sees, its errors, and a kernel that reads them.
# -------------------------------------------------------------

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tlang.compiler.plan import BuildOptions
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.compiler.tree import TreePlanner
from tlang.errors import TlangAttributeError, TlangError, TlangSyntaxError
from tlang.shader_stages import ShaderStage

# for a build that fails before it links
NO_GL = SimpleNamespace(info={}, extensions=set())

ROOT = Path(__file__).resolve().parent.parent

LIB = '''\
enum Profile { AIR, UNIFORM, RADIAL, LINEAR };
enum Tile : uint {
    EMPTY,          // nothing in it
    EDGELESS = 4,
    EDGES,
};
struct Shape { Profile kind; float ior; };
'''

MAIN = '''\
[include(lib)]
[buffer] Shape shapes[];

Profile pick(Profile p) { return p == Profile.AIR ? Profile.RADIAL : Profile(1); }

[compute(1)]
void cs() {
    Profile p = pick(shapes[0].kind);
    switch (p) { case Profile.LINEAR: break; default: break; }
    Tile t = Tile.EDGES;
    shapes[0].ior = float(t);
}
'''


def _text(src: str) -> str:
    process = ShaderProcessor('demo', src)
    return ''.join(line.data for _, line in sorted(process.src_map.items()))


def _planner(
    sources: dict[str, str], constants: dict | None = None, options: BuildOptions | None = None,
) -> tuple[TreePlanner, dict]:
    planner = TreePlanner(NO_GL, options or BuildOptions(version='450 core'), constants or {})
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


# the declaration


def test_each_value_is_a_constant_on_its_own_line():
    text = _text(LIB)
    profile = ' '.join(f'const int tlang_Profile_{v} = {i};'
                       for i, v in enumerate(('AIR', 'UNIFORM', 'RADIAL', 'LINEAR')))
    assert text.splitlines()[:5] == [
        f' {profile} ',
        '',
        '    const uint tlang_Tile_EMPTY = 0u;          // nothing in it',
        '    const uint tlang_Tile_EDGELESS = 4u;',
        '    const uint tlang_Tile_EDGES = 5u;',
    ]
    assert 'enum' not in text and text.count('\n') == LIB.count('\n')


@pytest.mark.parametrize('values, expected', [
    ('A = 0x10, B', ['16', '17']),
    ('A = -2, B, C', ['-2', '-1', '0']),
    ('A = 010, B = +3', ['8', '3']),
    ('A = 5u, B', ['5', '6']),
    ('A = 3, B = A, C = E.A, D', ['3', '3', '3', '4']),
    ('A = 2147483646, B', ['2147483646', '2147483647']),
])
def test_a_value_counts_up_from_the_last(values, expected):
    text = _text(f'enum E {{ {values} }};\n')
    assert re.findall(r'= (-?\d+);', text) == expected


def test_a_value_that_isnt_a_number_is_left_to_the_driver():
    text = _text('const int BASE = 3;\nenum E { A = BASE * 2, B, C = A | B, D = {{ N }} };\n')
    assert 'const int tlang_E_A = BASE * 2;' in text
    assert 'const int tlang_E_B = tlang_E_A + 1;' in text
    assert 'const int tlang_E_C = tlang_E_A | tlang_E_B;' in text
    assert 'const int tlang_E_D = {{ N }};' in text


def test_a_uint_enum_counts_in_uint():
    text = _text('enum E : uint { A = 0xFFFFFFFE, B, C = SOME, D };\n')
    assert '= 4294967294u;' in text and '= 4294967295u;' in text and 'tlang_E_C + 1u;' in text


def test_a_trailing_comma_and_an_empty_enum_are_allowed():
    assert _text('enum E { A, };\nenum F {};\n').split() == 'const int tlang_E_A = 0;'.split()


def test_comments_in_a_declaration_stay_out_of_its_values():
    text = _text('enum E {\n    A = 4 /* four */,\n    B // after\n};\n')
    assert 'const int tlang_E_A = 4;' in text and 'const int tlang_E_B = 5; // after' in text


def test_an_enum_after_an_extern_on_its_line_is_kept():
    process = ShaderProcessor('demo', '[extern] int N; enum E { A };\n')
    process.resolve_externs({'N': 2})
    text = ''.join(line.data for line in process.src_map.values())
    assert 'const int N = 2;' in text and 'const int tlang_E_A = 0;' in text and 'enum' not in text


@pytest.mark.parametrize('name', ['TextureMode', 'textureMode', 'imageKind', 'mixer', 'Int'])
def test_a_name_like_one_of_glsls_is_allowed(name):
    assert f'tlang_{name}_A' in _text(f'enum {name} {{ A }};\n')


# the uses


def test_the_lowering_of_names_values_and_types():
    glsl = _code(_source({'lib': LIB, 'main': MAIN}))
    assert 'struct Shape { int kind; float ior; };' in glsl
    pick = 'int pick(int p) { return p == tlang_Profile_AIR ? tlang_Profile_RADIAL : int(1); }'
    assert pick in glsl
    assert 'int p = pick(shapes[0].kind);' in glsl
    assert 'case tlang_Profile_LINEAR:' in glsl
    assert 'uint t = tlang_Tile_EDGES;' in glsl
    assert re.search(r'\bProfile\b|\bTile\b', glsl) is None


def test_the_lowering_keeps_every_line_where_it_was():
    lines = _source({'lib': LIB, 'main': MAIN}).splitlines()
    at = next(i for i, line in enumerate(lines) if 'tlang_Tile_EDGELESS = 4u' in line)
    above = next(line for line in reversed(lines[:at]) if line.startswith('#line'))
    assert above == '#line 1 "lib"' and at - lines.index(above) == 4


@pytest.mark.parametrize('written, lowered', [
    ('Profile kinds[4];', 'int kinds[4];'),
    ('Profile[2] two = Profile[2](Profile.AIR, Profile.LINEAR);',
     'int[2] two = int[2](tlang_Profile_AIR, tlang_Profile_LINEAR);'),
    ('const Profile first = Profile.AIR;', 'const int first = tlang_Profile_AIR;'),
    ('int n = int(Profile . RADIAL) + Profile.LINEAR.x;',
     'int n = int(tlang_Profile_RADIAL) + tlang_Profile_LINEAR.x;'),
    ('for (Profile p = Profile.AIR; p <= Profile.LINEAR; p++) {}',
     'for (int p = tlang_Profile_AIR; p <= tlang_Profile_LINEAR; p++) {}'),
])
def test_a_name_is_lowered_wherever_a_type_or_a_value_goes(written, lowered):
    assert lowered in _code(_source({'lib': LIB, 'main': _kernel(written)}))


def test_names_that_only_look_like_an_enum_are_left_alone():
    above = 'struct Look { float Profile; int RADIAL; };\n[buffer] Look looks[];\n'
    body = '''\
    int RADIAL = 3;                          // Profile.RADIAL, in a comment
    looks[0].Profile = float(RADIAL);
    looks[0] . Profile = 1.0;
    looks[0].RADIAL = Profile.RADIAL;
    printf("Profile.AIR %d Profile\\n", RADIAL);
    /* Profile.LINEAR
       Profile */'''
    options = BuildOptions(version='450 core')
    glsl = _code(_source({'lib': LIB, 'main': _kernel(body, above)}, options=options))
    assert 'struct Look { float Profile; int RADIAL; };' in glsl
    assert 'int RADIAL = 3;                          // Profile.RADIAL, in a comment' in glsl
    assert 'looks[0].Profile = float(RADIAL);' in glsl and 'looks[0] . Profile = 1.0;' in glsl
    assert 'looks[0].RADIAL = tlang_Profile_RADIAL;' in glsl
    assert '/* Profile.LINEAR\n       Profile */' in glsl
    assert options.printf_table.snapshot()[0] == ['Profile.AIR %d Profile\n']


def test_two_enums_may_have_a_value_of_one_name():
    lib = 'enum A { NONE, SOME };\nenum B { NONE = 4 };\n'
    glsl = _code(_source({'lib': lib, 'main': _kernel('out_[0] = A.NONE + B.NONE;')}))
    assert 'out_[0] = tlang_A_NONE + tlang_B_NONE;' in glsl


def test_a_macro_body_is_lowered():
    above = '#define KIND Profile.RADIAL // Profile.AIR\n#define T Profile\n'
    glsl = _code(_source({'lib': LIB, 'main': _kernel('T k = KIND; out_[0] = k;', above)}))
    assert '#define KIND tlang_Profile_RADIAL // Profile.AIR' in glsl and '#define T int' in glsl


def test_a_macro_body_names_only_values_that_are_there():
    above = '#define IS(k, P) ((k) == Profile.P)\n'
    error = _error({'lib': LIB, 'main': _kernel('', above)})
    assert isinstance(error, TlangAttributeError) and "'Profile.P'" in str(error)


def test_template_values_are_left_to_jinja():
    lib = 'enum E { A = {{ N }}, B };\n'
    main = _kernel('out_[0] = E.B * {{ Cfg.size }};')
    constants = {'N': 7, 'Cfg': SimpleNamespace(size=3)}
    glsl = _code(_source({'lib': lib, 'main': main}, constants=constants))
    assert 'const int tlang_E_A = 7;' in glsl and 'out_[0] = tlang_E_B * 3;' in glsl


def test_an_enum_is_written_once_however_often_it_is_included():
    main = _kernel('out_[0] = Profile.AIR;', include='lib, mid')
    sources = {'lib': LIB, 'mid': '[include(lib)]\n', 'main': main}
    assert _source(sources).count('const int tlang_Profile_AIR') == 1


def test_a_value_may_be_another_enums():
    mid = '[include(lib)]\nenum B { Y = A.X, Z };\n'
    main = _kernel('out_[0] = B.Z;', include='mid')
    sources = {'lib': 'enum A { X = 3 };\n', 'mid': mid, 'main': main}
    glsl = _code(_source(sources))
    assert 'const int tlang_B_Y = tlang_A_X;' in glsl
    assert 'const int tlang_B_Z = tlang_B_Y + 1;' in glsl


def test_an_include_doesnt_see_the_enums_of_the_module_that_includes_it():
    lib = 'int helper() { return Profile.AIR; }\n'
    main = f'{LIB}{_kernel("out_[0] = helper();")}'
    assert 'return Profile.AIR;' in _source({'lib': lib, 'main': main})


def test_a_varyings_member_and_a_raw_declaration_may_be_enums():
    main = '''\
[include(lib)]
[varyings] struct Out { flat Profile kind; vec2 uv; };

[vertex] [out(Out)]
void vs() { kind = Profile.LINEAR; uv = vec2(0.0); gl_Position = vec4(0.0); }

[fragment] [in(Out)] [glsl(out vec4 colour; uniform Profile wanted;)]
void fs() { colour = vec4(kind == wanted ? 1.0 : 0.0); }

[program('draw', vertex='vs', fragment='fs')]
'''
    planner, plans = _planner({'lib': LIB, 'main': main})
    assert not planner.failures
    (draw,) = plans['main'].artifacts
    assert 'layout(location = 0) flat out int kind;' in draw.sources[ShaderStage.VERT]
    fragment = draw.sources[ShaderStage.FRAG]
    assert 'layout(location = 0) flat in int kind;' in fragment
    assert 'uniform int wanted;' in fragment
    assert plans['main'].interfaces['Out'].members[0].type_name == 'int'


def test_a_precompiled_module_keeps_its_enums():
    above = '[extern(precompile=[false, true])] bool mode;\n'
    main = _kernel('out_[0] = mode ? Profile.RADIAL : 0;', above)
    _, plans = _planner({'lib': LIB, 'main': main})
    for variant in plans['main'].variants.values():
        assert 'mode ? tlang_Profile_RADIAL : 0;' in variant.artifacts[0].sources[ShaderStage.COMP]


# errors


def test_an_unknown_value_names_the_enum_and_its_values():
    error = _error({'lib': LIB, 'main': _kernel('int k = Profile.RADAIL;')})
    assert isinstance(error, TlangAttributeError)
    assert str(error) == ("main:6: 'Profile.RADAIL': enum 'Profile' has no value 'RADAIL'. Its "
                          "values are AIR, UNIFORM, RADIAL and LINEAR. Did you mean "
                          "'Profile.RADIAL'?")


def test_a_value_isnt_named_alone():
    glsl = _code(_source({'lib': LIB, 'main': _kernel('out_[0] = RADIAL;')}))
    assert 'out_[0] = RADIAL;' in glsl  # the driver says it isn't declared


@pytest.mark.parametrize('src, error, message', [
    ('enum E { A, B, A };', TlangAttributeError,
     "demo:1: enum 'E' has 'A' twice: at demo:1 and at demo:1"),
    ('enum E : float { A };', TlangSyntaxError,
     "demo:1: enum 'E' : float: an enum's type is int, the default, or uint"),
    ('enum E : { A };', TlangSyntaxError, "enum 'E' : ...: an enum's type is int"),
    ('enum { A, B };', TlangSyntaxError,
     "demo:1: expected 'enum Name { A, B };' or 'enum Name : uint { A, B };', found "
     "'enum { A, B };'"),
    ('enum E;', TlangSyntaxError, "expected 'enum Name { A, B };'"),
    ('enum class E { A };', TlangSyntaxError, "write 'enum Name { ... };', without 'class'"),
    ('enum E { A, B }', TlangSyntaxError, "demo:1: enum 'E': expected ';' after its '}'"),
    ('enum E { A, B } e;', TlangSyntaxError, "expected ';' after its '}'"),
    ('enum E { A,, B };', TlangSyntaxError,
     "enum 'E': expected a value, as 'A' or 'A = 4', found ''"),
    ('enum E { A = };', TlangSyntaxError, "found 'A ='"),
    ('enum E { 1, 2 };', TlangSyntaxError, "found '1'"),
    ('enum E { A B };', TlangSyntaxError, "found 'A B'"),
    ('enum E { A', TlangSyntaxError, "enum 'E': its '{' never closes"),
    ('enum E {\n#if X\n A,\n#endif\n};', TlangSyntaxError, "enum 'E': '#if' can't be inside it"),
    ('struct S { enum E { A }; int b; };', TlangSyntaxError, 'an enum is declared at module scope'),
    ('enum float { A };', TlangSyntaxError, "enum 'float': GLSL has a type of that name"),
    ('enum mix { A };', TlangSyntaxError, "enum 'mix': GLSL has a function of that name"),
    ('enum flat { A };', TlangSyntaxError, "enum 'flat': GLSL has a keyword of that name"),
    ('enum _E { A };', TlangSyntaxError, "an enum's name can't start or end with '_'"),
    ('enum E { _A };', TlangSyntaxError, "its constant for '_A' is tlang_E__A"),
    ('enum E { A = 2147483647, B };', TlangAttributeError, "'B' is 2147483648, which int"),
    ('enum E : uint { A = -1 };', TlangAttributeError, "'A' is -1, which uint can't hold"),
    ('enum E { A = E.B, B };', TlangAttributeError, "'E.B' is used before it is declared"),
    ('enum E { A = E.Q };', TlangAttributeError, "enum 'E' has no value 'Q'"),
])
def test_a_wrong_declaration_says_what_is_wrong(src, error, message):
    with pytest.raises(error) as raised:
        ShaderProcessor('demo', f'{src}\n')
    assert message in str(raised.value)


def test_an_error_has_the_line_of_its_value():
    message = r"^demo:4: enum 'E' has 'A' twice: at demo:2 and at demo:4$"
    with pytest.raises(TlangAttributeError, match=message):
        ShaderProcessor('demo', 'float x;\nenum E { A,\n    B,\n    A };\n')


def test_an_enum_in_a_function_is_an_error():
    error = _error({'lib': LIB, 'main': _kernel('    enum Local { A };')})
    assert isinstance(error, TlangSyntaxError)
    assert str(error).startswith('main:6: an enum is declared at module scope')


@pytest.mark.parametrize('lib, message', [
    ('enum Profile { A };', "enum 'Profile' is declared twice: at lib:1 and at main:1"),
    ('struct Profile { int a; };', "'Profile' has the name of a struct at lib:1, so rename one"),
    ('int Profile(int x) { return x; }', "enum 'Profile' has the name of a function at lib:1"),
    ('#define Profile(x) x', "enum 'Profile' has the name of a macro at lib:1"),
    ('const int Profile = 1;', "enum 'Profile' has the name of a const at lib:1"),
    ('[buffer] struct Profile { uint n; };', "has the name of a [buffer] declaration at lib:1"),
    ('enum Profile_A { B };', "'Profile_A.B' and 'Profile.A_B' are both tlang_Profile_A_B"),
])
def test_a_name_that_an_enum_shares_is_an_error(lib, message):
    error = _error({'lib': f'{lib}\n', 'main': 'enum Profile { A_B };\n[include(lib)]\n'})
    assert isinstance(error, TlangAttributeError) and message in str(error)


def test_two_includes_with_one_enum_fail_the_module_that_sees_both():
    sources = {'a': 'enum K { X };\n', 'b': 'enum K { Y };\n', 'main': '[include(a, b)]\n'}
    planner, _ = _planner(sources)
    assert list(planner.failures) == ['main']
    assert "enum 'K' is declared twice: at a:1 and at b:1" in str(planner.failures['main'][0])


def test_an_if_cant_see_an_enums_value():
    error = _error({'lib': LIB, 'main': _kernel('', '#if KIND == Profile.AIR\n#endif\n')})
    assert str(error) == ("main:2: an #if can't see 'Profile.AIR', as an enum's values aren't "
                          "macros. Use an if statement.")


def test_an_if_may_name_what_isnt_a_value():
    above = '#if defined(Profile)\n#endif\n'
    assert '#if defined(Profile)' in _source({'lib': LIB, 'main': _kernel('', above)})


# the editor


def _grammar() -> dict:
    path = ROOT / 'editors/vscode-tlang/syntaxes/tlang.tmLanguage.json'
    return json.loads(path.read_text('utf-8'))['repository']


@pytest.mark.parametrize('text, name, underlying', [
    ('enum Profile {', 'Profile', None), ('enum Tile : uint {', 'Tile', 'uint'),
    ('enum  E:int{', 'E', 'int'),
])
def test_the_grammar_knows_a_declaration(text, name, underlying):
    m = re.match(_grammar()['enum-declaration']['begin'], text)
    assert m and m.group(2) == name and m.group(4) == underlying


def test_the_grammar_knows_a_value():
    pattern = re.compile(_grammar()['enum-value']['match'])
    found = [m.group(1, 3) for m in pattern.finditer('Profile.RADIAL == Tile . EDGES_2')]
    assert found == [('Profile', 'RADIAL'), ('Tile', 'EDGES_2')]
    assert pattern.search('pos.xyz + shape.kind + Light.x + v.LENGTH') is None


# what a kernel reads

GL_LIB = '''\
enum Profile { AIR, UNIFORM, RADIAL = 7, LINEAR };
enum Tile : uint { EMPTY, EDGELESS = 0x10u, EDGES, };
struct Shape { Profile kind; float ior; Tile tile; Profile pair[2]; };
struct Plain { int kind; float ior; uint tile; int pair[2]; };
'''

GL_MAIN = '''\
[include(lib)]
[buffer] Shape shapes[];
[buffer] Plain plains[];

Profile next(Profile p) {
    switch (p) {
        case Profile.AIR: return Profile.UNIFORM;
        case Profile.UNIFORM: return Profile.RADIAL;
        case Profile.RADIAL: return Profile.LINEAR;
        default: return Profile.AIR;
    }
}

[compute(4)]
void cs_fill() {
    uint i = gl_GlobalInvocationID.x;
    Profile kinds[4] = Profile[](Profile.AIR, Profile.UNIFORM, Profile.RADIAL, Profile.LINEAR);
    shapes[i].kind = kinds[i];
    shapes[i].ior = float(next(kinds[i]));
    shapes[i].tile = i == 0u ? Tile.EMPTY : i == 1u ? Tile.EDGELESS : Tile.EDGES;
    shapes[i].pair[1] = Profile(i);
    plains[i].kind = int(i);
}
'''


def _filled(gl_ctx, shaders) -> np.ndarray:
    layout = shaders.layout('shapes')
    out = gl_ctx.buffer(reserve=layout.size(4))
    plains = gl_ctx.buffer(reserve=shaders.layout('plains').size(4))
    shaders.main.cs_fill.dispatch(1, shapes=out, plains=plains)
    return np.frombuffer(out.read(), layout.dtype, offset=layout.size(0))


@pytest.mark.gl
def test_a_kernel_reads_and_writes_an_included_enum(gl_ctx, build_manager, make_shader_dir):
    shaders = build_manager(make_shader_dir({'lib.tlang': GL_LIB, 'main.tlang': GL_MAIN}))
    got = _filled(gl_ctx, shaders)
    assert got['kind'].tolist() == [0, 1, 7, 8]
    assert got['ior'].tolist() == [1.0, 7.0, 8.0, 0.0]
    assert got['tile'].tolist() == [0, 16, 17, 17]
    assert got['pair'][:, 1].tolist() == [0, 1, 2, 3]


@pytest.mark.gl
def test_an_enum_member_is_laid_out_as_its_type(gl_ctx, build_manager, make_shader_dir):
    shaders = build_manager(make_shader_dir({'lib.tlang': GL_LIB, 'main.tlang': GL_MAIN}))
    shapes, plains = shaders.layout('shapes'), shaders.layout('plains')
    assert shapes.size(3) == plains.size(3) == 60
    assert shapes.offset('shapes.tile') == plains.offset('plains.tile') == 8
    assert shapes.dtype == plains.dtype
    assert [shapes.dtype.fields[m][1] for m in ('kind', 'ior', 'tile', 'pair')] == [0, 4, 8, 12]
    assert shapes.dtype['kind'] == np.int32 and shapes.dtype['tile'] == np.uint32


@pytest.mark.gl
def test_a_changed_enum_is_built_again(gl_ctx, build_manager, make_shader_dir):
    def kinds(lib: str) -> list[int]:
        shaders = build_manager(make_shader_dir({'lib.tlang': lib, 'main.tlang': GL_MAIN}))
        return _filled(gl_ctx, shaders)['kind'].tolist()

    assert kinds(GL_LIB) == [0, 1, 7, 8]
    assert kinds(GL_LIB.replace('RADIAL = 7', 'RADIAL = 20')) == [0, 1, 20, 21]


@pytest.mark.gl
def test_a_driver_error_points_at_the_enums_line(gl_ctx, build_manager, make_shader_dir):
    from tlang import TlangCompileError

    lib = 'enum Profile {\n    AIR,\n    UNIFORM = 2.5,\n};\n'
    files = {'lib.tlang': lib, 'main.tlang': _kernel('out_[0] = Profile.UNIFORM;')}
    with pytest.raises(TlangCompileError) as raised:
        build_manager(make_shader_dir(files))
    assert str(raised.value.location) == 'lib:3'
