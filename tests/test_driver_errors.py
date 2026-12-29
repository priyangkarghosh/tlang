# -------------------------------------------------------------
# @file          test_driver_errors.py
# @description   The .tlang line a driver's compile error points at.
# @license       MIT
# -------------------------------------------------------------

import pytest

from tlang.compiler.binding_registry import Bindings
from tlang.compiler.plan import NAMED_LINES, ArtifactPlan
from tlang.compiler.shader import Shader
from tlang.errors import TlangCompileError
from tlang.shader_stages import ShaderStage


@pytest.fixture
def shader():
    shader = Shader.__new__(Shader)
    shader._name = 'm'
    return shader


@pytest.mark.parametrize('message, location', [
    ('a.lib(7) : error C1008: undefined variable "x"', 'a.lib:7'),
    ('"a.lib"(7) : error C1008: undefined variable "x"', 'a.lib:7'),
    ('ERROR: "a.lib":7: undeclared identifier', 'a.lib:7'),
    ('0(7) : error C1008: undefined variable "x"', 'm:7'),
    ('m(3) : warning C7050: "x" might be used before being initialized\nm(9) : error C1008: undefined', 'm:9'),
    ('0:7(12): error: `x\' undeclared', 'm:7'),
    ('"a.lib":7(12): error: `x\' undeclared', 'a.lib:7'),
    ("ERROR: 0:7: 'x' : undeclared identifier", 'm:7'),
    ('it broke', 'm'),
])
def test_the_line_of_a_driver_error(shader, message, location):
    assert str(shader._parse_error_location(message)) == location


@pytest.mark.parametrize('message, shown', [
    ('error C1115: unable to find compatible overloaded function "tlang_uvec4(float)"', 'a texel here takes a uvec4, not a (float)'),
    ('error C1115: unable to find compatible overloaded function "texelFetch(sampler2D, uvec2, int)"',
     """(sampler2D, uvec2, int)". A texel's index is an int, ivec2 or ivec3: 'field[ivec2(q)]'"""),
    ("error: no matching function for call to `tlang_uvec4(float)'; candidates are:", 'a texel here takes a uvec4, not a (float)'),
    ("error: no matching function for call to `texelFetch(sampler2D, uvec2, int)'; candidates are:",
     "(sampler2D, uvec2, int)'. A texel's index is an int, ivec2 or ivec3: 'field[ivec2(q)]'"),
    ('error C1038: declaration of "tlang_blkx" conflicts', 'declaration of "x" conflicts'),
    ('error C1038: declaration of "tlang_imgfield" conflicts', 'declaration of "field" conflicts'),
])
def test_a_driver_error_is_in_the_terms_of_the_shader(shader, message, shown):
    plan = ArtifactPlan('cs', {ShaderStage.COMP: ''}, {ShaderStage.COMP: 'cs'}, Bindings({}, {}, {}, {}, {}), '', ({}, []))
    assert shown in str(shader._driver_error(plan, f'm(7) : {message}'))


@pytest.mark.parametrize('message, location, shown', [
    ('2:7(12): error: `x\' undeclared', 'a.lib:7', '"a.lib":7(12): error'),
    ("ERROR: 2:7: 'x' : undeclared identifier", 'a.lib:7', 'ERROR: "a.lib":7:'),
    ('2(7) : error C1008: undefined variable "x"', 'a.lib:7', '"a.lib"(7) : error'),
    ('1:3(1): warning: 2:7 is a ratio\n1:9(4): error: `x\' undeclared', 'm:9', '"m":9(4): error'),
    ('0:7(12): error: `x\' undeclared', 'm:7', '0:7(12): error'),
])
def test_a_module_that_the_driver_has_by_number_is_named(shader, message, location, shown):
    bindings = Bindings({}, {}, {}, {}, {})
    plan = ArtifactPlan('cs', {ShaderStage.COMP: ''}, {ShaderStage.COMP: 'cs'}, bindings, '', ({}, []), modules=('m', 'a.lib'))
    error = shader._driver_error(plan, message)
    assert str(error.location) == location
    assert shown in str(error)


# what a driver without GL_ARB_shading_language_include is given

FILES = {
    'lib.tlang': 'float twice(float x) { return 2 * x; }\n',
    'main.tlang': '[include(lib)]\n[buffer] float xs[];\n[compute(1)] void k() { xs[0] = twice(xs[0]); }\n',
}


@pytest.fixture
def without_named_lines(monkeypatch):
    monkeypatch.setattr('tlang.compiler.shader_manager.NAMED_LINES', 'GL_NOT_THERE')


@pytest.mark.gl
def test_lines_have_numbers_where_the_driver_takes_no_names(
    without_named_lines, build_manager, make_shader_dir,
):
    shaders = build_manager(make_shader_dir(FILES), keep_sources=True)
    source = shaders['main'].sources['k']
    assert '"' not in source and '#extension' not in source
    assert '#line 1 ' in source


@pytest.mark.gl
@pytest.mark.parametrize('cached', [False, True])
def test_an_error_names_the_module_that_a_line_has_the_number_of(
    without_named_lines, build_manager, make_shader_dir, cached,
):
    files = FILES | {'lib.tlang': '\n\nfloat twice(float x) { return 2 * y; }\n'}
    folder = make_shader_dir(files)
    for _ in range(1 + cached):
        with pytest.raises(TlangCompileError) as raised: build_manager(folder)
        assert str(raised.value.location) == 'lib:3'


@pytest.mark.gl
def test_lines_have_names_where_the_driver_takes_them(gl_ctx, build_manager, make_shader_dir):
    if NAMED_LINES not in gl_ctx.extensions: pytest.skip('the driver takes only numbers')
    source = build_manager(make_shader_dir(FILES), keep_sources=True)['main'].sources['k']
    assert f'#extension {NAMED_LINES} : enable\n' in source
    assert '"main"' in source and '"lib"' in source
