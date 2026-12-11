# -------------------------------------------------------------
# @file          test_driver_errors.py
# @description   The .tlang line a driver's compile error points at.
# @license       MIT
# -------------------------------------------------------------

import pytest

from tlang.compiler.binding_registry import Bindings
from tlang.compiler.plan import ArtifactPlan
from tlang.compiler.shader import Shader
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
    ('it broke', 'm'),
])
def test_the_line_of_a_driver_error(shader, message, location):
    assert str(shader._parse_error_location(message)) == location


@pytest.mark.parametrize('message, shown', [
    ('error C1115: unable to find compatible overloaded function "tlang_uvec4(float)"', 'a texel here takes a uvec4, not a (float)'),
    ('error C1038: declaration of "x__blk" conflicts', 'declaration of "x" conflicts'),
    ('error C1038: declaration of "tlang_imgfield" conflicts', 'declaration of "field" conflicts'),
])
def test_a_driver_error_has_no_names_that_tlang_made(shader, message, shown):
    plan = ArtifactPlan('cs', {ShaderStage.COMP: ''}, {ShaderStage.COMP: 'cs'}, Bindings({}, {}, {}, {}, {}))
    assert shown in str(shader._driver_error(plan, f'm(7) : {message}'))
