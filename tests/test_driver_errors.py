# -------------------------------------------------------------
# @file          test_driver_errors.py
# @description   The .tlang line a driver's compile error points at.
# @license       MIT
# -------------------------------------------------------------

import pytest

from tlang.compiler.shader import Shader


@pytest.fixture
def shader():
    shader = Shader.__new__(Shader)
    shader._name, shader._entry_lines = 'm', {'k': 12}
    return shader


@pytest.mark.parametrize('message, location', [
    ('a.lib(7) : error C1008: undefined variable "x"', 'a.lib:7'),
    ('"a.lib"(7) : error C1008: undefined variable "x"', 'a.lib:7'),
    ('ERROR: "a.lib":7: undeclared identifier', 'a.lib:7'),
    ('0(7) : error C1008: undefined variable "x"', 'm:7'),
    ('m(3) : warning C7050: "x" might be used before being initialized\nm(9) : error C1008: undefined', 'm:9'),
    ('FUNC_CONFIG(k)(2) : error C0000: syntax error', 'm:12'),
    ('it broke', 'm'),
])
def test_the_line_of_a_driver_error(shader, message, location):
    assert str(shader._parse_error_location(message)) == location
