# -------------------------------------------------------------
# @file          test_other_drivers.py
# @description   The GLSL of a tree for drivers that take less than NVIDIA's.
# @license       MIT
# -------------------------------------------------------------

import re
from types import SimpleNamespace

import pytest

from tlang.compiler.plan import BuildOptions
from tlang.compiler.tree import TreePlanner
from tlang.errors import TlangAttributeError
from tlang.shader_stages import ShaderStage

# for a build that never links
NO_GL = SimpleNamespace(info={}, extensions=set())


def _planned(text: str, **options) -> tuple[TreePlanner, dict]:
    planner = TreePlanner(NO_GL, BuildOptions('430 core', **options), {})
    return planner, planner.plan({'main': text})


def _source(text: str, **options) -> str:
    planner, plans = _planned(text, **options)
    assert not planner.failures, planner.failures
    (artifact,) = plans['main'].artifacts
    return artifact.sources[ShaderStage.COMP]


@pytest.mark.parametrize('text', [
    '[compute(1)] void k() {\n    uint n = SUBGROUP_SIZE;\n}\n',
    '#define LANES (2 * SUBGROUP_SIZE)\n[compute(1)] void k() { uint n = LANES; }\n',
])
def test_the_subgroup_size_is_refused_where_there_is_none(text):
    planner, _ = _planned(text)
    (error,) = planner.failures['main']
    assert isinstance(error, TlangAttributeError)
    line = next(n for n, line in enumerate(text.splitlines(), 1) if 'SUBGROUP_SIZE' in line)
    assert str(error).startswith(f'main:{line}: this driver has no subgroups')


@pytest.mark.parametrize('text', [
    '// not SUBGROUP_SIZE\n[compute(1)] void k() { uint n = 1; }\n',
    '#define SUBGROUP_SIZE 32\n[compute(1)] void k() { uint n = SUBGROUP_SIZE; }\n',
    'uint unused() { return SUBGROUP_SIZE; }\n[compute(1)] void k() { uint n = 1; }\n',
])
def test_a_kernel_that_does_not_need_the_subgroup_size_builds_without_one(text):
    assert 'const int SUBGROUP_SIZE' not in _source(text)


def test_no_name_tlang_makes_has_two_underscores_together():
    """GLSL reserves such names, and Mesa warns about each."""
    source = _source('''\
struct Cell { uint n; float w[]; };
[buffer] uint items[];
[buffer] Cell cells;
[list] uvec2 pairs[];
uniform sampler2D field;
[compute(1)] void k() {
    items[0] = cells.n + pairs.count + pairs[0].x;
    field[ivec2(0)] = vec4(1);
    printf("%d\\n", items[0]);
}
''', debug=True)
    assert not re.findall(r'\w*__\w*', source)
