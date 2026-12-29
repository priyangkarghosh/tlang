# -------------------------------------------------------------
# @file          test_other_drivers.py
# @description   The GLSL of a tree for drivers that take less than NVIDIA's.
# @license       MIT
# -------------------------------------------------------------

import re
from types import SimpleNamespace

import pytest
from OpenGL import GL

import tlang
from tlang.compiler.plan import BuildOptions
from tlang.compiler.tree import TreePlanner
from tlang.errors import TlangAttributeError, TlangError
from tlang.runtime import graph_passes
from tlang.runtime.buffer_layout import BufferLayout, _Variable
from tlang.runtime.resource_kinds import UNIFORM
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


# what Mesa answers where NVIDIA says otherwise

@pytest.fixture(params=['unused', 'missing'])
def unused_arrays(monkeypatch, request):
    """The driver says that nothing uses an unsized array, or doesn't list it."""
    ask = graph_passes.program_resources

    def answer(program, interface, *props, **kwargs):
        def says(prop, value): return 0 if prop in graph_passes._REFERENCED else value
        return [(name, *map(says, props, values)) if name.endswith('[0]') else (name, *values)
                for name, *values in ask(program, interface, *props, **kwargs)
                if request.param == 'unused' or not name.endswith('[0]')]

    monkeypatch.setattr(graph_passes, 'program_resources', answer)
    monkeypatch.setattr(graph_passes, '_exact', {})
    return request.param


@pytest.mark.gl
def test_a_graph_orders_passes_whose_buffers_the_driver_calls_unused(
    unused_arrays, build_manager, make_shader_dir,
):
    shaders = build_manager(make_shader_dir({'m.tlang': '''
[buffer] uint src[];
[buffer] uint dst[];
[compute(1)] void fill() { src[gl_GlobalInvocationID.x] = 7u; }
[compute(1)] void copy() { dst[gl_GlobalInvocationID.x] = src[gl_GlobalInvocationID.x]; }
[compute(1)] void peek() { dst[gl_GlobalInvocationID.x + 4u] = src[gl_GlobalInvocationID.x]; }
'''}))
    graph, src = tlang.Graph(), tlang.Buffer(16)
    graph.dispatch(shaders.fill, 4, src=src)
    graph.dispatch(shaders.copy, 4, src=src, dst=tlang.Buffer(16))
    graph.dispatch(shaders.peek, 4, src=src, dst=tlang.Buffer(32))
    fill, reads = str(graph).splitlines()[:2]
    assert 'fill' in fill and 'copy' not in fill and 'peek' not in fill
    assert 'copy' in reads
    if unused_arrays == 'unused': assert 'peek' in reads  # reads still overlap


@pytest.mark.gl
def test_the_driver_reports_what_is_used_or_is_not_trusted(gl_ctx):
    said = graph_passes._probe(gl_ctx)
    used = {(name, offset) for name, offset, *stages in said if any(stages)}
    assert graph_passes._reports_all(gl_ctx) == (graph_passes._PROBE_USES <= used)
    if 'NVIDIA' in gl_ctx.info['GL_VENDOR']: assert graph_passes._reports_all(gl_ctx), said


@pytest.mark.gl
def test_a_driver_that_refuses_the_probe_is_not_trusted(gl_ctx, monkeypatch):
    monkeypatch.setattr(graph_passes, '_exact', {})
    monkeypatch.setattr(graph_passes, '_PROBE', '#version 450\nnothing')
    assert not graph_passes._reports_all(gl_ctx)


@pytest.mark.gl
def test_only_a_uniform_declared_as_an_array_is_one(monkeypatch, build_manager, make_shader_dir):
    monkeypatch.setattr(GL, 'glGetUniformLocation', lambda *_: 0)
    monkeypatch.setattr('tlang.runtime.resource_kinds.glGetUniformLocation', lambda *_: 0, raising=False)
    kernel = build_manager(make_shader_dir({'m.tlang': '''
struct Light { vec2 at; float power[1]; };
uniform float gain, one[1], many[3];
uniform Light light;
[buffer] float xs[];
[compute(1)] void k() { xs[0] = gain + one[0] + many[2] + light.at.x + light.power[0]; }
'''})).m.k
    assert {n: t for n, (kind, t) in kernel.resource_declarations.items() if kind == UNIFORM} == {
        'gain': 'float', 'one': 'float[1]', 'many': 'float[3]', 'light.at': 'vec2',
        'light.power': 'float[1]'}


@pytest.mark.parametrize('listed', [(1, 2), (0, 2)])
def test_a_layout_of_which_the_driver_lists_a_part_has_no_dtype(listed):
    variables = [_Variable(('cells', 0, 'inner', i, 'x'), int(GL.GL_FLOAT), 4 * i, 1, 0, 0, 0, 1, 12)
                 for i in listed]
    with pytest.raises(TlangError, match=r'lists only elements .* shaders\.struct'):
        BufferLayout('cells', 12, variables).dtype
