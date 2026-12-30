# -------------------------------------------------------------
# @file          test_abstract.py
# @description   `[abstract] vec4 shown(vec4 before);`: a function that the files which include its
#                declaration define, its errors, and stages and kernels that call it.
# -------------------------------------------------------------

import struct
from types import SimpleNamespace

import pytest
import tlang

from tlang.compiler.plan import BuildOptions, ShaderPlan
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.compiler.tree import TreePlanner
from tlang.errors import TlangError
from tlang.shader_stages import ShaderStage

# for a build that fails before it links
NO_GL = SimpleNamespace(info={}, extensions=set())

EFFECT = """\
[abstract] vec4 shown(vec4 before);

vec4 finish(vec4 colour) { return shown(colour) * 0.5; }

[vertex]
void box() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }

[fragment] [glsl(out vec4 light;)]
void paint() { light = shown(vec4(0.25)); }

[fragment] [glsl(out vec4 light;)]
void paintFinished() { light = finish(vec4(0.25)); }
"""

PROGRAM = "[program('surface', vertex='box', fragment='paint')]\n"

DUST = "[include(effect)]\nuniform float amount = 0.5;\n" + PROGRAM + """\
vec4 dim(vec4 colour) { return colour * amount; }
vec4 shown(vec4 before) { return dim(before); }
"""

SNOW = "[include(effect)]\n" + PROGRAM + "vec4 shown(vec4 before) { return before + 0.5; }\n"

KERNEL = """
[buffer] vec4 results[];
[compute(1)]
void run() { results[0] = finish(vec4(0.25)); }
"""


def _planned(**sources: str) -> tuple[TreePlanner, dict[str, ShaderPlan]]:
    planner = TreePlanner(NO_GL, BuildOptions(version='450 core', keep_sources=True), {})
    return planner, planner.plan(sources)


def _artifact(module: str, name: str, stage: ShaderStage = ShaderStage.FRAG, **sources: str) -> str:
    planner, plans = _planned(**sources)
    assert not planner.failures, planner.failures
    return next(a for a in plans[module].artifacts if a.name == name).sources[stage]


def _error(module: str, **sources: str) -> str:
    planner, _ = _planned(**sources)
    assert list(planner.failures) == [module]
    (error,) = planner.failures[module]
    return str(error)


def test_each_file_gets_its_own_definition():
    sources = {'effect': EFFECT, 'dust': DUST, 'snow': SNOW}
    dust, snow = _artifact('dust', 'surface', **sources), _artifact('snow', 'surface', **sources)
    assert 'return dim(before)' in dust and 'uniform float amount' in dust and '+ 0.5' not in dust
    assert 'return before + 0.5' in snow and 'dim(' not in snow


def test_a_helper_calls_the_definition_that_comes_after_it():
    dust = DUST.replace("'paint'", "'paintFinished'")
    source = _artifact('dust', 'surface', effect=EFFECT, dust=dust)
    declared, called, defined = (source.index(text) for text in (
        'vec4 shown(vec4 before);', 'return shown(colour)', 'vec4 shown(vec4 before) {'))
    assert declared < called < defined


def test_a_kernel_reaches_the_definition_by_a_helper():
    source = _artifact('dust', 'run', ShaderStage.COMP, effect=EFFECT, dust=DUST + KERNEL)
    assert 'return dim(before)' in source


def test_the_definition_may_be_levels_below_or_beside():
    above = '[include(effect)]\nvec4 twice(vec4 v) { return shown(shown(v)); }\n'
    below = DUST.replace('effect', 'middle')
    source = _artifact('dust', 'surface', effect=EFFECT, middle=above, dust=below)
    assert 'return dim(before)' in source

    # by a file that `effect` knows nothing of
    looks = 'vec4 shown(vec4 before) { return before.bgra; }\n'
    beside = '[include(effect, looks)]\n' + PROGRAM
    assert 'before.bgra' in _artifact('dust', 'surface', effect=EFFECT, looks=looks, dust=beside)


def test_a_file_that_includes_one_with_a_definition_uses_or_replaces_it():
    scene = '[include(dust)]\n' + PROGRAM
    sources = {'effect': EFFECT, 'dust': DUST}
    assert 'return dim(before)' in _artifact('scene', 'surface', scene=scene, **sources)
    own = scene + 'vec4 shown(vec4 before) { return before.bgra; }\n'
    source = _artifact('scene', 'surface', scene=own, **sources)
    assert 'before.bgra' in source and 'dim(before)' not in source


def test_a_stage_keeps_the_definition_of_its_own_file():
    stage = '[fragment] [glsl(out vec4 light;)]\nvoid dusty() { light = finish(vec4(1.0)); }\n'
    scene = '[include(dust, snow)]\n' + PROGRAM.replace('paint', 'dusty')
    source = _artifact('scene', 'surface', effect=EFFECT, dust=DUST + stage, snow=SNOW, scene=scene)
    assert 'return dim(before)' in source and '+ 0.5' not in source


def test_two_included_definitions_are_ambiguous():
    scene = '[include(dust, snow)]\n' + PROGRAM
    error = _error('scene', effect=EFFECT, dust=DUST, snow=SNOW, scene=scene)
    assert "'shown(vec4)' is defined twice: at dust:5 and at snow:3" in error


def test_overloads_are_told_apart():
    more = '[abstract] vec4 shown(vec3 before);\nvec4 shown(vec2 before) { return vec4(1.0); }\n'
    calls = 'shown(vec4(0.25)) + shown(vec3(1.0)) + shown(vec2(1.0))'
    effect = EFFECT.replace('shown(vec4(0.25))', calls) + more
    dust = DUST + 'vec4 shown(vec3 before) { return before.rgbr; }\n'
    source = _artifact('dust', 'surface', effect=effect, dust=dust)
    assert 'dim(before)' in source and 'before.rgbr' in source and 'vec4(1.0); }' in source


def test_an_enum_may_be_a_parameter():
    effect = EFFECT.replace('shown(vec4 before)', 'shown(Look look)')
    effect = effect.replace('shown(colour)', 'shown(Look.DIM)')
    effect = effect.replace('shown(vec4(0.25))', 'shown(Look.BRIGHT)')
    effect = 'enum Look { DIM, BRIGHT };\n' + effect
    dust = DUST.replace('shown(vec4 before)', 'shown(Look look)')
    dust = dust.replace('dim(before)', 'vec4(look)')
    source = _artifact('dust', 'surface', effect=effect, dust=dust)
    assert 'vec4 shown(int look);' in source and 'vec4 shown(int look) {' in source


@pytest.mark.parametrize('declaration', [
    '[abstract]\n// what it shows\nvec4 shown(\n    vec4 before\n);',
    '[abstract] vec4 shown(vec4 /* its colour, before */ before) ;  // a comment',
])
def test_a_declaration_may_be_laid_out_as_any(declaration):
    effect = EFFECT.replace('[abstract] vec4 shown(vec4 before);', declaration)
    source = _artifact('dust', 'surface', effect=effect, dust=DUST)
    assert 'return dim(before)' in source and '[abstract]' not in source
    # the lines after it keep their numbers
    line = effect[:effect.index('void paint()')].count('\n') + 1
    assert f'#line {line} "effect"' in source


def test_a_file_builds_alone_until_it_needs_the_definition():
    planner, plans = _planned(effect=EFFECT, middle='[include(effect)]\n')
    assert not planner.failures and not plans['effect'].artifacts

    assert _error('effect', effect=EFFECT + PROGRAM) == (
        "effect:1: 'paint' needs 'shown', which is [abstract]. Move its [program(...)] or kernel "
        "to a file that includes 'effect' and defines 'shown'")
    assert "'run' needs 'shown', which is [abstract]" in _error('effect', effect=EFFECT + KERNEL)


def test_a_missing_definition_is_an_error():
    dust = DUST.replace('vec4 shown(', 'vec4 show(')
    assert _error('dust', effect=EFFECT, dust=dust) == (
        "dust: 'dust' includes 'effect' but doesn't define 'shown', which 'paint' needs. Add "
        "'vec4 shown(vec4 before) { ... }', as effect:1 declares it")


@pytest.mark.parametrize('header', [
    'vec4 shown(vec3 before)', 'vec4 shown()',
    'vec3 shown(vec4 before)', 'vec4 shown(inout vec4 before)',
])
def test_a_definition_of_another_kind_is_an_error(header):
    dust = DUST.replace('vec4 shown(vec4 before)', header)
    assert _error('dust', effect=EFFECT, dust=dust) == (
        f"dust:5: '{header}' isn't the 'vec4 shown(vec4 before)' that effect:1 declares as "
        f"[abstract]. Give it that return type and those parameters")


@pytest.mark.parametrize('source, message', [
    ('[abstract] vec4 shown() { return a; }\n', r"no body.*found 'vec4 shown\(\) \{ return a; \}'"),
    ('[abstract]\nvec4 shown()\n{\n    return a;\n}\n', r"no body.*found 'vec4 shown\(\)'"),
    ('[abstract] uniform vec4 shown;\n', "no body.*found 'uniform vec4 shown;'"),
    ('[abstract]\n', 'found .<end of file>'),
    ('[fragment] [abstract] vec4 shown();\n', r"\[fragment\] goes on a function's definition"),
    ('[abstract] vec4 shown();\nvec4 shown() { return a; }\n', 'defined in this file too, at m:3'),
])
def test_a_wrong_declaration_is_an_error_at_its_line(source, message):
    with pytest.raises(TlangError, match=message) as caught:
        ShaderProcessor('m', '\n' + source)
    assert str(caught.value).startswith('m:2: ')


@pytest.mark.gl
def test_programs_draw_what_their_files_define(gl_ctx, build_manager, make_shader_dir):
    finished = PROGRAM.replace('surface', 'finished').replace("'paint'", "'paintFinished'")
    files = {'effect.tlang': EFFECT, 'dust.tlang': DUST + finished, 'snow.tlang': SNOW + finished}
    shaders = build_manager(make_shader_dir(files))
    target = tlang.Texture((4, 4), 'rgba32f')
    for module, program, expected in (
        ('dust', 'surface', 0.125), ('dust', 'finished', 0.0625),
        ('snow', 'surface', 0.75), ('snow', 'finished', 0.375),
    ):
        shaders[module].pipelines[program].rasterize(3, to=target, clear=True)
        assert struct.unpack('64f', target.read()) == (expected,) * 64
    shaders.dust.surface.rasterize(3, to=target, amount=2.0)
    assert struct.unpack('64f', target.read()) == (0.5,) * 64
    target.release()


@pytest.mark.gl
def test_kernels_use_the_buffers_of_the_definition(gl_ctx, build_manager, make_shader_dir):
    shown = '[buffer] vec4 lamps[];\nvec4 shown(vec4 before) { return before * lamps[1]; }\n'
    files = {'effect.tlang': EFFECT, 'lit.tlang': '[include(effect)]\n' + shown + KERNEL}
    shaders = build_manager(make_shader_dir(files))
    lamps, results = gl_ctx.buffer(struct.pack('8f', *range(8))), gl_ctx.buffer(reserve=16)
    shaders.lit.run.dispatch(1, lamps=lamps, results=results)
    assert struct.unpack('4f', results.read()) == tuple(v * 0.25 * 0.5 for v in range(4, 8))
    lamps.release()
    results.release()
