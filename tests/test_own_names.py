# -------------------------------------------------------------
# @file          test_own_names.py
# @description   Names of a shader that tlang has for its own in Python.
# -------------------------------------------------------------

import copy
import struct

import pytest

from tlang.errors import TlangError

pytestmark = pytest.mark.gl

KERNEL = '[buffer] int got[];\n[compute(1)] void %s() { got[0] = 7; }\n'
DRAW = '''
%s
[vertex] void vs() { gl_Position = vec4(0); gl_PointSize = 1.0; }
layout(location = 0) out vec4 colour;
[fragment] void fs() { colour = vec4(%s); }
[program(%s, vertex=vs, fragment=fs)]
'''


@pytest.fixture
def build(build_manager, make_shader_dir):
    return lambda files, **options: build_manager(make_shader_dir(files), **options)


@pytest.mark.parametrize('path, says', [
    ('layout.tlang', "shaders.layout is tlang's own. Rename the file 'layout'"),
    ('stdout.tlang', "shaders.stdout is tlang's own. Rename the file 'stdout'"),
    ('cache_status.tlang', "shaders.cache_status is tlang's own"),
    ('struct/grid.tlang', "shaders.struct is tlang's own. Rename the folder 'struct'"),
    ('fx/bind.tlang', "shaders.fx.bind is tlang's own. Rename the file 'bind'"),
])
def test_a_module_that_a_name_of_tlangs_hides_is_refused(build, path, says):
    with pytest.raises(TlangError) as raised: build({path: KERNEL % 'k'})
    assert says in str(raised.value)


@pytest.mark.parametrize('name', ['bind', 'enum', 'kernels', 'packer'])
def test_a_kernel_that_a_name_of_tlangs_hides_is_refused(build, name):
    with pytest.raises(TlangError) as raised: build({'m.tlang': KERNEL % name})
    assert f"m:2: kernel '{name}' can't be reached, as shaders.m.{name} is tlang's own" in str(raised.value)


def test_a_program_that_a_name_of_tlangs_hides_is_refused(build):
    with pytest.raises(TlangError, match="program 'struct' can't be reached"):
        build({'m.tlang': DRAW % ('', '1.0', 'struct')})


def test_a_name_that_only_the_manager_has_is_warned_of_and_works_from_its_module(build, caplog, gl_ctx):
    shaders, got = build({'m.tlang': KERNEL % 'failures', 'fx/stdout.tlang': KERNEL % 'k'}), gl_ctx.buffer(reserve=4)
    assert "shaders.failures is tlang's own, so get kernel 'failures' with shaders.m.failures" in caplog.text
    shaders.m.failures.dispatch(got=got)
    assert struct.unpack('i', got.read()) == (7,)
    assert shaders.fx.stdout.k is shaders['fx.stdout'].kernels['k']


def test_what_is_hidden_is_reached_through_its_module_if_not_strict(build, caplog, gl_ctx):
    shaders, got = build({'layout.tlang': KERNEL % 'bind'}, strict=False), gl_ctx.buffer(reserve=4)
    assert "Rename the file 'layout'" in caplog.text and "kernel 'bind'" in caplog.text
    group = shaders['layout'].group
    group.bind(got=got)
    group.kernels['bind'].dispatch()
    assert struct.unpack('i', got.read()) == (7,)
    assert group.layout('got').size(3) == 12


def test_the_group_of_a_module_has_what_is_under_it(build):
    shaders = build({'fx.tlang': KERNEL % 'own', 'fx/blur.tlang': KERNEL % 'deep',
                     'pick.tlang': '[extern(precompile=[1, 2])] int mode;\n' + KERNEL % 'k'})
    assert shaders['fx'].group.blur.deep is shaders.fx.blur.deep
    assert shaders['fx'].group is shaders['fx'].group
    assert shaders['pick'].group[2].k is shaders.pick[2].k


def test_a_name_that_starts_with_an_underscore_says_how_to_reach_it(build):
    shaders = build({'_util.tlang': KERNEL % 'k', 'fx/_deep.tlang': KERNEL % '_go', '_folder/m.tlang': KERNEL % 'j'})
    for ask, says in (
        (lambda: shaders._util, r"get it with shaders\['_util'\]\.group"),
        (lambda: shaders.fx._deep, r"get it with shaders\['fx\._deep'\]\.group"),
        (lambda: shaders['fx._deep'].group._go, r"get it with shaders\['fx\._deep'\]\.artifacts\['_go'\]"),
        (lambda: shaders._folder, 'rename the folder'),
        (lambda: shaders._nothing, '^_nothing$'),
    ):
        with pytest.raises(AttributeError, match=says): ask()
    assert shaders['_util'].group.k and shaders['fx._deep'].artifacts['_go']


def test_python_may_still_ask_a_group_for_its_own_names(build):
    group = build({'m.tlang': KERNEL % 'k'}).m
    assert not hasattr(group, '__array__') and copy.copy(group).k is group.k


@pytest.mark.parametrize('source, says', [
    ('uniform int barrier;\n[buffer] int got[];\n[compute(1)] void k() { got[0] = barrier; }',
     "'barrier' of m:k is also an argument of dispatch(), dispatch_for() and dispatch_indirect(), "
     "so set it with bind(barrier=...)"),
    (DRAW % ('uniform float clear;', 'clear', 'draw'), "'clear' of m:draw is also an argument of rasterize()"),
    (DRAW % ('uniform int first;', 'first', 'draw'), "'first' of m:draw is also an argument of render()"),
])
def test_a_uniform_with_the_name_of_an_argument_is_warned_of(build, caplog, source, says):
    build({'m.tlang': source})
    assert says in caplog.text


@pytest.mark.parametrize('name', ['clear', 'to', 'x', 'vertices'])
def test_a_kernels_uniform_with_the_name_of_a_draws_argument_isnt(build, caplog, name):
    build({'m.tlang': f'uniform int {name};\n[buffer] int got[];\n[compute(1)] void k() {{ got[0] = {name}; }}'})
    assert 'argument' not in caplog.text
