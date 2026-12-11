# -------------------------------------------------------------
# @file          test_failed_modules.py
# @description   A module that fails after its source was read fails the modules that include it, and no others.
# @license       MIT
# -------------------------------------------------------------

from types import SimpleNamespace

import pytest

from tlang.compiler.shader_manager import ShaderManager
from tlang.errors import TlangAttributeError, TlangDependencyError

# for a build that fails before it links
NO_GL = SimpleNamespace(info={})

FAILS = {
    'function body': "[shader('compute'), numthreads(1)]\nvoid k() { int x = {{ MISSING }}; }\n",
    'module scope': 'const int X = {{ MISSING }};\n',
}


USER = '[include(base)]\n'
TREE = {'a_user.tlang': USER, 'other.tlang': 'const int Y = 1;\n', 'user.tlang': USER}


@pytest.mark.parametrize('kind', FAILS)
def test_only_it_and_its_dependents_fail(make_shader_dir, kind):
    sm = ShaderManager(ctx=NO_GL, version='460 core', dir=str(make_shader_dir(TREE | {'base.tlang': FAILS[kind]})), strict=False)
    assert set(sm.failures) == {'a_user', 'base', 'user'}
    assert 'other' in sm


@pytest.mark.parametrize('kind', FAILS)
def test_its_error_is_the_one_raised(make_shader_dir, kind):
    with pytest.raises(TlangDependencyError, match='MISSING'):
        ShaderManager(ctx=NO_GL, version='460 core', dir=str(make_shader_dir(TREE | {'base.tlang': FAILS[kind]})))


def test_an_interface_error_is_the_one_raised(make_shader_dir):
    base = "[shader('vertex'), uses(Missing)]\nvoid vs() {}\n"
    with pytest.raises(TlangAttributeError, match='Missing'):
        ShaderManager(ctx=NO_GL, version='460 core', dir=str(make_shader_dir(TREE | {'base.tlang': base})))
