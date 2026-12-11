# -------------------------------------------------------------
# @file          test_dependency_resolution.py
# @description   GL-free regression tests for
#                DependencyManager.resolve_dependencies -- transitive
#                include resolution, order-independence, and
#                circular/missing dependency detection.
#
#                ShaderProcessor does not require a GL context (it only
#                does text/regex processing), so these are fully GL-free.
# -------------------------------------------------------------

import pytest

from tlang.compiler.dependency_manager import DependencyManager
from tlang.errors import TlangDependencyError
from tlang.compiler.shader_processor import ShaderProcessor


def _processor(name: str, src: str) -> ShaderProcessor:
    return ShaderProcessor(name, src)


def _register_chain(order):
    """a -> b -> c include chain; only 'c' declares [extend(int64)].
    `order` controls the sequence modules are registered with the
    DependencyManager, independent of the dependency structure itself."""
    procs = {
        'a': _processor('a', "[include(b)]\n"),
        'b': _processor('b', "[include(c)]\n"),
        'c': _processor('c', "[extend(int64)]\n"),
    }
    dm = DependencyManager({})
    for name in order:
        dm.register(procs[name])
    return dm, procs


@pytest.mark.parametrize('order', [['a', 'b', 'c'], ['c', 'b', 'a'], ['b', 'a', 'c']])
def test_transitive_extension_propagation_is_order_independent(order):
    """Regression: extension propagation used to depend on filesystem glob
    discovery order. With an a -> b -> c include chain where only 'c'
    declares [extend('int64')], 'a' must end up seeing that extension
    regardless of the order modules were registered in."""
    dm, procs = _register_chain(order)

    deps = dm.resolve_dependencies('a')
    assert deps == ['c', 'b', 'a'], f"expected dependency-first topological order, got {deps}"

    # mirror ShaderManager's own transitive extension-propagation loop
    for dep in dm.resolve_dependencies('a'):
        if dep != 'a':
            procs['a'].ext.update(procs[dep].ext)

    assert procs['c'].ext, "sanity: 'c' should have picked up the int64 extension group"
    assert procs['a'].ext == procs['c'].ext, (
        f"'a' did not transitively see c's extension in order {order}: {procs['a'].ext}"
    )


def test_circular_include_raises():
    procs = {
        'a': _processor('a', "[include(b)]\n"),
        'b': _processor('b', "[include(a)]\n"),
    }
    dm = DependencyManager({})
    for p in procs.values():
        dm.register(p)

    with pytest.raises(TlangDependencyError, match=r'^a:1: Circular \[include\]: a -> b -> a$'):
        dm.resolve_dependencies('a')


def test_missing_include_raises():
    proc = _processor('a', "[include(does_not_exist)]\n")
    dm = DependencyManager({})
    dm.register(proc)

    with pytest.raises(TlangDependencyError):
        dm.resolve_dependencies('a')


def test_resolve_dependencies_is_memoized():
    dm, _procs = _register_chain(['a', 'b', 'c'])
    first = dm.resolve_dependencies('a')
    second = dm.resolve_dependencies('a')
    assert first == second
    assert first is second  # memoized result object, not just equal


_ORDER_SCRIPT = '''\
import sys
from tlang.compiler.dependency_manager import DependencyManager
from tlang.compiler.shader_processor import ShaderProcessor

dm = DependencyManager({})
leaves = ['m%d' % i for i in range(12)]
for name in leaves:
    dm.register(ShaderProcessor(name, ''))
dm.register(ShaderProcessor('root', ''.join('[include(%s)]' % n + chr(10) for n in leaves)))
print(','.join(dm.resolve_dependencies('root')))
'''


def test_include_order_does_not_depend_on_the_hash_seed(tmp_path):
    """Sibling includes resolve in name order, so the generated text -- and so the driver's
    own shader cache key -- is identical in every process."""
    import os
    import subprocess
    import sys

    script = tmp_path / 'order.py'
    script.write_text(_ORDER_SCRIPT, encoding='utf-8')
    outputs = set()
    for seed in ('1', '2', '3', '4'):
        env = {**os.environ, 'PYTHONHASHSEED': seed}
        result = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, check=True)
        outputs.add(result.stdout.strip())
    assert len(outputs) == 1
    assert outputs.pop() == ','.join(sorted('m%d' % i for i in range(12))) + ',root'


@pytest.mark.parametrize('text', ['{{ MISSING }}', '{{ MISSING;'])
def test_a_module_scope_template_error_names_its_line(text):
    src = f'// one\nfloat f() {{\n    return 1.0;\n}}\nconst int X = {text};\n'
    dm = DependencyManager({})
    dm.register(_processor('base', src))
    dm.register(_processor('user', '[include(base)]\n'))
    with pytest.raises(TlangDependencyError) as caught:
        dm.build('user')
    assert str(caught.value.location) == 'base:5'


@pytest.mark.parametrize('text', ['1 / 0', 'N()'])
def test_a_template_that_fails_is_an_error_at_its_line(text):
    dm = DependencyManager({'N': 1})
    dm.register(_processor('base', f'// one\nconst int X = {{{{ {text} }}}};\n'))
    with pytest.raises(TlangDependencyError, match="^base:2: Template error in 'base': "):
        dm.build('base')


@pytest.mark.parametrize('name', ['fx.blur.tlang', 'fx/blur'])
def test_an_include_written_as_a_path_is_told_the_module(name):
    dm = DependencyManager({})
    dm.register(_processor('fx.blur', ''))
    dm.register(_processor('user', f'[include({name})]\n'))
    with pytest.raises(TlangDependencyError, match="Did you mean 'fx.blur'?"):
        dm.build('user')


def test_a_missing_include_names_its_line_and_the_module_it_may_mean():
    dm = DependencyManager({})
    dm.register(_processor('utils', ''))
    dm.register(_processor('user', '// one\n[include(utlis)]\n'))
    with pytest.raises(TlangDependencyError, match="user:2: Missing dependency: 'utlis'. Did you mean 'utils'?"):
        dm.build('user')
