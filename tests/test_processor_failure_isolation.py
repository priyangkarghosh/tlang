# -------------------------------------------------------------
# @file          test_processor_failure_isolation.py
# @description   Build isolation for failures before a module reaches the driver: an attribute
#                error raised while a module is processed (ShaderProcessor), a missing include,
#                a duplicate declaration. Each fails only its own module (and the modules that
#                [include] it): strict=False collects it in `failures` and builds the rest;
#                strict=True builds everything and raises once.
# -------------------------------------------------------------

import logging

import pytest

from tlang.errors import TlangAttributeError, TlangBuildError, TlangDependencyError

pytestmark = pytest.mark.gl

GOOD_SRC = """\
layout(std430) buffer GoodBuf { uint good[]; };

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_good() { good[0] = 7u; }
"""

# fails in ShaderProcessor: [numthreads] takes x/y/z, not `w=`
BROKEN_ATTR_SRC = """\
[shader('compute')]
[numthreads(1, 1, 1, w=2)]
void cs_broken() { }
"""

# fails in the driver, like the pre-existing isolation tests
BROKEN_COMPILE_SRC = "[shader('compute')]\n[numthreads(1, 1, 1)]\nvoid cs_bad() {\n    int x = ;\n}\n"

DEPENDENT_SRC = """\
[include(broken_attr)]

layout(std430) buffer DepBuf { uint dep[]; };

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_dep() { dep[0] = 1u; }
"""


def test_strict_false_collects_a_processing_failure_and_builds_the_rest(gl_ctx, build_manager, make_shader_dir, caplog):
    d = make_shader_dir({'good.tlang': GOOD_SRC, 'broken_attr.tlang': BROKEN_ATTR_SRC})
    with caplog.at_level(logging.ERROR, logger='tlang'):
        sm = build_manager(d, strict=False)  # must not raise

    assert set(sm.failures) == {'broken_attr'}
    (err,) = sm.failures['broken_attr']
    assert isinstance(err, TlangAttributeError)
    assert "unknown argument 'w'" in str(err)
    assert any('broken_attr' in r.getMessage() for r in caplog.records)  # logged, not silent

    with pytest.raises(TlangAttributeError): sm['broken_attr']
    with pytest.raises(AttributeError, match="module 'broken_attr' failed to build"):
        sm.broken_attr.anything
    good = sm['good']
    assert good is not None and good.ok

    buf = gl_ctx.buffer(reserve=4)
    kernel = good.kernels['cs_good']
    kernel.bind(GoodBuf=buf)
    kernel.dispatch(1)
    assert int.from_bytes(buf.read(), 'little') == 7
    buf.release()


def test_strict_false_fails_modules_that_include_a_failed_module(build_manager, make_shader_dir):
    d = make_shader_dir({
        'good.tlang': GOOD_SRC, 'broken_attr.tlang': BROKEN_ATTR_SRC, 'dependent.tlang': DEPENDENT_SRC,
    })
    sm = build_manager(d, strict=False)

    assert set(sm.failures) == {'broken_attr', 'dependent'}
    (dep_err,) = sm.failures['dependent']
    assert isinstance(dep_err, TlangDependencyError)
    assert 'broken_attr' in str(dep_err)
    assert sm['good'] is not None


def test_strict_true_reraises_the_sole_cause_not_its_dependents(build_manager, make_shader_dir):
    """One real failure plus a module that fails only because it includes it: the error raised
    is the real one, unchanged -- same as a tree with a single failing module."""
    d = make_shader_dir({
        'good.tlang': GOOD_SRC, 'broken_attr.tlang': BROKEN_ATTR_SRC, 'dependent.tlang': DEPENDENT_SRC,
    })
    with pytest.raises(TlangAttributeError, match="unknown argument 'w'"):
        build_manager(d, strict=True)


def test_strict_true_names_processing_and_driver_failures_together(build_manager, make_shader_dir):
    """A processing failure and a driver failure in another module are both collected and
    named in one error."""
    d = make_shader_dir({
        'good.tlang': GOOD_SRC, 'broken_attr.tlang': BROKEN_ATTR_SRC, 'bad_compile.tlang': BROKEN_COMPILE_SRC,
    })
    with pytest.raises(TlangBuildError) as exc_info:
        build_manager(d, strict=True)
    assert set(exc_info.value.failures) == {'broken_attr', 'bad_compile'}


def test_missing_include_fails_only_its_module(build_manager, make_shader_dir):
    d = make_shader_dir({
        'good.tlang': GOOD_SRC,
        'orphan.tlang': "[include(does_not_exist)]\n" + GOOD_SRC.replace('GoodBuf', 'OrphanBuf').replace('cs_good', 'cs_orphan'),
    })
    sm = build_manager(d, strict=False)
    assert set(sm.failures) == {'orphan'}
    assert isinstance(sm.failures['orphan'][0], TlangDependencyError)
    assert sm['good'] is not None

    with pytest.raises(TlangDependencyError, match='does_not_exist'):
        build_manager(d, strict=True)


def test_strict_true_merge_time_conflicts_are_collected_per_module(build_manager, make_shader_dir):
    """A duplicate declaration (merge-time check) and a processing failure in two different
    modules are both reported."""
    d = make_shader_dir({
        'a.tlang': "const float EPS = 1e-6;\n",
        'b.tlang': "const float EPS = 2e-6;\n",
        'dup.tlang': "[include(a)]\n[include(b)]\n",
        'broken_attr.tlang': BROKEN_ATTR_SRC,
        'good.tlang': GOOD_SRC,
    })
    with pytest.raises(TlangBuildError) as exc_info:
        build_manager(d, strict=True)
    failures = exc_info.value.failures
    assert set(failures) == {'dup', 'broken_attr'}
    assert 'EPS' in str(failures['dup'][0])
