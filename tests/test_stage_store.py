# -------------------------------------------------------------
# @file          test_stage_store.py
# @description   A build that takes stages from the cache is the same as one that makes them all.
# -------------------------------------------------------------

import os
import random
from pathlib import Path

import pytest

from tlang import ShaderManager
from tlang.compiler import plan
from tlang.compiler.build_cache import BuildCache
from tlang.compiler.entry_store import Stage, StageStore
from tlang.errors import TlangError

MADE = Stage('void main() {}\n', 'vec4 f();\n', {'tlang_img_a': '_a'},
             ({'Data': {'data': True, 'n': False}}, ['tlang_img_a']))


@pytest.fixture
def reduced(monkeypatch):
    """The modules whose stages are made."""
    seen: list[str] = []
    real = plan._reduced
    monkeypatch.setattr(plan, '_reduced', lambda src, module, *rest: (
        seen.append(module), real(src, module, *rest))[1])
    return seen


def build(ctx, d, **kwargs) -> ShaderManager:
    BuildCache.clear_memo()  # as another process would find it
    return ShaderManager(ctx=ctx, version='450 core', dir=str(d), keep_sources=True, **kwargs)


def sources(sm) -> dict:
    bindings = lambda shader: {name: kernel.bindings for name, kernel in shader.kernels.items()}
    return {name: (sm[name].sources, bindings(sm[name])) for name in sm}


def test_a_stage_is_made_once(tmp_path):
    store, calls = StageStore(tmp_path, []), []
    make = lambda: (calls.append(1), MADE)[1]
    assert store.reduced('k', make) == MADE
    store.save()
    assert StageStore(tmp_path, []).reduced('k', make) == MADE and len(calls) == 1
    assert store.reduced('j', make) == MADE and len(calls) == 2


def test_a_stage_that_warns_or_fails_is_made_again(tmp_path):
    warnings: list[str] = []
    store = StageStore(tmp_path, warnings)
    store.reduced('warns', lambda: (warnings.append('w'), MADE)[1])

    def fails(): raise TlangError('no')
    with pytest.raises(TlangError): store.reduced('fails', fails)
    store.save()
    assert not list(tmp_path.iterdir())


MATHS = 'float scaled(float x) {{ return x * {}; }}\n'
KERNEL = '''[include(maths)]
[buffer] float data[];
uniform sampler2D _a;
uniform sampler2D _unused;
[compute(1)] void {name}() {{ _a[ivec2(0)] = scaled({value}.0); data[0] = {value}.0; }}
'''


@pytest.mark.gl
def test_an_edit_makes_only_the_stages_it_changed(gl_ctx, make_shader_dir, reduced):
    files = {f'{name}.tlang': KERNEL.format(name=name, value=i) for i, name in enumerate('abc')}
    d = make_shader_dir({'maths.tlang': MATHS.format('2.0'), **files})
    build(gl_ctx, d)
    assert sorted(reduced) == ['a', 'b', 'c']
    reduced.clear()

    (Path(d) / 'b.tlang').write_text(KERNEL.format(name='b', value=7))
    build(gl_ctx, d)
    assert reduced == ['b']
    reduced.clear()

    (Path(d) / 'maths.tlang').write_text(MATHS.format('3.0'))
    build(gl_ctx, d)
    assert sorted(reduced) == ['a', 'b', 'c']


@pytest.mark.gl
@pytest.mark.parametrize('seed', range(4))
def test_edits_build_as_without_the_cache(gl_ctx, make_shader_dir, seed):
    rng = random.Random(seed)
    d = Path(make_shader_dir({'maths.tlang': MATHS.format('2.0')}))
    for _ in range(6):
        name = rng.choice('abcd')
        if rng.random() < 0.3: (d / 'maths.tlang').write_text(MATHS.format(f'{rng.randrange(3)}.0'))
        else: (d / f'{name}.tlang').write_text(KERNEL.format(name=name, value=rng.randrange(3)))
        assert sources(build(gl_ctx, d)) == sources(build(gl_ctx, d, cache=False))


@pytest.mark.gl
def test_printf_still_prints_from_a_kept_stage(gl_ctx, make_shader_dir):
    text = '[compute(1)] void {0}() {{ printf("{0} %d\\n", {1}); }}\n'
    d = Path(make_shader_dir({'b.tlang': text.format('b', 1)}))
    build(gl_ctx, d, debug=True)
    # a's formats come first, so b's have other numbers
    (d / 'a.tlang').write_text(text.format('a', 2))
    sm = build(gl_ctx, d, debug=True)
    for name in 'ba': sm[name].kernels[name].dispatch()
    assert sm.stdout.drain() == ['b:1  b 1', 'a:1  a 2']


@pytest.mark.gl
def test_without_the_cache_no_stage_is_kept(gl_ctx, make_shader_dir):
    build(gl_ctx, make_shader_dir({'maths.tlang': MATHS.format('2.0')}), cache=False)
    assert not list(Path(os.environ['TLANG_CACHE_DIR']).iterdir())
