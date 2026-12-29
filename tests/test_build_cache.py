# -------------------------------------------------------------
# @file          test_build_cache.py
# @description   The ShaderManager build cache: an in-process memo and an on-disk store of the
#                front end's output. A hit must be indistinguishable from a fresh build except
#                that it links new GL objects; every input must invalidate.
# -------------------------------------------------------------

import logging
import os
import pickle
import struct
import sys
from enum import Enum
from pathlib import Path

import pytest

from tlang.compiler import build_cache
from tlang.compiler.build_cache import BuildCache
from tlang.compiler.binding_registry import Bindings
from tlang.compiler.plan import ArtifactPlan, ShaderPlan
from tlang.shader_stages import ShaderStage

LIB_SRC = '''\
uint scale(uint x) {
    return x * {{ FACTOR }}u;
}
'''

MAIN_SRC = '''\
[include(lib)]

[extern] int OFFSET;

layout(std430) buffer Out { uint out_vals[]; };
[buffer] uint inVals[];

uniform uint bias;

[compute(4)]
void cs_main() {
    uint gid = gl_GlobalInvocationID.x;
    out_vals[gid] = scale(inVals[gid]) + uint(OFFSET) + bias;
}

[compute(1)]
void cs_other() {
    out_vals[0] = 7u;
}
'''

AXIS_SRC = '''\
layout(std430) buffer AxisOut { uint axis_vals[]; };

[extern(precompile=[false, true])] bool flag;

[compute(1)]
void cs_axis() {
    axis_vals[0] = flag ? 11u : 22u;
}
'''

GFX_SRC = '''\
layout(std430) buffer FragData { uint frag_vals[]; };

[program('gfx', vertex='vs_m', fragment='fs_m')]

[vertex]
void vs_m() {
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}

[fragment]
[glsl(
    out vec4 fragColor;
)]
void fs_m() {
    fragColor = vec4(float(frag_vals[0]));
}

[fragment]
[glsl(
    out vec4 fragColor;
)]
void fs_orphan() {
    fragColor = vec4(1.0);
}
'''

FILES = {'lib.tlang': LIB_SRC, 'main.tlang': MAIN_SRC, 'axis.tlang': AXIS_SRC, 'gfx.tlang': GFX_SRC}
CONSTANTS = {'FACTOR': 3, 'OFFSET': 5, 'EXTRA': 1}


def _build(gl_ctx, d, constants=None, **kwargs):
    from tlang import ShaderManager

    kwargs.setdefault('keep_sources', True)
    return ShaderManager(
        ctx=gl_ctx, version='450 core', dir=str(d),
        constants=dict(CONSTANTS if constants is None else constants), **kwargs,
    )


def _snapshot(sm):
    """Everything a caller can observe about a built tree, minus GL object identity."""
    out = {}
    for name, shader in sorted(sm._shaders.items()):
        entry = {
            'ok': shader.ok,
            'sources': dict(shader.sources),
            'interfaces': dict(shader.interfaces),
            'externs': {k: (e.value, e.literal, e.precompile) for k, e in shader.externs.items()},
            'kernels': {
                k: (dict(v.bindings), v.local_size, v.default_barrier_bits, dict(v.texture_units), dict(v.image_units), dict(v.atomic_counters), dict(v.uniform_blocks)) for k, v in shader.kernels.items()
            },
            'pipelines': {k: (dict(v.bindings), dict(v.stages)) for k, v in shader.pipelines.items()},
            'variants': {
                key: {k: (dict(v.bindings), dict(var.sources)) for k, v in var.kernels.items()}
                for key, var in shader._variants.items()
            },
        }
        out[name] = entry
    return out


def _run_main(gl_ctx, sm):
    kernel = sm['main'].kernels['cs_main']
    inp = gl_ctx.buffer(struct.pack('4I', 1, 2, 3, 4))
    out = gl_ctx.buffer(reserve=16)
    kernel.bind(bias=100)
    kernel.bind(Out=out, inVals=inp)
    kernel.dispatch_for(4)
    gl_ctx.finish()
    return struct.unpack('4I', out.read())


def _run_axis(gl_ctx, sm, flag):
    kernel = sm.axis[flag].cs_axis
    out = gl_ctx.buffer(reserve=4)
    kernel.bind(AxisOut=out)
    kernel.dispatch(1)
    gl_ctx.finish()
    return struct.unpack('I', out.read())[0]


def _glos(sm):
    return {
        (name, k): v.glo for name, s in sm._shaders.items() for k, v in s.kernels.items()
    }


@pytest.mark.gl
def test_memo_hit_matches_fresh_build_and_links_new_programs(gl_ctx, make_shader_dir):
    d = make_shader_dir(FILES)
    fresh = _build(gl_ctx, d)
    assert fresh.cache_status == 'miss'
    hit = _build(gl_ctx, d)
    assert hit.cache_status == 'memo'

    assert _snapshot(hit) == _snapshot(fresh)
    assert set(_glos(hit).values()).isdisjoint(_glos(fresh).values())
    assert _run_main(gl_ctx, hit) == _run_main(gl_ctx, fresh) == (103 + 5, 106 + 5, 109 + 5, 112 + 5)
    assert [_run_axis(gl_ctx, hit, f) for f in (False, True)] == [22, 11]


@pytest.mark.gl
def test_disk_hit_matches_fresh_build(gl_ctx, make_shader_dir):
    d = make_shader_dir(FILES)
    fresh = _build(gl_ctx, d)
    BuildCache.clear_memo()
    hit = _build(gl_ctx, d)
    assert hit.cache_status == 'disk'
    assert _snapshot(hit) == _snapshot(fresh)
    assert _run_main(gl_ctx, hit) == _run_main(gl_ctx, fresh)


@pytest.mark.gl
def test_uniform_state_is_not_shared_between_managers(gl_ctx, make_shader_dir):
    d = make_shader_dir(FILES)
    a = _build(gl_ctx, d)
    b = _build(gl_ctx, d)
    assert b.cache_status == 'memo'
    ka = a['main'].kernels['cs_main']
    kb = b['main'].kernels['cs_main']
    ka.bind(bias=100)
    kb.bind(bias=1)
    assert ka._mglo['bias'].value == 100
    assert kb._mglo['bias'].value == 1


def _modified(files, name, text):
    out = dict(files)
    out[name] = text
    return out


@pytest.mark.gl
@pytest.mark.parametrize('change', [
    'module_text', 'included_module_text', 'added_module', 'constant_value', 'constant_type',
    'version', 'keep_sources', 'strict', 'debug_log_capacity', 'precompile_axis', 'extern_default',
    'tlang_source', 'jinja2', 'regex', 'moderngl',
])
def test_every_input_invalidates(gl_ctx, make_shader_dir, monkeypatch, change):
    from tlang import ShaderManager

    d = make_shader_dir(FILES)
    first = _build(gl_ctx, d)
    assert first.cache_status == 'miss'
    assert _build(gl_ctx, d).cache_status == 'memo'

    constants = dict(CONSTANTS)
    kwargs = {}
    if change == 'module_text':
        (d / 'main.tlang').write_text(MAIN_SRC.replace('out_vals[0] = 7u;', 'out_vals[0] = 8u;'), encoding='utf-8')
    elif change == 'included_module_text':
        (d / 'lib.tlang').write_text(LIB_SRC + '\n// edited\n', encoding='utf-8')
    elif change == 'added_module':
        (d / 'extra.tlang').write_text("uint extra_fn(uint x) { return x; }\n", encoding='utf-8')
    elif change == 'constant_value':
        constants['FACTOR'] = 4
    elif change == 'constant_type':
        constants['EXTRA'] = 1.0
    elif change == 'version':
        kwargs['version'] = '440 core'
    elif change == 'keep_sources':
        kwargs['keep_sources'] = False
    elif change == 'strict':
        kwargs['strict'] = False
    elif change == 'debug_log_capacity':
        kwargs['debug_log_capacity'] = 32
    elif change == 'precompile_axis':
        (d / 'axis.tlang').write_text(AXIS_SRC.replace('precompile=[false, true]', 'precompile=[true, false]'), encoding='utf-8')
    elif change == 'extern_default':
        (d / 'main.tlang').write_text(MAIN_SRC.replace('[extern] int OFFSET;', '[extern] int OFFSET = 9;'), encoding='utf-8')
    elif change == 'tlang_source':
        monkeypatch.setattr(build_cache, '_fingerprint', 'a-different-tlang')
    else:
        versions = tuple((name, 'other' if name == change else v) for name, v in build_cache.dependency_versions())
        monkeypatch.setattr(build_cache, '_dependency_versions', versions)

    if 'version' in kwargs:
        sm = ShaderManager(ctx=gl_ctx, version=kwargs['version'], dir=str(d), constants=constants, keep_sources=True)
    else:
        sm = _build(gl_ctx, d, constants, **kwargs)
    assert sm.cache_status == 'miss'


@pytest.mark.gl
def test_gl_info_is_part_of_the_key(gl_ctx, make_shader_dir, monkeypatch):
    d = make_shader_dir(FILES)
    _build(gl_ctx, d)
    real = build_cache.tree_key

    def other_driver(texts, constants, version, flags, gl_info):
        return real(texts, constants, version, flags, {**gl_info, 'GL_RENDERER': 'another GPU'})

    monkeypatch.setattr('tlang.compiler.shader_manager.tree_key', other_driver)
    assert _build(gl_ctx, d).cache_status == 'miss'


@pytest.mark.gl
def test_cache_off_by_flag_and_by_env(gl_ctx, make_shader_dir, monkeypatch):
    d = make_shader_dir(FILES)
    cache_dir = Path(os.environ['TLANG_CACHE_DIR'])
    assert _build(gl_ctx, d, cache=False).cache_status == 'off'
    assert _build(gl_ctx, d, cache=False).cache_status == 'off'
    assert not list(cache_dir.glob('*.tree'))
    monkeypatch.setenv('TLANG_CACHE', '0')
    assert _build(gl_ctx, d).cache_status == 'off'
    assert not list(cache_dir.glob('*.tree'))


@pytest.mark.gl
def test_cache_dir_argument_overrides_env(gl_ctx, make_shader_dir, tmp_path_factory):
    d = make_shader_dir(FILES)
    elsewhere = tmp_path_factory.mktemp('elsewhere')
    _build(gl_ctx, d, cache_dir=elsewhere)
    assert len(list(elsewhere.glob('*.tree'))) == 1
    assert not list(Path(os.environ['TLANG_CACHE_DIR']).glob('*.tree'))


@pytest.mark.gl
def test_corrupt_disk_entry_is_a_miss_and_is_rewritten(gl_ctx, make_shader_dir, caplog):
    d = make_shader_dir(FILES)
    fresh = _build(gl_ctx, d)
    (entry,) = Path(os.environ['TLANG_CACHE_DIR']).glob('*.tree')
    entry.write_bytes(b'not a cache entry')
    BuildCache.clear_memo()
    with caplog.at_level(logging.WARNING):
        again = _build(gl_ctx, d)
    assert again.cache_status == 'miss'
    assert 'unreadable shader cache entry' in caplog.text
    assert _snapshot(again) == _snapshot(fresh)
    BuildCache.clear_memo()
    assert _build(gl_ctx, d).cache_status == 'disk'


@pytest.mark.gl
def test_failed_build_is_never_cached(gl_ctx, make_shader_dir):
    broken = _modified(FILES, 'main.tlang', MAIN_SRC.replace('out_vals[0] = 7u;', 'out_vals[0] = undefined_name;'))
    d = make_shader_dir(broken)
    first = _build(gl_ctx, d, strict=False)
    assert first.failures
    assert first.cache_status == 'miss'
    assert _build(gl_ctx, d, strict=False).cache_status == 'miss'
    assert not list(Path(os.environ['TLANG_CACHE_DIR']).glob('*.tree'))


@pytest.mark.gl
def test_warnings_are_replayed_on_a_hit(gl_ctx, make_shader_dir, caplog):
    d = make_shader_dir(FILES)
    with caplog.at_level(logging.WARNING):
        _build(gl_ctx, d)
    first = [r.getMessage() for r in caplog.records if 'fs_orphan' in r.getMessage()]
    assert len(first) == 1
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert _build(gl_ctx, d).cache_status == 'memo'
    assert [r.getMessage() for r in caplog.records if 'fs_orphan' in r.getMessage()] == first


PRINTF_SRC = '''\
layout(std430) buffer PfOut { uint pf_vals[]; };

[compute(1)]
void cs_pf() {
    uint gid = gl_GlobalInvocationID.x;
    printf("gid %u\\n", gid);
    pf_vals[gid] = gid;
}
'''


@pytest.mark.gl
def test_printf_table_restored_on_a_hit(gl_ctx, make_shader_dir):
    from tlang import ShaderManager

    d = make_shader_dir({'pf.tlang': PRINTF_SRC})
    results = []
    for expected in ('miss', 'memo'):
        sm = ShaderManager(ctx=gl_ctx, version='450 core', dir=str(d), debug=True, debug_log_capacity=64)
        assert sm.cache_status == expected
        kernel = sm['pf'].kernels['cs_pf']
        kernel.bind(PfOut=gl_ctx.buffer(reserve=4))
        kernel.dispatch(1)
        gl_ctx.finish()
        results.append(sm.stdout.drain())
    assert results[0] == results[1] == ['pf:6  gid 0']


@pytest.mark.gl
def test_debug_flag_is_part_of_the_key(gl_ctx, make_shader_dir):
    from tlang import ShaderManager

    d = make_shader_dir({'pf.tlang': PRINTF_SRC})
    ShaderManager(ctx=gl_ctx, version='450 core', dir=str(d))
    sm = ShaderManager(ctx=gl_ctx, version='450 core', dir=str(d), debug=True)
    assert sm.cache_status == 'miss'


def test_disk_store_prunes_oldest_entries_over_the_size_cap(tmp_path, monkeypatch):
    monkeypatch.setenv('TLANG_CACHE_MAX_MB', '0.001')
    store = BuildCache(tmp_path)
    record = build_cache.TreeRecord(shaders={}, printf_formats=[os.urandom(400).hex()], printf_callsites=[])
    for i in range(5):
        store.put(f'{i:064x}', record)
        os.utime(tmp_path / f'{i:064x}.tree', (i + 1, i + 1))
    build_cache.prune_directory(tmp_path)
    total = sum(p.stat().st_size for p in tmp_path.glob('*.tree'))
    assert total <= 0.001 * 1024 * 1024
    assert (tmp_path / f'{4:064x}.tree').exists()


def test_default_cache_dir_is_under_local_app_data(monkeypatch, tmp_path):
    monkeypatch.delenv('TLANG_CACHE_DIR', raising=False)
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    monkeypatch.setattr(build_cache.sys, 'platform', 'win32')
    assert build_cache.default_cache_dir() == tmp_path / 'tlang' / 'cache'


def _sample_record():
    from tlang.frontend.interface_registry import ExternConst, InterfaceDecl, InterfaceKind, InterfaceMember
    from tlang.runtime.printf_log import PrintfCallSite

    decl = InterfaceDecl('inVals', InterfaceKind.BUFFER, (InterfaceMember('uint', 'inVals', '[]', ('readonly',), 3),),
                         'main', 3, layout='std430', emit_name='TlangBuf_inVals', source_member='inVals')
    externs = {
        'OFFSET': ExternConst('OFFSET', 'int', 'main', 1, resolved=True, value=5, literal='5'),
        'SCALE': ExternConst('SCALE', 'float', 'main', 2, has_default=True, default_value=1.0, resolved=True,
                             value=0.5, literal='0.5'),
        'flag': ExternConst('flag', 'bool', 'main', 4, precompile=(False, True), resolved=True, value=True,
                            literal='true'),
    }
    kernel = ArtifactPlan('cs', {ShaderStage.COMP: '#version 430\nvoid main() {}\n'}, {ShaderStage.COMP: 'cs'},
                          Bindings({'Out': 0}, {}, {'tex': 1, 'maps': (2, 3)}, {}, {'ctr': (0, 4)}), 'c0de', ({'Out': {'a': True}}, ['tex']))
    program = ArtifactPlan('gfx', {ShaderStage.VERT: 'v', ShaderStage.FRAG: 'f'},
                           {ShaderStage.VERT: 'vs', ShaderStage.FRAG: 'fs'}, Bindings({'B': 2}, {'U': 0}, {}, {'img': 0}, {}), 'c1de', ({}, []))
    variant = ShaderPlan('axis', {}, dict(externs), {}, (kernel,))
    shader = ShaderPlan('main', {'inVals': decl}, externs, {'TlangBuf_inVals': 'inVals'},
                        (kernel, program), {'cs': 'src'},
                        variants={(('flag', False),): variant, (('flag', True),): variant})
    return build_cache.TreeRecord(
        shaders={'main': shader}, printf_formats=['gid %u\n'],
        printf_callsites=[PrintfCallSite('main', 7, 0, 'gid %u\n', ('%u',))],
        log=[build_cache.LogLine('tlang.x', logging.WARNING, 'careful')],
    )


def test_disk_encoding_round_trips_every_shape():
    record = _sample_record()
    decoded = build_cache.decode_record(build_cache.encode_record(record, 'k' * 64), 'k' * 64)
    assert decoded == record
    externs = decoded.shaders['main'].externs
    assert type(externs['OFFSET'].value) is int and type(externs['SCALE'].value) is float
    assert type(externs['flag'].value) is bool and externs['flag'].precompile == (False, True)
    assert decoded.shaders['main'].artifacts[0].bindings.counters == {'ctr': (0, 4)}


def test_disk_encoding_is_json_not_pickle():
    import json
    import zlib

    payload = json.loads(zlib.decompress(build_cache.encode_record(_sample_record(), 'k' * 64)))
    assert payload['format'] == build_cache.FORMAT


@pytest.mark.parametrize('payload', [
    {'format': build_cache.FORMAT, 'key': 'f' * 64, 'record': {'d': 'Popen', 'f': {'args': 'calc'}}},
    {'format': build_cache.FORMAT, 'key': 'f' * 64, 'record': {'d': 'TreeRecord', 'f': {'shaders': {'m': []}}}},
    {'format': build_cache.FORMAT, 'key': 'f' * 64, 'record': {'e': 'TreeRecord', 'v': 1}},
    {'format': build_cache.FORMAT - 1, 'key': 'f' * 64, 'record': None},
    {'format': build_cache.FORMAT, 'key': 'f' * 64, 'record': {'d': 'TreeRecord', 'f': {
        'shaders': {'m': []}, 'printf_formats': [], 'printf_callsites': [],
        'log': [{'d': 'LogLine', 'f': {'logger': 'x', 'level': 'thirty', 'message': 'm'}}]}}},
    ['not', 'a', 'record'],
])
def test_foreign_old_or_malformed_entries_are_a_miss(tmp_path, caplog, payload):
    import json
    import zlib

    store = BuildCache(tmp_path)
    key = 'f' * 64
    (tmp_path / f'{key}.tree').write_bytes(zlib.compress(json.dumps(payload).encode()))
    with caplog.at_level(logging.WARNING):
        assert store.get(key) == (None, 'miss')
    (tmp_path / f'{key}.tree').write_bytes(b'\x00garbage')
    assert store.get(key) == (None, 'miss')


@pytest.mark.gl
def test_a_cached_build_that_fails_to_link_is_discarded_and_rebuilt(gl_ctx, make_shader_dir):
    import dataclasses

    d = make_shader_dir(FILES)
    fresh = _build(gl_ctx, d)
    (entry,) = Path(os.environ['TLANG_CACHE_DIR']).glob('*.tree')
    key = entry.stem
    record = build_cache.decode_record(entry.read_bytes(), key)
    main = record.shaders['main']
    def break_(p):
        source = p.sources[ShaderStage.COMP].replace('void main()', 'void main() { undefined_name; }\nvoid unused()')
        return dataclasses.replace(p, sources={ShaderStage.COMP: source}, code='broken')

    broken = tuple(break_(p) if p.is_kernel else p for p in main.artifacts)
    record.shaders['main'] = dataclasses.replace(main, artifacts=broken)
    entry.write_bytes(build_cache.encode_record(record, key))
    BuildCache.clear_memo()

    rebuilt = _build(gl_ctx, d)
    assert rebuilt.cache_status == 'miss'
    assert not rebuilt.failures
    assert _snapshot(rebuilt) == _snapshot(fresh)
    restored = build_cache.decode_record(entry.read_bytes(), key)
    assert 'undefined_name' not in restored.shaders['main'].artifacts[0].sources[ShaderStage.COMP]
    BuildCache.clear_memo()
    assert _build(gl_ctx, d).cache_status == 'disk'


@pytest.mark.gl
def test_an_entry_copied_to_another_key_is_a_miss(gl_ctx, make_shader_dir):
    d = make_shader_dir(FILES)
    _build(gl_ctx, d)
    (entry,) = Path(os.environ['TLANG_CACHE_DIR']).glob('*.tree')
    other = 'e' * 64
    (entry.parent / f'{other}.tree').write_bytes(entry.read_bytes())
    assert BuildCache(entry.parent).get(other) == (None, 'miss')


def test_an_entry_past_the_decompressed_cap_is_a_miss(tmp_path, monkeypatch):
    store = BuildCache(tmp_path)
    key = 'a' * 64
    store.put(key, _sample_record())
    BuildCache.clear_memo()
    monkeypatch.setattr(build_cache, 'MAX_DECOMPRESSED', 64)
    assert store.get(key) == (None, 'miss')
    monkeypatch.undo()
    assert store.get(key)[1] == 'disk'


@pytest.mark.gl
def test_each_warning_is_logged_exactly_once_on_a_hit(gl_ctx, make_shader_dir, caplog, monkeypatch):
    from tlang.compiler import binding_registry

    real = binding_registry._verify

    def noisy(linked, artifact, bindings):
        logging.getLogger('tlang.compiler.binding_registry').warning('LINKWARN %s', artifact)
        return real(linked, artifact, bindings)

    monkeypatch.setattr(binding_registry, '_verify', noisy)
    d = make_shader_dir(FILES)
    for expected in ('miss', 'memo'):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert _build(gl_ctx, d).cache_status == expected
        messages = [r.getMessage() for r in caplog.records]
        assert sum('fs_orphan' in m for m in messages) == 1, expected
        assert messages.count('LINKWARN main.cs_main') == 1, expected


@pytest.mark.gl
def test_warnings_are_captured_even_when_tlang_logging_is_quieter(gl_ctx, make_shader_dir, caplog):
    d = make_shader_dir(FILES)
    tlang_logger = logging.getLogger('tlang')
    tlang_logger.setLevel(logging.ERROR)
    try:
        with caplog.at_level(logging.WARNING):
            _build(gl_ctx, d)
        assert not [r for r in caplog.records if 'fs_orphan' in r.getMessage()]
    finally:
        tlang_logger.setLevel(logging.NOTSET)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert _build(gl_ctx, d).cache_status == 'memo'
    assert sum('fs_orphan' in r.getMessage() for r in caplog.records) == 1


def test_prune_ignores_fresh_temps_and_removes_stale_ones(tmp_path):
    young = tmp_path / '.tmp-young.tree'
    old = tmp_path / '.tmp-old.tree'
    for path in (young, old):
        path.write_bytes(b'x' * 100)
    os.utime(old, (1, 1))
    build_cache.prune_directory(tmp_path)
    assert young.exists() and not old.exists()


@pytest.mark.parametrize('value', ['0', '-5', 'nan', 'inf', 'lots'])
def test_bad_size_limit_falls_back_to_the_default(monkeypatch, caplog, value):
    monkeypatch.setenv('TLANG_CACHE_MAX_MB', value)
    with caplog.at_level(logging.WARNING):
        assert build_cache._size_limit() == build_cache.DEFAULT_MAX_MB * 1024 * 1024
    assert 'TLANG_CACHE_MAX_MB' in caplog.text


def test_a_disk_hit_refreshes_the_entry_time(tmp_path):
    store = BuildCache(tmp_path)
    key = 'b' * 64
    store.put(key, _sample_record())
    path = tmp_path / f'{key}.tree'
    os.utime(path, (1, 1))
    BuildCache.clear_memo()
    assert store.get(key)[1] == 'disk'
    assert path.stat().st_mtime > 1e9


_CANONICAL_SCRIPT = '''\
from tlang.compiler import build_cache
print(build_cache._canonical({'alpha', 'beta', 'gamma', 'delta', 'epsilon', frozenset({'x', 'y', 'z'})}))
print(build_cache._canonical({'b': {'q', 'r'}, 'a': 1}))
'''


def test_set_and_dict_constants_canonicalise_independently_of_the_hash_seed(tmp_path):
    import subprocess

    script = tmp_path / 'canonical.py'
    script.write_text(_CANONICAL_SCRIPT, encoding='utf-8')
    outputs = {
        subprocess.run([sys.executable, str(script)], env={**os.environ, 'PYTHONHASHSEED': seed},
                       capture_output=True, text=True, check=True).stdout
        for seed in ('1', '2', '3', '4')
    }
    assert len(outputs) == 1


def test_a_well_typed_hand_written_entry_decodes(tmp_path):
    import json
    import zlib

    key = 'f' * 64
    payload = {'format': build_cache.FORMAT, 'key': key, 'record': {'d': 'TreeRecord', 'f': {
        'shaders': {'m': []}, 'printf_formats': [], 'printf_callsites': [],
        'log': [{'d': 'LogLine', 'f': {'logger': 'x', 'level': 30, 'message': 'm'}}]}}}
    (tmp_path / f'{key}.tree').write_bytes(zlib.compress(json.dumps(payload).encode()))
    record, status = BuildCache(tmp_path).get(key)
    assert status == 'disk' and record.log == [build_cache.LogLine('x', 30, 'm')]


def test_a_build_still_logs_when_logging_is_not_configured(monkeypatch):
    from tlang.compiler.build_cache import LogCapture

    class Recording(logging.Handler):
        def emit(self, record):
            seen.append(record.getMessage())

    seen: list[str] = []
    monkeypatch.setattr(logging, 'lastResort', Recording(logging.WARNING))
    logger = logging.getLogger('tlang_unconfigured')
    logger.propagate = False
    capture = LogCapture()
    with capture.capture('tlang_unconfigured'):
        logger.info('quiet')
        logger.warning('loud')
    assert seen == ['loud']
    assert [line.message for line in capture.lines] == ['loud']


def test_constants_whose_text_is_the_same_have_different_keys():
    class Opaque:
        __slots__ = ()  # no attributes to key it by

        def __repr__(self): return 'Opaque()'

    import numpy as np
    from tlang.compiler.build_cache import tree_key

    def key(value): return tree_key({}, {'C': value}, '460', {}, {})

    a, b = np.zeros(5000), np.zeros(5000)
    b[2500] = 1
    assert repr(a) == repr(b) and key(a) != key(b)
    with pytest.raises(Exception):
        key(Opaque())  # a local class: there is no telling two apart


@pytest.mark.gl
def test_constants_that_cannot_be_hashed_build_uncached(gl_ctx, make_shader_dir):
    from tlang import ShaderManager
    directory = make_shader_dir({'m.tlang': "[compute(1)]\nvoid k() { int x = {{ f() }}; }\n"})
    sm = ShaderManager(ctx=gl_ctx, version='450 core', dir=str(directory), constants={'f': lambda: 1}, cache=True)
    assert sm.cache_status == 'off'


# an object is keyed by its attributes, as its pickle may differ between processes

_CFG_CLASS = '''\
from dataclasses import dataclass, field


@dataclass
class Cfg:
    smoothing: float
    band: int
    # pickled in the order of its hashes, which change with PYTHONHASHSEED
    fields_set: set = field(default_factory=lambda: {'smoothing', 'band', 'alpha', 'beta', 'gamma'})
'''
# the same text runs in a subprocess below
exec(_CFG_CLASS, globals())


class Mode(Enum):
    A = 1


def _key(value):
    return build_cache.tree_key({}, {'LIGHT': value}, '460', {}, {})


def test_an_object_is_keyed_by_its_attributes_values():
    key = _key(Cfg(0.3, 4))
    assert _key(Cfg(0.3, 4, fields_set={'gamma', 'beta', 'alpha', 'band', 'smoothing'})) == key
    assert _key(Cfg(0.3, 5)) != key
    assert _key(Cfg(0.3, 4, fields_set={'band'})) != key


def test_a_pydantic_model_is_keyed_by_its_fields_not_which_were_set():
    pydantic = pytest.importorskip('pydantic')

    class LightCfg(pydantic.BaseModel):
        smoothing: float = 0.25
        band: int = 8

    assert _key(LightCfg(smoothing=0.3)) == _key(LightCfg(smoothing=0.3, band=8))
    assert _key(LightCfg(smoothing=0.3)) != _key(LightCfg(smoothing=0.3, band=9))


def test_enums_arrays_and_functions_are_still_pickled():
    import numpy as np

    class Sub(np.ndarray):
        pass

    for value in (Mode.A, np.arange(3.0)):
        assert build_cache._canonical(value).endswith(pickle.dumps(value).hex())
    for value in (np.zeros(3).view(Sub), lambda: 1):  # a local class's can't be told apart
        with pytest.raises(Exception): build_cache._canonical(value)


_SEED_SCRIPT = _CFG_CLASS + '''
import hashlib, pickle
from tlang.compiler import build_cache
cfg = Cfg(0.3, 4)
print(build_cache.tree_key({}, {'LIGHT': cfg}, '460', {}, {}))
print(hashlib.sha256(pickle.dumps(cfg)).hexdigest())
'''


def test_an_object_is_keyed_alike_whatever_the_hash_seed(tmp_path):
    import subprocess

    script = tmp_path / 'seed.py'
    script.write_text(_SEED_SCRIPT, encoding='utf-8')
    keys, pickles = set(), set()
    for seed in ('1', '2', '3', '4'):
        env = {**os.environ, 'PYTHONHASHSEED': seed}
        run = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True,
                             check=True)
        key, pickled = run.stdout.split()
        keys.add(key)
        pickles.add(pickled)
    assert len(keys) == 1 and len(pickles) > 1  # its pickle would differ
