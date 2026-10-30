# -------------------------------------------------------------
# @file          test_build_cache.py
# @description   The ShaderManager build cache: an in-process memo and an on-disk store of the
#                front end's output. A hit must be indistinguishable from a fresh build except
#                that it links new GL objects; every input must invalidate.
# -------------------------------------------------------------

import logging
import os
import struct
from pathlib import Path

import pytest

from tlang.compiler import build_cache
from tlang.compiler.build_cache import BuildCache

LIB_SRC = '''\
[export]
uint scale(uint x) {
    return x * {{ FACTOR }}u;
}
'''

MAIN_SRC = '''\
[include(lib)]

[extern] int OFFSET;

layout(std430) buffer Out { uint out_vals[]; };
[buffer] uint inVals[];

[uniforms]
struct Params { uint bias; };

[shader('compute')]
[numthreads(4, 1, 1)]
void cs_main() {
    uint gid = gl_GlobalInvocationID.x;
    out_vals[gid] = scale(inVals[gid]) + uint(OFFSET) + bias;
}

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_other() {
    out_vals[0] = 7u;
}
'''

AXIS_SRC = '''\
layout(std430) buffer AxisOut { uint axis_vals[]; };

[extern(precompile=[false, true])] bool flag;

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_axis() {
    axis_vals[0] = flag ? 11u : 22u;
}
'''

GFX_SRC = '''\
layout(std430) buffer FragData { uint frag_vals[]; };

[program('gfx', vert='vs_m', frag='fs_m')]

[shader('vertex')]
void vs_m() {
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}

[shader('fragment')]
[resourceblock(
    out vec4 fragColor;
)]
void fs_m() {
    fragColor = vec4(float(frag_vals[0]));
}

[shader('fragment')]
[resourceblock(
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
        ctx=gl_ctx, version='430 core', dir=str(d),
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
            'declared_blocks': shader.declared_blocks,
            'kernels': {
                k: (dict(v.bindings), v.local_size, v.default_barrier_bits, dict(v.texture_units), dict(v.image_units), dict(v.atomic_counters), dict(v.uniform_blocks)) for k, v in shader.kernels.items()
            },
            'pipelines': {k: dict(v.bindings) for k, v in shader.pipelines.items()},
            'variants': {
                key: {k: (dict(v.bindings), dict(var.sources)) for k, v in var.kernels.items()}
                for key, var in shader._variants.items()
            },
        }
        out[name] = entry
    return out


def _run_main(gl_ctx, sm):
    kernel = sm.get_shader('main').get_kernel('cs_main')
    inp = gl_ctx.buffer(struct.pack('4I', 1, 2, 3, 4))
    out = gl_ctx.buffer(reserve=16)
    kernel.set_uniform('bias', 100)
    kernel.bind(Out=out, inVals=inp)
    kernel.dispatch_for(4)
    gl_ctx.finish()
    return struct.unpack('4I', out.read())


def _run_axis(gl_ctx, sm, flag):
    kernel = sm.get_shader('axis').get_kernel('cs_axis', flag=flag)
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
    ka = a.get_shader('main').get_kernel('cs_main')
    kb = b.get_shader('main').get_kernel('cs_main')
    ka.set_uniform('bias', 100)
    kb.set_uniform('bias', 1)
    assert ka._mglo['bias'].value == 100
    assert kb._mglo['bias'].value == 1


def _modified(files, name, text):
    out = dict(files)
    out[name] = text
    return out


@pytest.mark.gl
@pytest.mark.parametrize('change', [
    'module_text', 'included_module_text', 'added_module', 'constant_value', 'constant_type',
    'version', 'keep_sources', 'tlang_source',
])
def test_every_input_invalidates(gl_ctx, make_shader_dir, tmp_path_factory, monkeypatch, change):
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
        (d / 'extra.tlang').write_text("[export]\nuint extra_fn(uint x) { return x; }\n", encoding='utf-8')
    elif change == 'constant_value':
        constants['FACTOR'] = 4
    elif change == 'constant_type':
        constants['EXTRA'] = 1.0
    elif change == 'version':
        kwargs['version'] = '450 core'
    elif change == 'keep_sources':
        kwargs['keep_sources'] = False
    elif change == 'tlang_source':
        monkeypatch.setattr(build_cache, '_fingerprint', 'a-different-tlang')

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

[shader('compute')]
[numthreads(1, 1, 1)]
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
        sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), debug=True, debug_log_capacity=64)
        assert sm.cache_status == expected
        kernel = sm.get_shader('pf').get_kernel('cs_pf')
        kernel.bind_ssbo('PfOut', gl_ctx.buffer(reserve=4))
        kernel.dispatch(1)
        gl_ctx.finish()
        results.append(sm.stdout.drain())
    assert results[0] == results[1] == ['pf:7  gid 0']


@pytest.mark.gl
def test_debug_flag_is_part_of_the_key(gl_ctx, make_shader_dir):
    from tlang import ShaderManager

    d = make_shader_dir({'pf.tlang': PRINTF_SRC})
    ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d))
    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), debug=True)
    assert sm.cache_status == 'miss'


def test_disk_store_prunes_oldest_entries_over_the_size_cap(tmp_path, monkeypatch):
    monkeypatch.setenv('TLANG_CACHE_MAX_MB', '0.001')
    store = BuildCache(tmp_path)
    record = build_cache.TreeRecord(shaders={}, printf_formats=[os.urandom(400).hex()], printf_callsites=[])
    for i in range(5):
        store.put(f'{i:064x}', record)
        os.utime(tmp_path / f'{i:064x}.tree', (i + 1, i + 1))
    store._prune()
    total = sum(p.stat().st_size for p in tmp_path.glob('*.tree'))
    assert total <= 0.001 * 1024 * 1024
    assert (tmp_path / f'{4:064x}.tree').exists()


def test_default_cache_dir_is_under_local_app_data(monkeypatch, tmp_path):
    monkeypatch.delenv('TLANG_CACHE_DIR', raising=False)
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    monkeypatch.setattr(build_cache.sys, 'platform', 'win32')
    assert build_cache.default_cache_dir() == tmp_path / 'tlang' / 'cache'


def _sample_record():
    from tlang.compiler.shader import KernelPlan, ProgramPlan, ShaderRecord
    from tlang.frontend.interface_registry import ExternConst, InterfaceDecl, InterfaceKind, InterfaceMember
    from tlang.runtime.printf_log import PrintfCallSite
    from tlang.shader_stages import ShaderStage

    decl = InterfaceDecl('inVals', InterfaceKind.BUFFER, (InterfaceMember('uint', 'inVals', '[]', ('readonly',), 3),),
                         'main', 3, layout='std430', emit_name='TlangBuf_inVals', source_member='inVals')
    externs = {
        'OFFSET': ExternConst('OFFSET', 'int', 'main', 1, resolved=True, value=5, literal='5'),
        'SCALE': ExternConst('SCALE', 'float', 'main', 2, has_default=True, default_value=1.0, resolved=True,
                             value=0.5, literal='0.5'),
        'flag': ExternConst('flag', 'bool', 'main', 4, precompile=(False, True), resolved=True, value=True,
                            literal='true'),
    }
    kernel = KernelPlan('cs', '#version 430\nvoid main() {}\n', {'Out': 0}, {}, {'tex': 1}, {}, {'ctr': (0, 4)})
    program = ProgramPlan('gfx', {ShaderStage.VERT: 'v', ShaderStage.FRAG: 'f'},
                          {ShaderStage.VERT: 'vs', ShaderStage.FRAG: 'fs'}, {'B': 2}, {'U': 0}, {}, {'img': 0}, {})
    variant = ShaderRecord('axis', {}, dict(externs), {}, frozenset({'cs'}), (kernel,), {}, {})
    shader = ShaderRecord('main', {'inVals': decl}, externs, {'TlangBuf_inVals': 'inVals'},
                          frozenset({'cs', 'vs', 'fs'}), (kernel, program), {'cs': 'src'},
                          {(('flag', False),): variant, (('flag', True),): variant})
    return build_cache.TreeRecord(
        shaders={'main': shader}, printf_formats=['gid %u\n'],
        printf_callsites=[PrintfCallSite('main', 7, 0, 'gid %u\n', ('%u',))],
        log=[build_cache.LogLine('tlang.x', logging.WARNING, 'careful')],
    )


def test_disk_encoding_round_trips_every_shape():
    record = _sample_record()
    decoded = build_cache.decode_record(build_cache.encode_record(record))
    assert decoded == record
    externs = decoded.shaders['main'].externs
    assert type(externs['OFFSET'].value) is int and type(externs['SCALE'].value) is float
    assert type(externs['flag'].value) is bool and externs['flag'].precompile == (False, True)
    assert isinstance(decoded.shaders['main'].declared_entries, frozenset)
    assert decoded.shaders['main'].plans[0].counters == {'ctr': (0, 4)}


def test_disk_encoding_is_json_not_pickle():
    import json
    import zlib

    payload = json.loads(zlib.decompress(build_cache.encode_record(_sample_record())))
    assert payload['format'] == build_cache.FORMAT


@pytest.mark.parametrize('payload', [
    {'format': build_cache.FORMAT, 'record': {'d': 'Popen', 'f': {'args': 'calc'}}},
    {'format': build_cache.FORMAT, 'record': {'d': 'TreeRecord', 'f': {'shaders': {'m': []}}}},
    {'format': build_cache.FORMAT, 'record': {'e': 'TreeRecord', 'v': 1}},
    {'format': build_cache.FORMAT - 1, 'record': None},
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
