# -------------------------------------------------------------
# @file          test_extern_structs.py
# @description   `[extern] S name;` for a plain struct S declared earlier in the module, filled
#                from a mapping of its members or an object with them, nested structs included,
#                and the errors for what can't be filled.
# -------------------------------------------------------------

import struct
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace

import pytest

from tlang.compiler.shader_processor import ShaderProcessor
from tlang.errors import TlangAttributeError

CFG_SRC = '''struct TraceCfg { int steps; float relax; };
struct OpticsCfg {
    uint dirs;      // a comment between members
    bool flip;
    TraceCfg trace;
};
[extern] OpticsCfg optics;
'''


@dataclass
class TraceCfg:
    steps: int = 256
    relax: float = 1.5


@dataclass
class OpticsCfg:
    dirs: int = 512
    flip: bool = True
    trace: TraceCfg = field(default_factory=TraceCfg)
    capacity: int = 99  # not in the struct: ignored


def _text(proc: ShaderProcessor) -> str:
    return ''.join(line.data for line in proc.src_map.values())


def test_struct_extern_emits_a_constructor_from_a_mapping():
    proc = ShaderProcessor('cfg', CFG_SRC)
    proc.resolve_externs({'optics': asdict(OpticsCfg())})
    assert 'const OpticsCfg optics = OpticsCfg(512u, true, TraceCfg(256, 1.5));' in _text(proc)


def test_struct_extern_takes_an_object_with_an_attribute_of_each_member():
    proc = ShaderProcessor('cfg', CFG_SRC)
    proc.resolve_externs({'optics': OpticsCfg()})  # its `capacity` is ignored
    assert 'const OpticsCfg optics = OpticsCfg(512u, true, TraceCfg(256, 1.5));' in _text(proc)


def test_an_object_and_a_mapping_may_be_mixed():
    proc = ShaderProcessor('cfg', CFG_SRC)
    given = SimpleNamespace(dirs=4, flip=False, trace={'steps': 2, 'relax': 0.5})
    proc.resolve_externs({'optics': given})
    assert 'const OpticsCfg optics = OpticsCfg(4u, false, TraceCfg(2, 0.5));' in _text(proc)


def test_a_struct_extern_keeps_only_its_members_as_a_dict():
    proc = ShaderProcessor('cfg', CFG_SRC)
    proc.resolve_externs({'optics': OpticsCfg()})
    assert proc.externs['optics'].value == {
        'dirs': 512, 'flip': True, 'trace': {'steps': 256, 'relax': 1.5}}


def test_an_objects_missing_attribute_names_its_path():
    proc = ShaderProcessor('cfg', CFG_SRC)
    given = OpticsCfg(trace=SimpleNamespace(steps=1))
    missing = r"'optics\.trace\.relax' is missing: the SimpleNamespace given has no attribute"
    with pytest.raises(TlangAttributeError, match=missing):
        proc.resolve_externs({'optics': given})


def test_a_value_with_no_members_says_so():
    proc = ShaderProcessor('cfg', CFG_SRC)
    with pytest.raises(TlangAttributeError, match="'optics.dirs' is missing: the int given"):
        proc.resolve_externs({'optics': 5})


def test_missing_member_names_its_path():
    proc = ShaderProcessor('cfg', CFG_SRC)
    with pytest.raises(TlangAttributeError, match=r"'optics\.trace\.relax' is missing"):
        proc.resolve_externs({'optics': {**asdict(OpticsCfg()), 'trace': {'steps': 1}}})


def test_wrong_member_type_names_its_path():
    proc = ShaderProcessor('cfg', CFG_SRC)
    with pytest.raises(TlangAttributeError, match=r"'optics\.dirs' \(uint\)"):
        proc.resolve_externs({'optics': asdict(OpticsCfg(dirs=-1))})


def test_missing_constant_is_reported():
    proc = ShaderProcessor('cfg', CFG_SRC)
    with pytest.raises(TlangAttributeError, match="'optics' was not supplied"):
        proc.resolve_externs({})


def test_struct_must_come_before_the_extern():
    proc = ShaderProcessor('cfg', '[extern] Late x;\nstruct Late { int a; };\n')
    with pytest.raises(TlangAttributeError, match='declared earlier'):
        proc.resolve_externs({'x': {'a': 1}})


def test_array_members_are_rejected():
    proc = ShaderProcessor('cfg', 'struct A { int a[2]; };\n[extern] A x;\n')
    with pytest.raises(TlangAttributeError, match="can't fill"):
        proc.resolve_externs({'x': {'a': [1, 2]}})


def test_struct_extern_takes_no_default_or_precompile():
    with pytest.raises(TlangAttributeError, match='no .= default.'):
        ShaderProcessor('cfg', 'struct A { int a; };\n[extern] A x = 1;\n')


@pytest.mark.gl
@pytest.mark.parametrize('given', [asdict(OpticsCfg()), OpticsCfg()], ids=['mapping', 'object'])
def test_gl_struct_member_sizes_an_array_and_reaches_a_kernel(gl_ctx, make_shader_dir, given):
    from tlang import ShaderManager
    src = CFG_SRC + '''
layout(std430) buffer Data { uint data[]; };
shared uint scratch[optics.dirs];
[compute(1)]
void cs() { scratch[0] = optics.dirs + uint(optics.trace.steps); data[0] = scratch[0] + uint(optics.flip); }
'''
    d = make_shader_dir({'cfg.tlang': src})
    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), constants={'optics': given})
    buf = gl_ctx.buffer(data=bytes(4))
    sm.cfg.cs.dispatch(Data=buf)
    assert struct.unpack('I', buf.read(4))[0] == 512 + 256 + 1


@pytest.mark.gl
def test_gl_a_build_given_an_object_is_cached(gl_ctx, make_shader_dir, caplog):
    from tlang import ShaderManager
    from tlang.compiler.build_cache import BuildCache

    def build() -> ShaderManager:
        folder = make_shader_dir({'cfg.tlang': CFG_SRC})
        return ShaderManager(folder, {'optics': OpticsCfg()}, ctx=gl_ctx, version='430 core')

    build()
    assert 'Could not write' not in caplog.text
    assert list(BuildCache(None).directory.glob('*.tree'))

    BuildCache.clear_memo()
    again = build()
    assert again.cache_status == 'disk'
    assert again.constant('optics')['trace'] == {'steps': 256, 'relax': 1.5}


def test_inline_replaces_member_reads_only():
    from tlang.compiler.extern_structs import inline_extern_structs
    src = ('struct A { int n; float f; };\nconst A cfg = A(-3, 1e-05);\n'
           'int s[cfg.n]; float x = 2.0 - cfg . f; float y = other.cfg.n + cfgx.n;\n')
    out = inline_extern_structs(src)
    assert 'int s[(-3)];' in out
    assert 'float x = 2.0 - 1e-05;' in out
    assert 'other.cfg.n + cfgx.n' in out
    assert out.count('\n') == src.count('\n')


SHADOWED = '''struct Ray { float a; float b; };
const Ray ray = Ray(1.0, 2.0);
float first() { const Ray local = Ray(3.0, 4.0); return local.a; }
float second(Ray ray) { return ray.a; }
float third() { Ray other, ray; return ray.a; }
float fourth(Ray local) { return local.a; }
float fifth() { f(ray); return ray.a; }
'''


def test_inline_leaves_a_name_a_function_declares_again():
    from tlang.compiler.extern_structs import inline_extern_structs
    lines = inline_extern_structs(SHADOWED).split('\n')
    assert 'return local.a;' in lines[2]
    assert 'return ray.a;' in lines[3]
    assert 'return ray.a;' in lines[4]
    assert 'return local.a;' in lines[5]
    assert 'return 1.0;' in lines[6]


def test_inline_leaves_a_literal_its_member_converts():
    from tlang.compiler.extern_structs import inline_extern_structs
    src = 'struct S { float f; };\nconst S s = S(1);\nfloat x = s.f / 2;\n'
    assert inline_extern_structs(src) == src
