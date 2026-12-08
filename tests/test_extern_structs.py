# -------------------------------------------------------------
# @file          test_extern_structs.py
# @description   `[extern] S name;` for a plain struct S declared earlier in the module, filled
#                member by member from an object's attributes or a mapping, nested structs
#                included, and the errors for what can't be filled.
# -------------------------------------------------------------

import struct
from dataclasses import dataclass, field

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

    @property
    def unused(self) -> int:
        raise AssertionError('only the struct members are read')


def _text(proc: ShaderProcessor) -> str:
    return ''.join(line.data for line in proc.module.values())


def test_struct_extern_emits_a_constructor_from_attributes():
    proc = ShaderProcessor('cfg', CFG_SRC)
    proc.resolve_externs({'optics': OpticsCfg()})
    assert 'const OpticsCfg optics = OpticsCfg(512u, true, TraceCfg(256, 1.5));' in _text(proc)


def test_struct_extern_reads_a_mapping_and_properties():
    class Props:
        dirs, flip = 8, False

        @property
        def trace(self):
            return {'steps': 3, 'relax': 1}

    proc = ShaderProcessor('cfg', CFG_SRC)
    proc.resolve_externs({'optics': Props()})
    assert 'OpticsCfg(8u, false, TraceCfg(3, 1.0))' in _text(proc)


def test_missing_member_names_its_path():
    proc = ShaderProcessor('cfg', CFG_SRC)
    with pytest.raises(TlangAttributeError, match=r"'optics\.trace\.relax' is missing"):
        proc.resolve_externs({'optics': OpticsCfg(trace={'steps': 1})})


def test_wrong_member_type_names_its_path():
    proc = ShaderProcessor('cfg', CFG_SRC)
    with pytest.raises(TlangAttributeError, match=r"'optics\.dirs' \(uint\)"):
        proc.resolve_externs({'optics': OpticsCfg(dirs=-1)})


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
def test_gl_struct_member_sizes_an_array_and_reaches_a_kernel(gl_ctx, make_shader_dir):
    from tlang import ShaderManager
    src = CFG_SRC + '''
layout(std430) buffer Data { uint data[]; };
shared uint scratch[optics.dirs];
[shader('compute')]
[numthreads(1, 1, 1)]
void cs() { scratch[0] = optics.dirs + uint(optics.trace.steps); data[0] = scratch[0] + uint(optics.flip); }
'''
    d = make_shader_dir({'cfg.tlang': src})
    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), constants={'optics': OpticsCfg()})
    buf = gl_ctx.buffer(data=bytes(4))
    sm.cfg.cs.dispatch(Data=buf)
    assert struct.unpack('I', buf.read(4))[0] == 512 + 256 + 1


def test_inline_replaces_member_reads_only():
    from tlang.compiler.extern_structs import inline_extern_structs
    src = ('struct A { int n; float f; };\nconst A cfg = A(-3, 1e-05);\n'
           'int s[cfg.n]; float x = 2.0 - cfg . f; float y = other.cfg.n + cfgx.n;\n')
    out = inline_extern_structs(src)
    assert 'int s[(-3)];' in out
    assert 'float x = 2.0 - 1e-05;' in out
    assert 'other.cfg.n + cfgx.n' in out
    assert out.count('\n') == src.count('\n')
