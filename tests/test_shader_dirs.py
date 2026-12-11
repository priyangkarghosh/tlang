# -------------------------------------------------------------
# @file          test_shader_dirs.py
# @description   ShaderManager over several shader folders: names relative to each folder,
#                includes across folders, relative folders, and a name found in two folders.
# -------------------------------------------------------------

import os
import struct
from pathlib import Path

from types import SimpleNamespace

import pytest

from tlang.errors import TlangDependencyError

# for a build that fails before it links
NO_GL = SimpleNamespace(info={})

KERNEL = '''[include(lib.math)]
layout(std430) buffer Data { uint data[]; };

[shader('compute')]
[numthreads(1, 1, 1)]
void run() { data[0] = seven(); }
'''

LIB = '''[export]
uint seven() { return 7u; }
'''


def write(root: Path, files: dict) -> Path:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding='utf-8')
    return root


@pytest.mark.gl
def test_modules_merge_across_folders(gl_ctx, tmp_path):
    from tlang import ShaderManager
    engine = write(tmp_path / 'engine', {'lib/math.tlang': LIB})
    game = write(tmp_path / 'game', {'fx/kernel.tlang': KERNEL})
    relative = os.path.relpath(game, Path(__file__).parent)

    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=[str(engine), relative])
    assert 'lib.math' in sm and 'fx.kernel' in sm

    buf = gl_ctx.buffer(data=bytes(4))
    sm['fx.kernel'].kernels['run'].dispatch(Data=buf)
    assert struct.unpack('I', buf.read())[0] == 7


def test_a_name_in_two_folders_raises(tmp_path):
    from tlang import ShaderManager
    a = write(tmp_path / 'a', {'fx/blur.tlang': LIB})
    b = write(tmp_path / 'b', {'fx/blur.tlang': LIB})

    with pytest.raises(TlangDependencyError) as err:
        ShaderManager(ctx=NO_GL, version='430 core', dir=[str(a), str(b)])
    assert str(a / 'fx' / 'blur.tlang') in str(err.value) and str(b / 'fx' / 'blur.tlang') in str(err.value)
