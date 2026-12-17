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

[compute(1)]
void run() { data[0] = seven(); }
'''

LIB = '''uint seven() { return 7u; }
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


SPACED = KERNEL.replace('lib.math', 'engine.lib.math')


@pytest.mark.gl
def test_a_namespace_starts_its_modules_names(gl_ctx, tmp_path):
    from tlang import ShaderManager
    engine = write(tmp_path / 'engine', {'lib/math.tlang': LIB, 'fx/kernel.tlang': SPACED})
    game = write(tmp_path / 'game', {'lib/math.tlang': 'uint seven() { return 8u; }\n', 'fx/kernel.tlang': SPACED})

    sm = ShaderManager({'engine': engine, '': [game]}, ctx=gl_ctx, version='430 core')
    assert set(sm) == {'engine.lib.math', 'engine.fx.kernel', 'lib.math', 'fx.kernel'}

    for kernel in (sm.engine.fx.kernel.run, sm.fx.kernel.run):
        buf = gl_ctx.buffer(data=bytes(4))
        kernel.dispatch(Data=buf)
        assert struct.unpack('I', buf.read())[0] == 7


def test_an_include_gives_the_namespace(tmp_path):
    from tlang import ShaderManager
    engine = write(tmp_path / 'engine', {'lib/math.tlang': LIB, 'fx/kernel.tlang': KERNEL})
    with pytest.raises(TlangDependencyError, match='lib.math'):
        ShaderManager({'engine': engine}, ctx=NO_GL, version='430 core', cache=False)


@pytest.mark.parametrize('space', ['a-b', 'a.', '1a', 'a/b'])
def test_a_namespace_that_no_include_could_name_raises(tmp_path, space):
    from tlang import ShaderManager
    engine = write(tmp_path / 'engine', {'lib/math.tlang': LIB})
    with pytest.raises(TlangDependencyError, match='namespace'):
        ShaderManager({space: engine}, ctx=NO_GL, version='430 core')


@pytest.mark.gl
def test_modules_given_as_text_are_built_with_the_files(gl_ctx, tmp_path):
    from tlang import ShaderManager
    folder = write(tmp_path / 'shaders', {'lib/math.tlang': LIB})
    sm = ShaderManager(folder, ctx=gl_ctx, version='430 core', modules={'made.kernel': KERNEL})

    buf = gl_ctx.buffer(data=bytes(4))
    sm.made.kernel.run.dispatch(Data=buf)
    assert struct.unpack('I', buf.read())[0] == 7


def test_a_module_given_as_text_cannot_replace_a_file(tmp_path):
    from tlang import ShaderManager
    folder = write(tmp_path / 'shaders', {'lib/math.tlang': LIB})
    with pytest.raises(TlangDependencyError, match='lib.math'):
        ShaderManager(folder, ctx=NO_GL, version='430 core', modules={'lib.math': LIB})
