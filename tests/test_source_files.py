# -------------------------------------------------------------
# @file          test_source_files.py
# @description   How a .tlang file is read: its encoding, and what ends a line.
# @license       MIT
# -------------------------------------------------------------

from types import SimpleNamespace

import pytest

from tlang.compiler.shader_manager import ShaderManager
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.errors import TlangDependencyError, TlangSyntaxError

# for a build that fails before it links
NO_GL = SimpleNamespace(info={})


def test_a_form_feed_is_not_a_line():
    source = "// one\fstill one\u2028\n[shader('compute'), numthreads(1)]\n" + 'void k() {}\n'
    processor = ShaderProcessor('m', source)
    assert [f.name for f in processor.funcs.items if f.stage] == ['k']


def test_a_byte_order_mark_is_not_part_of_the_source(tmp_path):
    (tmp_path / 'm.tlang').write_bytes(b'\xef\xbb\xbf[include(missing)]\n')
    with pytest.raises(TlangDependencyError, match='missing'):
        ShaderManager(ctx=NO_GL, version='460 core', dir=str(tmp_path), cache=False)


def test_a_file_that_is_not_text_is_named(tmp_path):
    (tmp_path / 'm.tlang').write_bytes(b'// caf\xe9\n')
    with pytest.raises(TlangSyntaxError, match='m.*not UTF-8'):
        ShaderManager(ctx=NO_GL, version='460 core', dir=str(tmp_path), cache=False)
