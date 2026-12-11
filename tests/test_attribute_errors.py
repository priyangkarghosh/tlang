# -------------------------------------------------------------
# @file          test_attribute_errors.py
# @description   What is wrong in an attribute, or in where it is written, is an error at its line.
# @license       MIT
# -------------------------------------------------------------

import pytest

from tlang.shader_source_line import source_text
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.errors import TlangError

KERNEL = 'void k() {}\n'


def kernels(source: str) -> list[str]:
    return [f.name for f in ShaderProcessor('m', source).funcs.items if f.stage]


@pytest.mark.parametrize('source, message', [
    ("[shader('compute'), numthreads(8)\n" + KERNEL, "no closing ']'"),
    ("[shader('compute'] // ]\n" + KERNEL, 'Unbalanced parentheses'),
    ("[shader('compute')] [numthreads(8)\n" + KERNEL, "no closing ']'"),
    ("[shader('compute')] void f(float x);\n", 'not on a declaration'),
    ("[shader('compute')]\nvoid f(float x);\n", 'no function follows it'),
    ("[shader('compute')]\n", 'no function follows it'),
    ('[numthreads(8)]\n', 'no function follows it'),
    ("[shader('computee')]\n" + KERNEL, 'Unknown shader stage'),
    ("[shader('vertex')]\n[uses(A, out)]\n" + KERNEL, "unexpected argument 'out'"),
    ("[shader('compute'), numthreads(8, 8, 8, 8)]\n" + KERNEL, "unexpected argument '8'"),
])
def test_an_attribute_mistake_is_an_error_at_its_line(source, message):
    with pytest.raises(TlangError, match=message) as caught:
        ShaderProcessor('m', '\n' + source)
    assert str(caught.value.location) in ('m:2', 'm:3')


@pytest.mark.parametrize('source', [
    "[shader('compute'), // [ not a bracket\n numthreads(8)]\n" + KERNEL,
    "[shader('compute'), numthreads(N[A[0]])]\n" + KERNEL,
    "[shader('compute')] // a comment (\n[numthreads(8)]\n" + KERNEL,
])
def test_brackets_in_comments_and_nested_ones_are_fine(source):
    assert kernels(source) == ['k']


def test_a_function_returning_an_array_is_one():
    processor = ShaderProcessor('m', 'float[2] pair(float x) { return float[2](x, x); }\nvoid g() {}\n')
    assert [f.name for f in processor.funcs.items] == ['pair', 'g']


@pytest.mark.parametrize('source, names', [
    ("[shader('compute'), numthreads(8)] void a() {}\n[shader('compute'),\n numthreads(8)] void b() {}\n", ['a', 'b']),
    ("void a() {}\n  [shader('compute')] [numthreads(8)] void b()\n{\n}\n", ['b']),
])
def test_attributes_may_share_their_functions_line(source, names):
    assert kernels(source) == names


def test_a_function_on_its_attributes_line_keeps_its_text():
    entry = ShaderProcessor('m', "[shader('vertex')] void one() {\n    int x = 1;\n}\n").funcs.items[0]
    assert '#line 1 "m"\nvoid one() {\n    int x = 1;\n}\n' in source_text(entry.line_body)
