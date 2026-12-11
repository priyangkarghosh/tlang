# -------------------------------------------------------------
# @file          test_attribute_errors.py
# @description   What is wrong in an attribute, or in where it is written, is an error at its line.
# @license       MIT
# -------------------------------------------------------------

import pytest

from tlang.shader_source_line import source_text
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.errors import TlangError, TlangSyntaxError
from tlang.shader_stages import ShaderStage

KERNEL = 'void k() {}\n'


def kernels(source: str) -> list[str]:
    return [f.name for f in ShaderProcessor('m', source).funcs.items if f.stage]


@pytest.mark.parametrize('source, message', [
    ("[compute(8)\n" + KERNEL, "no closing ']'"),
    ("[compute(8] // ]\n" + KERNEL, 'Unbalanced parentheses'),
    ("[compute(8)] [glsl(uint x;)\n" + KERNEL, "no closing ']'"),
    ("[compute] void f(float x);\n", 'not on a declaration'),
    ("[compute]\nvoid f(float x);\n", 'no function follows it'),
    ("[compute]\n", 'no function follows it'),
    ('[glsl(uint x;)]\n', 'no function follows it'),
    ('[compute(8)]\n[shared(uint x[4])]\n' + KERNEL, "at module scope: 'shared uint total;'"),
    ("[computee]\n" + KERNEL, "Did you mean 'compute'"),
    ('[vertex(3)]\n' + KERNEL, "unexpected argument '3'"),
    ('[compute] [vertex]\n' + KERNEL, 'already a compute stage'),
    ("[vertex]\n[in(A, out)]\n" + KERNEL, "unexpected argument 'out'"),
    ("[compute(8, 8, 8, 8)]\n" + KERNEL, "unexpected argument '8'"),
    ("[compute(8, x=4)]\n" + KERNEL, "'x' is given twice"),
    ("[compute(x=8, x=4)]\n" + KERNEL, "'x' is given twice"),
    ("float x; [compute]\n" + KERNEL, 'at the start of a line'),
    ("[extern] int X = 1; [extern] int Y = 2;\n", 'at the start of a line'),
    ("#version 460\n", 'tlang writes the #version, so remove it'),
    ('# include "math.glsl"\n', r'write \[include\(module\)\]'),
    ("/* the kernel\n[compute]\n" + KERNEL, r"^m:2: a '/\*' here never ends"),
    ('#define X "\n[compute]\n', 'no function follows it'),
    ("[include]\n", r'\[include\] takes names, as in \[include\(math\)\]'),
    ("[include()]\n", r'\[include\] takes names'),
    ("[include(module=math)]\n", r'\[include\] takes names'),
    ("[extend()]\n", r'\[extend\] takes names, as in \[extend\(int64\)\]'),
    ("[program]\n", "missing required argument 'name'"),
    ("[program('p', k)]\n" + KERNEL, "'k' needs its stage's name, as in vertex='k'"),
    ("[shader('compute')]\n" + KERNEL, r'Write the stage itself: \[compute\(8, 8\)\]'),
    ("[numthreads(8, 8, 1)]\n" + KERNEL, r'Write \[compute\(8, 8, 1\)\]'),
    ("[compute]\n[uses(A, dir='in')]\n" + KERNEL, r'Write \[in\(Name\)\] or \[out\(Name\)\]'),
])
def test_an_attribute_mistake_is_an_error_at_its_line(source, message):
    with pytest.raises(TlangError, match=message) as caught:
        ShaderProcessor('m', '\n' + source)
    assert str(caught.value).startswith(('m:2: ', 'm:3: '))


@pytest.mark.parametrize('source', [
    "[compute(8), // [ not a bracket\n glsl(uint x;)]\n" + KERNEL,
    "[compute(N[A[0]])]\n" + KERNEL,
    "[compute(8)] // a comment (\n[glsl(uint x;)]\n" + KERNEL,
])
def test_brackets_in_comments_and_nested_ones_are_fine(source):
    assert kernels(source) == ['k']


@pytest.mark.parametrize('source', [
    '/*\n[vertex]\nvoid old() {}\n*/\n[compute]\n',
    '/*\n[include(gone)]\n[unknown]\n*/\n[compute]\n',
    '#define X \\\n[unknown]\n[compute]\n',
    '/* a */ [compute] /* b */\n',
    '[compute (8, 8)]\n',
    '\f[compute]\n',
    '[compute]\n' + KERNEL + '#define X \\',
])
def test_an_attribute_is_one_whatever_comes_before_it_but_not_in_a_comment_or_a_macro(source):
    source += KERNEL * (KERNEL not in source)
    assert kernels(source) == ['k'] and not ShaderProcessor('m', source).dps


def test_a_program_may_be_given_its_name_by_keyword():
    assert list(ShaderProcessor('m', "[program(name='p', vertex='v')]\n[vertex]\nvoid v() {}\n").programs) == ['p']


def test_a_function_returning_an_array_is_one():
    processor = ShaderProcessor('m', 'float[2] pair(float x) { return float[2](x, x); }\nvoid g() {}\n')
    assert [f.name for f in processor.funcs.items] == ['pair', 'g']


@pytest.mark.parametrize('source, names', [
    ("[compute(8), glsl(uint x;)] void a() {}\n[compute(8),\n glsl(uint x;)] void b() {}\n", ['a', 'b']),
    ("void a() {}\n  [compute(8)] [glsl(uint x;)] void b()\n{\n}\n", ['b']),
])
def test_attributes_may_share_their_functions_line(source, names):
    assert kernels(source) == names


def test_a_function_on_its_attributes_line_keeps_its_text():
    entry = ShaderProcessor('m', "[vertex] void one() {\n    int x = 1;\n}\n").funcs.items[0]
    assert '#line 1 "m"\nvoid one() {\n    int x = 1;\n}\n' in source_text(entry.line_body)


@pytest.mark.parametrize('between', ['float x;', 'struct S { float a; };', '[buffer] float q[];'])
def test_only_attributes_go_between_a_function_and_its_own(between):
    with pytest.raises(TlangSyntaxError, match=r"demo:1: \[compute\] goes just before 'f'"):
        ShaderProcessor('demo', f'[compute(8)]\n{between}\nvoid f() {{}}\n')


def test_comments_directives_and_attributes_may_go_between():
    source = '[compute(8)]\n// hi\n[glsl(\n  uniform float q;\n)]\n#define A 1\nvoid\nf() {}\n'
    assert ShaderProcessor('demo', source).funcs.items[0].stage is ShaderStage.COMP
