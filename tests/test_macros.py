# -------------------------------------------------------------
# @file          test_macros.py
# @description   Preprocessor lines: what a macro names counts as used, and one over several lines stays whole.
# @license       MIT
# -------------------------------------------------------------

import pytest

from tlang.compiler.dead_code import (
    find_missing_export_calls, remove_dead_blocks, remove_dead_functions, remove_dead_opaque,
)
from tlang.shader_source_line import source_text
from tlang.compiler.shader_processor import ShaderProcessor

BLOCK = 'layout(std430) buffer Data { uint data[]; };\n'
SAMPLER = 'uniform sampler2D tex;\n'
HELPER = 'float square(float x) { return x * x; }\n'


def stripped(src: str) -> str:
    return remove_dead_opaque(remove_dead_blocks(remove_dead_functions(src)))


@pytest.mark.parametrize('define, used', [
    ('#define GET(i) data[i]\n', 'GET(0) = 1u;'),
    ('#define RAW data\n#define GET(i) RAW[i]\n', 'GET(0) = 1u;'),
    ('#  define GET(i) \\\n    data[i]\n', 'GET(0) = 1u;'),
    ('#define TEX(uv) texture(tex, uv)\n', 'vec4 c = TEX(vec2(0));'),
    ('#define SQ(x) square(x)\n', 'float y = SQ(2.0);'),
])
def test_what_a_used_macro_names_is_kept(define, used):
    out = stripped(f'{define}{BLOCK}{SAMPLER}{HELPER}void main() {{ {used} }}\n')
    kept = [BLOCK.strip() in out, SAMPLER.strip() in out, HELPER.strip() in out]
    assert kept == ['data' in define, 'tex,' in define, 'square' in define]


def test_what_only_an_unused_macro_names_is_stripped():
    out = stripped(f'#define GET(i) data[i]\n#define TEX(uv) texture(tex, uv)\n{BLOCK}{SAMPLER}void main() {{}}\n')
    assert 'buffer' not in out and 'sampler2D' not in out


def test_a_macro_is_not_a_missing_function():
    src = '#define saturate(x) clamp(x, 0.0, 1.0)\nvoid main() { float y = saturate(2.0); }\n'
    assert 'saturate' not in find_missing_export_calls(src)


def test_a_function_a_macro_defines_stays_in_the_macro():
    src = '#define DEFINE(name) \\\nfloat name(float x) { \\\n    return x; }  // included\nDEFINE(foo)\n'
    processor = ShaderProcessor('m', src)
    assert processor.funcs.items == []
    assert '\n'.join(src.split('\n')) in source_text(processor.module)
    assert remove_dead_functions(src + 'void main() {}\n').startswith(src)


def test_an_apostrophe_in_a_directive_hides_nothing():
    processor = ShaderProcessor('m', "#error can't\n[shader('compute'), numthreads(1)]\nvoid k() {}\n")
    assert [f.name for f in processor.funcs.items] == ['k']
