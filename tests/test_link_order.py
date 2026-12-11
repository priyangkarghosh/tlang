# -------------------------------------------------------------
# @file          test_link_order.py
# @description   An entry point is given the private functions it calls, each after those that it
#                calls itself. One named like a GLSL function gives a warning.
# -------------------------------------------------------------

import logging
import struct

import pytest

from tlang.compiler.call_graph import CallGraph
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.errors import TlangAttributeError


DOWNSTREAM_SRC = """\
layout(std430) buffer Out { float result; };

void mergeRadiance(inout float acc, float v) { acc += v; }
float getVolume(float x) { return x * 2.0; }
void extendRay(inout float acc, float x) {
    float v = getVolume(x);
    mergeRadiance(acc, v);
}

[shader('compute'), numthreads(1, 1, 1)]
[link('extendRay'), link('getVolume'), link('mergeRadiance')]
void hrc_extend() {
    float acc = 1.0;
    extendRay(acc, 3.0);
    result = acc;
}
"""


def _order(src: str, entry: str) -> list[str]:
    proc = ShaderProcessor('m', src)
    calls = CallGraph('m', proc.funcs.items, src)
    return [f.name for f in calls.linked(proc.funcs.keyed_items[entry][0])]


# ---------------------------------------------------------------------------
# GL-free: ordering
# ---------------------------------------------------------------------------

def test_callees_come_before_their_caller():
    order = _order(DOWNSTREAM_SRC, 'hrc_extend')
    assert order.index('getVolume') < order.index('extendRay')
    assert order.index('mergeRadiance') < order.index('extendRay')


def test_independent_helpers_keep_source_order_whatever_the_link_order():
    src = """\
float a() { return 1.0; }
float b() { return 2.0; }
float c() { return 3.0; }

[shader('compute'), numthreads(1, 1, 1)]
[link('c'), link('a'), link('b')]
void cs() { float x = a() + b() + c(); }
"""
    assert _order(src, 'cs') == ['a', 'b', 'c']


def test_a_caller_defined_first_in_the_file_still_waits_for_its_callee():
    src = """\
float outer() { return inner() + 1.0; }
float inner() { return 2.0; }

[shader('compute'), numthreads(1, 1, 1)]
[link('outer'), link('inner')]
void cs() { float x = outer(); }
"""
    assert _order(src, 'cs') == ['inner', 'outer']


def test_a_call_inside_a_comment_is_not_a_dependency():
    src = """\
float a() { return 1.0; /* b() */ }
float b() { return 2.0; }

[shader('compute'), numthreads(1, 1, 1)]
[link('b'), link('a')]
void cs() { float x = a() + b(); }
"""
    assert _order(src, 'cs') == ['a', 'b']


ENTRY = "[shader('compute'), numthreads(1, 1, 1)]\nvoid cs() "


def test_a_helper_and_those_it_calls_need_no_link():
    src = 'float a() { return 1.0; }\nfloat b() { return a(); }\nfloat c() { return 2.0; }\n'
    assert _order(src + ENTRY + '{ float x = b(); }', 'cs') == ['a', 'b']


def test_a_link_to_what_nothing_calls_is_kept():
    src = "float a() { return 1.0; }\n[link('a')]\n" + ENTRY + '{}'
    assert _order(src, 'cs') == ['a']


def test_every_overload_comes_before_its_caller():
    src = 'float b() { return a(1) + a(1.0); }\nfloat a(int x) { return 1.0; }\n' \
          'float a(float x) { return a(int(x)); }\n'
    assert _order(src + ENTRY + '{ float x = b(); }', 'cs') == ['a', 'a', 'b']


@pytest.mark.parametrize('src', [
    '#define TWICE(x) (helper(x) * 2.0)\nfloat helper(float x) { return x; }\n' + ENTRY + '{ float x = TWICE(1.0); }',
    'float helper(float x) { return x; }\n#define F helper\n#define G(x) F(x)\n' + ENTRY + '{ float x = G(1.0); }',
    'float helper(float x) { return x; }\n' + ENTRY + '{\n#define F(x) helper(x)\nfloat x = F(1.0); }',
], ids=['in a macro', 'in a macro of a macro', 'in a macro of the function'])
def test_a_call_in_a_macro_counts(src):
    assert _order(src, 'cs') == ['helper']


def test_an_unused_macro_links_nothing():
    src = '#define F(x) helper(x)\nfloat helper(float x) { return x; }\n' + ENTRY + '{}'
    assert _order(src, 'cs') == []


def test_an_exported_function_is_not_linked():
    src = '[export]\nfloat a() { return 1.0; }\nfloat b() { return a(); }\n'
    assert _order(src + ENTRY + '{ float x = a() + b(); }', 'cs') == ['b']


def test_an_exported_function_cannot_call_a_private_one():
    # even if another function makes the entry point link it
    src = 'float a() { return 1.0; }\n[export]\nfloat b() { return a(); }\n'
    with pytest.raises(TlangAttributeError, match=r"m:1: 'b' is exported and calls 'a'"):
        _order(src + ENTRY + '{ float x = a() + b(); }', 'cs')


def test_a_function_inside_an_if_is_not_linked_by_itself():
    src = '#ifdef A\nfloat a() { return 1.0; }\n#else\nfloat a() { return 2.0; }\n#endif\n'
    with pytest.raises(TlangAttributeError, match=r"m:2: 'cs' calls 'a', which is inside an #if"):
        _order(src + ENTRY + '{ float x = a(); }', 'cs')


def _warnings(caplog, src: str) -> list[str]:
    caplog.clear()
    with caplog.at_level(logging.WARNING, 'tlang.compiler.call_graph'): _order(src, 'cs')
    return [r.getMessage() for r in caplog.records]


def test_a_helper_named_like_a_glsl_function_gives_one_warning(caplog):
    src = 'float mix(float x) { return x; }\nfloat a() { return mix(1.0); }\n'
    call = ENTRY + '{ float x = a() + mix(1.0); }'
    warning, = _warnings(caplog, src + call)
    assert warning.startswith("m:1: 'mix' is used instead of GLSL's own")


@pytest.mark.parametrize('src', [
    'float mix(float x) { return x; }\n' + ENTRY + '{}',
    '[export]\nfloat mix(float x) { return x; }\n' + ENTRY + '{ float x = mix(1.0); }',
    "float mix(float x) { return x; }\n[link('mix')]\n" + ENTRY + '{ float x = mix(1.0); }',
], ids=['not called', 'exported', 'linked'])
def test_no_warning_about_one_that_is_meant(caplog, src):
    assert _warnings(caplog, src) == []


# ---------------------------------------------------------------------------
# GL: they compile and compute
# ---------------------------------------------------------------------------

@pytest.mark.gl
@pytest.mark.parametrize('links', ['', "[link('extendRay')]", "[link('mergeRadiance'), link('extendRay'), link('getVolume')]"])
def test_links_are_optional(gl_ctx, build_manager, make_shader_dir, links):
    src = DOWNSTREAM_SRC.replace("[link('extendRay'), link('getVolume'), link('mergeRadiance')]", links)
    kernel = build_manager(make_shader_dir({'hrc.tlang': src})).get_shader('hrc').get_kernel('hrc_extend')
    out = gl_ctx.buffer(reserve=4)
    kernel.bind(Out=out)
    kernel.dispatch(1)
    assert struct.unpack('f', out.read())[0] == pytest.approx(7.0)
    out.release()


@pytest.mark.gl
def test_a_helper_replaces_the_glsl_function_it_is_named_like(gl_ctx, build_manager, make_shader_dir):
    src = 'layout(std430) buffer Out { float result; };\n' \
          'float min(float a, float b) { return 5.0; }\n' + ENTRY + '{ result = min(1.0, 2.0); }'
    kernel = build_manager(make_shader_dir({'m.tlang': src})).get_shader('m').get_kernel('cs')
    out = gl_ctx.buffer(reserve=4)
    kernel.bind(Out=out)
    kernel.dispatch(1)
    assert struct.unpack('f', out.read())[0] == 5.0
    out.release()
