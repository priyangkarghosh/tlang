# -------------------------------------------------------------
# @file          test_link_order.py
# @description   An entry point is given the functions it calls, of any module, each after those that it
#                calls itself. One named like a GLSL function gives a warning.
# -------------------------------------------------------------

import logging
import struct

import pytest

from tlang.compiler.call_graph import CallGraph
from tlang.compiler.shader_processor import ShaderProcessor
from tlang.errors import TlangAttributeError
from tlang.frontend.function_manager import FunctionDef
from tlang.shader_source_line import source_text


DOWNSTREAM_SRC = """\
layout(std430) buffer Out { float result; };

void mergeRadiance(inout float acc, float v) { acc += v; }
float getVolume(float x) { return x * 2.0; }
void extendRay(inout float acc, float x) {
    float v = getVolume(x);
    mergeRadiance(acc, v);
}

[compute(1)]
void hrc_extend() {
    float acc = 1.0;
    extendRay(acc, 3.0);
    result = acc;
}
"""


def _order(src: str, entry: str) -> list[str]:
    return [f.name for f in _linked({'m': src}, entry)]


def _linked(sources: dict[str, str], entry: str) -> list[FunctionDef]:
    """What `entry` of the last module is given. Each module includes those before it."""
    modules = {name: ShaderProcessor(name, src) for name, src in sources.items()}
    names = list(modules)
    calls = CallGraph(
        {name: p.funcs.items for name, p in modules.items()},
        {name: source_text(p.src_map) for name, p in modules.items()},
        lambda name: names[:names.index(name) + 1],
    )
    return calls.linked(modules[names[-1]].funcs.keyed_items[entry][0], names[-1])


# ---------------------------------------------------------------------------
# GL-free: ordering
# ---------------------------------------------------------------------------

def test_callees_come_before_their_caller():
    order = _order(DOWNSTREAM_SRC, 'hrc_extend')
    assert order.index('getVolume') < order.index('extendRay')
    assert order.index('mergeRadiance') < order.index('extendRay')


def test_independent_helpers_keep_source_order():
    src = """\
float a() { return 1.0; }
float b() { return 2.0; }
float c() { return 3.0; }

[compute(1)]
void cs() { float x = c() + a() + b(); }
"""
    assert _order(src, 'cs') == ['a', 'b', 'c']


def test_a_caller_defined_first_in_the_file_still_waits_for_its_callee():
    src = """\
float outer() { return inner() + 1.0; }
float inner() { return 2.0; }

[compute(1)]
void cs() { float x = outer(); }
"""
    assert _order(src, 'cs') == ['inner', 'outer']


def test_a_call_inside_a_comment_is_not_a_dependency():
    src = """\
float a() { return 1.0; /* b() */ }
float b() { return 2.0; }

[compute(1)]
void cs() { float x = a() + b(); }
"""
    assert _order(src, 'cs') == ['a', 'b']


ENTRY = "[compute(1)]\nvoid cs() "


def test_a_helper_comes_with_those_it_calls():
    src = 'float a() { return 1.0; }\nfloat b() { return a(); }\nfloat c() { return 2.0; }\n'
    assert _order(src + ENTRY + '{ float x = b(); }', 'cs') == ['a', 'b']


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


def test_an_include_s_function_comes_with_those_it_calls():
    lib = 'float a() { return 1.0; }\nfloat b() { return a(); }\nfloat c() { return 2.0; }\n'
    assert [(f.module, f.name) for f in _linked({'lib': lib, 'm': ENTRY + '{ float x = b(); }'}, 'cs')] == \
        [('lib', 'a'), ('lib', 'b')]


def test_a_call_prefers_its_own_module():
    lib, own = 'float a(float x) { return x; }\nfloat a(vec2 v) { return v.x; }\n', 'float a(float y) { return y; }\n'
    found = _linked({'lib': lib, 'm': own + ENTRY + '{ float x = a(1.0) + a(vec2(1.0)); }'}, 'cs')
    assert [(f.module, f.params) for f in found] == [('lib', 'vec2 v'), ('m', 'float y')]


def test_two_that_are_reached_cannot_have_one_signature():
    lib, other = 'float a(float x) { return x; }\nfloat b() { return a(1.0); }\n', 'float a(float y) { return y; }\n'
    with pytest.raises(TlangAttributeError, match=r"'a\(float\)' is defined twice: at lib:1 and at m:1"):
        _linked({'lib': lib, 'm': other + ENTRY + '{ float x = a(1.0) + b(); }'}, 'cs')
    with pytest.raises(TlangAttributeError, match=r"at lib:1 and at m:1"):
        _linked({'lib': other, 'm': other, 'n': ENTRY + '{ float x = a(1.0); }'}, 'cs')

    # one that isn't reached is no matter
    assert [f.module for f in _linked({'lib': lib, 'm': other + ENTRY + '{ float x = a(1.0); }'}, 'cs')] == ['m']


def test_a_stage_cannot_be_called():
    with pytest.raises(TlangAttributeError, match="^m:4: 'b' calls 'a', which is a stage"):
        _order('[compute]\nvoid a() {}\n[compute]\nvoid b() { a(); }\n', 'b')


def test_a_function_and_a_uniform_may_have_a_stages_name():
    src = 'uniform float b;\nfloat a(float x) { return x; }\n[compute]\nvoid a() {}\n'
    assert _order(src + '[compute]\nvoid b() { float x = a(b); }\n', 'b') == ['a']


def test_an_include_does_not_call_back():
    lib = 'float b() { return mix(1.0, 2.0, 0.5); }\n'
    own = 'float mix(float x, float y, float z) { return 0.0; }\n'
    assert [f.name for f in _linked({'lib': lib, 'm': own + ENTRY + '{ float x = b(); }'}, 'cs')] == ['b']

    # GLSL's own is still the one it sees
    both = own + ENTRY + '{ float x = mix(1.0, 2.0, 0.5) + b(); }'
    assert [f.name for f in _linked({'lib': lib, 'm': both}, 'cs')] == ['b', 'mix']


def test_those_inside_an_if_are_all_linked():
    src = '#ifdef A\nfloat a() { return 1.0; }\n#else\nfloat a() { return 2.0; }\n#endif\n'
    assert _order(src + ENTRY + '{ float x = a(); }', 'cs') == ['a', 'a']


def _warnings(caplog, src: str) -> list[str]:
    caplog.clear()
    with caplog.at_level(logging.WARNING, 'tlang.compiler.call_graph'): _order(src, 'cs')
    return [r.getMessage() for r in caplog.records]


def test_a_helper_named_like_a_glsl_function_gives_one_warning(caplog):
    src = 'float mix(float x) { return x; }\nfloat a() { return mix(1.0); }\n'
    call = ENTRY + '{ float x = a() + mix(1.0); }'
    warning, = _warnings(caplog, src + call)
    assert warning.startswith("m:1: 'mix' is used instead of GLSL's own")


def test_no_warning_about_one_that_is_not_called(caplog):
    assert _warnings(caplog, 'float mix(float x) { return x; }\n' + ENTRY + '{}') == []


# ---------------------------------------------------------------------------
# GL: they compile and compute
# ---------------------------------------------------------------------------

@pytest.mark.gl
def test_they_compute(gl_ctx, build_manager, make_shader_dir):
    kernel = build_manager(make_shader_dir({'hrc.tlang': DOWNSTREAM_SRC}))['hrc'].kernels['hrc_extend']
    out = gl_ctx.buffer(reserve=4)
    kernel.bind(Out=out)
    kernel.dispatch(1)
    assert struct.unpack('f', out.read())[0] == pytest.approx(7.0)
    out.release()


@pytest.mark.gl
def test_a_helper_replaces_the_glsl_function_it_is_named_like(gl_ctx, build_manager, make_shader_dir):
    src = 'layout(std430) buffer Out { float result; };\n' \
          'float min(float a, float b) { return 5.0; }\n' + ENTRY + '{ result = min(1.0, 2.0); }'
    kernel = build_manager(make_shader_dir({'m.tlang': src}))['m'].kernels['cs']
    out = gl_ctx.buffer(reserve=4)
    kernel.bind(Out=out)
    kernel.dispatch(1)
    assert struct.unpack('f', out.read())[0] == 5.0
    out.release()


@pytest.mark.gl
@pytest.mark.parametrize('fast', [False, True])
def test_one_inside_an_if_is_as_the_if_says(gl_ctx, build_manager, make_shader_dir, fast):
    lib = '#ifndef LIB\n#define LIB\nfloat twice(float x) { return 2.0 * x; }\n#endif\n'
    src = '[include(lib)]\nlayout(std430) buffer Out { float result; };\n' + '#define FAST\n' * fast + \
        '#ifdef FAST\nfloat a() { return twice(1.0); }\n#else\nfloat a() { return twice(2.0); }\n#endif\n'
    files = make_shader_dir({'lib.tlang': lib, 'm.tlang': src + ENTRY + '{ result = a(); }'})
    kernel = build_manager(files)['m'].kernels['cs']
    out = gl_ctx.buffer(reserve=4)
    kernel.bind(Out=out)
    kernel.dispatch(1)
    assert struct.unpack('f', out.read())[0] == (2.0 if fast else 4.0)
    out.release()
