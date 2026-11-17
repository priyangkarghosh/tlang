# -------------------------------------------------------------
# @file          test_link_order.py
# @description   `[link(...)]` helpers are emitted callees-before-callers, whatever order the
#                attributes list them in; source order breaks ties. [link] is not transitive:
#                a linked helper calling an unlinked one raises the located "never emitted"
#                diagnostic naming the helper that makes the call.
# -------------------------------------------------------------

import struct

import pytest

from tlang.compiler.shader import Shader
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
    fn = proc.funcs.keyed_items[entry][0]
    return [f.name for f in Shader._dependency_order(fn.links)]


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


# ---------------------------------------------------------------------------
# GL: the downstream shape compiles and computes, and the non-transitive diagnostic
# ---------------------------------------------------------------------------

@pytest.mark.gl
def test_downstream_link_order_compiles_and_dispatches(gl_ctx, build_manager, make_shader_dir):
    d = make_shader_dir({'hrc.tlang': DOWNSTREAM_SRC})
    kernel = build_manager(d).get_shader('hrc').get_kernel('hrc_extend')
    out = gl_ctx.buffer(reserve=4)
    kernel.bind_ssbo('Out', out)
    kernel.dispatch(1)
    assert struct.unpack('f', out.read())[0] == pytest.approx(7.0)
    out.release()


@pytest.mark.gl
def test_unlinked_callee_of_a_linked_helper_names_the_helper_and_the_fix(build_manager, make_shader_dir):
    """[link] is not transitive: `getVolume` is called by the linked `extendRay` but not linked
    itself. The diagnostic names who calls it and which [link] to add, before the driver runs."""
    src = DOWNSTREAM_SRC.replace("link('extendRay'), link('getVolume'), link('mergeRadiance')",
                                 "link('extendRay'), link('mergeRadiance')")
    d = make_shader_dir({'hrc.tlang': src})
    with pytest.raises(TlangAttributeError) as exc_info:
        build_manager(d)
    msg = str(exc_info.value)
    assert "'extendRay' (linked into 'hrc_extend') calls 'getVolume'" in msg
    assert "[link('getVolume')] on 'hrc_extend'" in msg
    assert 'C1503' not in msg
