# -------------------------------------------------------------
# @file          test_precompile_extern.py
# @description   Tests for `[extern(precompile=[...])]`: a variant-axis form
#                of the host-supplied constant declared by `[extern]` (see
#                test_extern_constants.py). Unlike a plain `[extern]`, it has
#                NO default/plain artifact at all -- it never consults
#                `constants={...}`, and there is no uniform fallback. Instead
#                `ShaderManager` builds one fully independent, `const`-
#                specialised `Shader` per listed value (and, for a module
#                declaring more than one axis, the full cross product of
#                every axis's values -- there is no partially-resolved
#                module text to fall back to) -- all of this happens EAGERLY
#                at ordinary build time; there is no on-demand/lazy compile
#                step and nothing extra is retained afterward.
#                `shaders.module[value]` has one of those
#                precompiled variants; selecting a value for EVERY axis a
#                module declares is mandatory for every kernel in it, even
#                one that doesn't reference that particular constant --
#                a kernel without a value, or a value outside the declared
#                list, is a build-time-shaped error naming the constant, the
#                module, and the permitted values, never a silent fallback.
#
#                GL-free except the `@pytest.mark.gl` tests, which are the
#                ones that actually matter for this feature: each precompiled
#                variant must produce the value its own source literally
#                says via a real dispatch with readback (a variant that
#                computes something different is the failure mode this
#                guards against, more important than raw speed); and every
#                variant must keep the same buffers/bindings (verified:
#                `kernel.bindings` equal across every precompiled value).
# -------------------------------------------------------------

import struct

import pytest

from tlang.errors import TlangAttributeError, TlangError
from tlang.compiler.shader_processor import ShaderProcessor


def _processor(name: str, src: str, strict: bool = True) -> ShaderProcessor:
    return ShaderProcessor(name, src, strict=strict)


def _text(proc: ShaderProcessor) -> str:
    return ''.join(line.data for line in proc.src_map.values())


# ---------------------------------------------------------------------------
# GL-free: parsing and resolution mechanics
# ---------------------------------------------------------------------------

def test_precompile_extern_emits_nothing_by_default():
    """No `uniform`, no `const` -- a precompile-axis extern has no default
    artifact at all; `resolve_externs` leaves its placeholder line blank."""
    proc = _processor('demo', "[extern(precompile=[1, 2, 4])] int mode;\n")
    proc.resolve_externs({})
    text = _text(proc)
    assert 'uniform' not in text
    assert 'mode' not in text


def test_precompile_extern_ignores_the_constants_dict_entirely():
    """`constants={...}` resolves a plain [extern]; it must never resolve a
    precompile-axis one -- there's nothing for it to resolve to here."""
    proc = _processor('demo', "[extern(precompile=[1, 2, 4])] int mode;\n")
    proc.resolve_externs({'mode': 99})
    assert '99' not in _text(proc)


def test_externs_reflects_the_precompile_list_before_any_variant_is_built():
    proc = _processor('demo', "[extern(precompile=[1, 2, 4])] int mode;\n")
    decl = proc.externs['mode']
    assert decl.precompile == (1, 2, 4)
    assert decl.resolved is False
    assert decl.value is None


def test_extern_without_precompile_has_an_empty_precompile_list():
    proc = _processor('demo', "[extern] int BLOCK_SIZE;\n")
    assert proc.externs['BLOCK_SIZE'].precompile == ()


def test_precompile_with_a_default_is_rejected():
    with pytest.raises(TlangAttributeError) as exc_info:
        _processor('demo', "[extern(precompile=[1, 2])] int mode = 3;\n")
    msg = str(exc_info.value)
    assert 'mode' in msg
    assert 'default' in msg


def test_unknown_extern_positional_argument_rejected():
    with pytest.raises(TlangAttributeError) as exc_info:
        _processor('demo', "[extern(bogus)] int X;\n")
    assert 'bogus' in str(exc_info.value)


def test_unknown_extern_keyword_argument_rejected():
    with pytest.raises(TlangAttributeError) as exc_info:
        _processor('demo', "[extern(oops=1)] int X;\n")
    assert 'oops' in str(exc_info.value)


def test_malformed_precompile_list_names_the_constant():
    with pytest.raises(TlangAttributeError) as exc_info:
        _processor('demo', "[extern(precompile=[1, x, 3])] int X;\n")
    assert 'X' in str(exc_info.value)


def test_empty_precompile_list_rejected():
    with pytest.raises(TlangAttributeError) as exc_info:
        _processor('demo', "[extern(precompile=[])] int X;\n")
    assert 'X' in str(exc_info.value)


def test_wrong_type_in_precompile_list_names_the_constant_and_type():
    with pytest.raises(TlangAttributeError) as exc_info:
        _processor('demo', "[extern(precompile=[1, 2])] bool flag;\n")
    msg = str(exc_info.value)
    assert 'flag' in msg
    assert 'bool' in msg


# ---------------------------------------------------------------------------
# GL: the mechanism that actually matters -- real dispatch, real readback,
# and the "selection is mandatory, no fallback" contract
# ---------------------------------------------------------------------------

# A single axis -- the common case, and the one every identity/binding/error
# test below exercises. `stabilizing` picks which buffer's element 0 lands
# in `Out`; each precompiled variant must produce exactly what its own
# baked-in value says, which is the real correctness question for this
# feature (tlang's DCE keeps both arms of the select in every variant, since
# it's textual, not constant-folding).
ONE_AXIS_SRC = """\
layout(std430) buffer Positions { vec4 ptcPositions[]; };
layout(std430) buffer Predicted { vec4 ptcPredictedPositions[]; };
layout(std430) buffer Out { vec4 outPositions[]; };

[extern(precompile=[false, true])] bool stabilizing;

[compute(1)]
void cs_solve() {
    outPositions[0] = stabilizing ? ptcPositions[0] : ptcPredictedPositions[0];
}
"""

# A second, independent axis with a restricted numeric set -- used only for
# the "value outside the list"/"undeclared name" errors, where a bool's
# full value space (precompile=[false, true]) can't demonstrate "outside
# the list" at all.
MODE_AXIS_SRC = """\
layout(std430) buffer Out { uint data[]; };

[extern(precompile=[1, 2, 4])] int mode;

[compute(1)]
void cs_mode() {
    data[0] = uint(mode);
}
"""

# Two axes in one module -- proves the cross-product requirement: a module
# declaring more than one precompile axis has no way to resolve just one of
# them (there's no fallback for the other), so EVERY combination of every
# axis's values must be selected together.
TWO_AXIS_SRC = """\
layout(std430) buffer Out { uint data[]; };

[extern(precompile=[1, 2])] int mode;
[extern(precompile=[false, true])] bool flag;

[compute(1)]
void cs_two() {
    data[0] = flag ? uint(mode) : 0u;
}
"""


def _read_vec4(buf) -> tuple:
    return struct.unpack('4f', buf.read(16))


def _read_u32(buf) -> int:
    (value,) = struct.unpack('I', buf.read(4))
    return value


@pytest.fixture(scope='module')
def one_axis_shader(gl_ctx, tmp_path_factory):
    from tlang import ShaderManager

    d = tmp_path_factory.mktemp('one_axis')
    (d / 'demo.tlang').write_text(ONE_AXIS_SRC, encoding='utf-8')
    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d))
    return sm.demo


@pytest.fixture(scope='module')
def mode_axis_shader(gl_ctx, tmp_path_factory):
    from tlang import ShaderManager

    d = tmp_path_factory.mktemp('mode_axis')
    (d / 'demo.tlang').write_text(MODE_AXIS_SRC, encoding='utf-8')
    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d))
    return sm.demo


@pytest.fixture(scope='module')
def two_axis_shader(gl_ctx, tmp_path_factory):
    from tlang import ShaderManager

    d = tmp_path_factory.mktemp('two_axis')
    (d / 'demo.tlang').write_text(TWO_AXIS_SRC, encoding='utf-8')
    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d))
    return sm.demo


def _make_buffers(gl_ctx):
    pos = gl_ctx.buffer(struct.pack('4f', 1.0, 2.0, 3.0, 4.0))
    pred = gl_ctx.buffer(struct.pack('4f', 10.0, 20.0, 30.0, 40.0))
    out = gl_ctx.buffer(reserve=16)
    return pos, pred, out


@pytest.mark.gl
def test_module_with_no_precompile_axis_is_unaffected(gl_ctx, tmp_path_factory):
    from tlang import ShaderManager

    src = (
        "layout(std430) buffer Out { uint data[]; };\n"
        "[compute(1)]\n"
        "void cs_plain() { data[0] = 7u; }\n"
    )
    d = tmp_path_factory.mktemp('no_axis')
    (d / 'demo.tlang').write_text(src, encoding='utf-8')
    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d))
    shader = sm['demo']
    kernel = shader.kernels['cs_plain']
    buf = gl_ctx.buffer(reserve=4)
    kernel.bind(Out=buf)
    kernel.dispatch(1, 1, 1)
    assert _read_u32(buf) == 7


@pytest.mark.gl
def test_a_kernel_with_no_value_raises_naming_the_constant_and_permitted_values(gl_ctx, one_axis_shader):
    """A module declaring a precompile axis has no default artifact -- every
    kernel in it must fail loudly, naming the constant and what it will accept."""
    with pytest.raises(AttributeError) as exc_info:
        one_axis_shader.cs_solve
    msg = str(exc_info.value)
    assert 'stabilizing' in msg
    assert 'False' in msg and 'True' in msg


@pytest.mark.gl
def test_each_precompiled_variant_computes_its_own_baked_in_value(gl_ctx, one_axis_shader):
    """The correctness question that matters most: a variant computing
    something OTHER than what its own baked-in value says. Both variants
    are checked against real dispatch + readback."""
    pos, pred, out_true = _make_buffers(gl_ctx)
    _, _, out_false = _make_buffers(gl_ctx)

    true_kernel = one_axis_shader[True].cs_solve
    true_kernel.bind(Positions=pos)
    true_kernel.bind(Predicted=pred)
    true_kernel.bind(Out=out_true)
    true_kernel.dispatch(1, 1, 1)
    assert _read_vec4(out_true) == pytest.approx((1.0, 2.0, 3.0, 4.0))

    false_kernel = one_axis_shader[False].cs_solve
    false_kernel.bind(Positions=pos)
    false_kernel.bind(Predicted=pred)
    false_kernel.bind(Out=out_false)
    false_kernel.dispatch(1, 1, 1)
    assert _read_vec4(out_false) == pytest.approx((10.0, 20.0, 30.0, 40.0))


@pytest.mark.gl
def test_indexing_returns_the_identical_precompiled_kernel_every_time(gl_ctx, one_axis_shader):
    k1 = one_axis_shader[True].cs_solve
    k2 = one_axis_shader[True].cs_solve
    assert k1 is k2


@pytest.mark.gl
def test_value_not_in_the_precompiled_list_raises_naming_the_set(gl_ctx, mode_axis_shader):
    """No on-demand fallback: `mode=3` was never precompiled (only 1, 2, 4
    were), so this must raise -- not silently compile a new variant."""
    with pytest.raises(KeyError) as exc_info:
        mode_axis_shader[3]
    msg = str(exc_info.value)
    assert 'mode' in msg
    assert '3' in msg
    assert '1' in msg and '2' in msg and '4' in msg  # names the precompiled set


@pytest.mark.gl
def test_variants_are_binding_compatible(gl_ctx, one_axis_shader):
    """Both arms of `stabilizing ? ... : ...` stay in the artifact regardless
    of the precompiled value (tlang's DCE is textual, not constant-folding),
    so every variant declares the same buffers -- `bind()` needs no
    per-variant re-keying."""
    true_kernel = one_axis_shader[True].cs_solve
    false_kernel = one_axis_shader[False].cs_solve

    assert set(true_kernel.bindings) == {'Positions', 'Predicted', 'Out'}
    assert true_kernel.bindings == false_kernel.bindings


@pytest.mark.gl
def test_two_axis_module_requires_both_values_together(gl_ctx, two_axis_shader):
    """A module declaring TWO precompile axes has no way to resolve just
    one -- every combination of every axis's declared values is what gets
    built (the cross product), so a caller must supply both at once."""
    # missing one of the two axes -> error naming the missing one
    with pytest.raises(KeyError) as exc_info:
        two_axis_shader[1]
    msg = str(exc_info.value)
    assert 'flag' in msg

    # both supplied together -> a real, correct precompiled kernel
    kernel = two_axis_shader[2, True].cs_two
    buf = gl_ctx.buffer(reserve=4)
    kernel.bind(Out=buf)
    kernel.dispatch(1, 1, 1)
    assert _read_u32(buf) == 2

    kernel_off = two_axis_shader[2, False].cs_two
    buf_off = gl_ctx.buffer(reserve=4)
    kernel_off.bind(Out=buf_off)
    kernel_off.dispatch(1, 1, 1)
    assert _read_u32(buf_off) == 0


# ---------------------------------------------------------------------------
# including a module that is precompiled
# ---------------------------------------------------------------------------

LIB_SRC = '''\
[extern(precompile=[1, 2])] int mode;
int scaled(int x) { return x * mode; }
int plain(int x) { return x + 1; }
'''
USER_SRC = '''\
[include(lib)]
[buffer] int got[];
[compute(1)] void k() { got[0] = %s; }
'''


@pytest.mark.gl
@pytest.mark.parametrize('use, at', [('mode', 'user:3'), ('scaled(3)', 'lib:2')])
def test_a_precompiled_constant_of_an_include_is_refused_where_it_is_used(
    build_manager, make_shader_dir, use, at,
):
    with pytest.raises(TlangError) as raised:
        build_manager(make_shader_dir({'lib.tlang': LIB_SRC, 'user.tlang': USER_SRC % use}))
    message = str(raised.value)
    assert at in message and "'mode' has no value here: it is precompiled at lib:1" in message
    assert "Move its [extern] line to 'user'" in message


@pytest.mark.gl
@pytest.mark.parametrize('use, value', [('plain(3)', 4), ('0; int mode = 5; got[0] = mode', 5)])
def test_an_include_is_fine_where_its_precompiled_constant_isnt_used(
    gl_ctx, build_manager, make_shader_dir, use, value,
):
    shaders = build_manager(make_shader_dir({'lib.tlang': LIB_SRC, 'user.tlang': USER_SRC % use}))
    got = gl_ctx.buffer(reserve=4)
    shaders.user.k.dispatch(got=got)
    assert struct.unpack('i', got.read()) == (value,)


@pytest.mark.gl
def test_a_function_of_an_include_may_use_the_constant_of_the_file_that_includes_it(
    gl_ctx, build_manager, make_shader_dir,
):
    constant, functions = LIB_SRC.split('\n', 1)
    user = f"{constant}\n{USER_SRC % 'scaled(3)'}"
    shaders = build_manager(make_shader_dir({'lib.tlang': functions, 'user.tlang': user}))
    got = gl_ctx.buffer(reserve=4)
    for mode in (1, 2):
        shaders.user[mode].k.dispatch(got=got)
        assert struct.unpack('i', got.read()) == (3 * mode,)
