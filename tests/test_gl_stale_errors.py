# -------------------------------------------------------------
# @file          test_gl_stale_errors.py
# @description   tlang's raw PyOpenGL calls ignore a GL error an earlier, unrelated call left
#                pending (`tlang.runtime.gl_raw` clears and logs it) and still raise their own.
#                Also covers `context_limit` reading limits moderngl's `ctx.info` omits from GL.
# -------------------------------------------------------------

import ctypes
import logging

import pytest
from OpenGL.error import GLError

import tlang.compiler.binding_registry as br
from tlang.runtime import gl_raw


def _leave_pending_error(ctx) -> None:
    """Set GL_INVALID_ENUM without reading it back (moderngl doesn't check glGetError here)."""
    ctx.enable_direct(0x1234)


# ---------------------------------------------------------------------------
# GL-free: the retry contract of gl_raw.call
# ---------------------------------------------------------------------------

class _Err(GLError):
    def __init__(self, err=0x0502):
        self.err = err


def test_call_retries_once_when_the_first_error_was_stale(monkeypatch):
    monkeypatch.setattr(gl_raw, 'drain_errors', lambda: [])
    calls = []

    def fn(x):
        calls.append(x)
        if len(calls) == 1: raise _Err()
        return x * 2

    assert gl_raw.call(fn, 21) == 42
    assert calls == [21, 21]


def test_call_raises_when_the_call_itself_fails(monkeypatch):
    monkeypatch.setattr(gl_raw, 'drain_errors', lambda: [])

    def fn():
        raise _Err(0x0501)

    with pytest.raises(GLError):
        gl_raw.call(fn)


def test_call_costs_one_call_on_the_happy_path(monkeypatch):
    def no_drain():
        raise AssertionError('drained on the happy path')

    monkeypatch.setattr(gl_raw, 'drain_errors', no_drain)
    assert gl_raw.call(lambda: 5) == 5


def test_fake_context_limits_never_query_gl_and_fall_back_once_per_context(caplog):
    class _FakeCtx:
        info: dict = {}

    ctx = _FakeCtx()
    assert br.context_limit(ctx, 'GL_MAX_IMAGE_UNITS') is None
    src = {br.ShaderStage.COMP: 'layout(rgba8) uniform image2D img;\nvoid main(){}\n'}
    with caplog.at_level(logging.WARNING):
        for i in range(3):
            br.BindingRegistry.allocate_opaque_units(ctx, f'art{i}', src)
    hits = [r for r in caplog.records if 'GL_MAX_IMAGE_UNITS' in r.getMessage()]
    assert len(hits) == 1


# ---------------------------------------------------------------------------
# GL: a pending error does not reach tlang's calls
# ---------------------------------------------------------------------------

SRC = """\
layout(std430) buffer Out { uint value; };
uniform atomic_uint hits;

[shader('compute'), numthreads(4, 2, 1)]
void cs_count() { value = atomicCounterIncrement(hits) + 1u; }
"""


@pytest.mark.gl
def test_local_size_survives_a_pending_error(gl_ctx, build_manager, make_shader_dir, caplog):
    kernel = build_manager(make_shader_dir({'k.tlang': SRC})).get_shader('k').get_kernel('cs_count')
    _leave_pending_error(gl_ctx)
    with caplog.at_level(logging.WARNING, logger='tlang'):
        assert kernel.local_size == (4, 2, 1)
    assert gl_raw.drain_errors() == []  # the stale error was consumed, not left for later
    assert 0x0500 in gl_raw._warned_codes  # and reported (at WARNING the first time per code)


@pytest.mark.gl
def test_counter_binds_survive_a_pending_error(gl_ctx, build_manager, make_shader_dir):
    kernel = build_manager(make_shader_dir({'k.tlang': SRC})).get_shader('k').get_kernel('cs_count')
    counter = gl_ctx.buffer(reserve=4)
    out = gl_ctx.buffer(reserve=4)
    kernel.bind_counter('hits', counter)
    kernel.bind_ssbo('Out', out)
    _leave_pending_error(gl_ctx)
    kernel.dispatch_for(1)  # local_size + glBindBufferRange for the counter
    assert int.from_bytes(out.read(), 'little') >= 1
    counter.release()
    out.release()


@pytest.mark.gl
def test_pinned_buffer_survives_a_pending_error(gl_ctx):
    from tlang import BufferPool

    pool = BufferPool(gl_ctx)
    _leave_pending_error(gl_ctx)
    buf = pool.alloc_pinned(16)
    _leave_pending_error(gl_ctx)
    buf.bind_to_storage_buffer(0)
    _leave_pending_error(gl_ctx)
    buf.fence()
    _leave_pending_error(gl_ctx)
    buf.write(b'\x01' * 16)
    _leave_pending_error(gl_ctx)
    pool.clear()
    assert gl_raw.drain_errors() == []


@pytest.mark.gl
def test_a_genuine_error_still_raises(gl_ctx):
    from OpenGL.GL import GL_COMPUTE_WORK_GROUP_SIZE, glGetProgramiv

    sizes = (ctypes.c_int * 3)()
    with pytest.raises(GLError):
        gl_raw.call(glGetProgramiv, 987654, GL_COMPUTE_WORK_GROUP_SIZE, sizes)


@pytest.mark.gl
def test_limits_moderngl_omits_are_read_from_gl(gl_ctx):
    from OpenGL.GL import GL_MAX_ATOMIC_COUNTER_BUFFER_BINDINGS, GL_MAX_IMAGE_UNITS, glGetIntegerv

    br._resolved_limits.pop(gl_ctx, None)  # force a fresh query on the session context
    for key, enum in (('GL_MAX_IMAGE_UNITS', GL_MAX_IMAGE_UNITS),
                      ('GL_MAX_ATOMIC_COUNTER_BUFFER_BINDINGS', GL_MAX_ATOMIC_COUNTER_BUFFER_BINDINGS)):
        assert gl_ctx.info.get(key) is None  # the moderngl gap this exists for
        expected = int(glGetIntegerv(enum))
        _leave_pending_error(gl_ctx)  # must not turn into "not reported"
        assert br.context_limit(gl_ctx, key) == expected > 0
    assert gl_raw.drain_errors() == []


@pytest.mark.gl
def test_building_images_and_counters_logs_no_fallback_warning(gl_ctx, make_shader_dir, caplog):
    from tlang import ShaderManager

    src = SRC + """
layout(rgba8) uniform writeonly image2D img;

[shader('compute'), numthreads(1, 1, 1)]
void cs_img() { imageStore(img, ivec2(0), vec4(1.0)); }
"""
    d = make_shader_dir({'a.tlang': src, 'b.tlang': src.replace('cs_', 'cs_b_')})
    br._resolved_limits.pop(gl_ctx, None)
    _leave_pending_error(gl_ctx)
    with caplog.at_level(logging.WARNING, logger='tlang'):
        ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d), cache=False)
    assert not [r for r in caplog.records if 'not reported' in r.getMessage()]
