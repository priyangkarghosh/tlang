# -------------------------------------------------------------
# @file          test_persistent_buffer.py
# @description   `PinnedBuffer`: memory that the CPU and GPU share.
# -------------------------------------------------------------

import array
import struct

import pytest

from tlang.errors import TlangError
from tlang.runtime import pinned_buffer as pinned_buffer_module
from tlang.runtime.pinned_buffer import PinnedBuffer, PinnedBufferFallback, create_pinned_buffer

pytestmark = pytest.mark.gl


def _u32(value: int) -> bytes:
    return struct.pack('I', value)


def _read_u32(data: bytes) -> int:
    (value,) = struct.unpack('I', data)
    return value


# One block CPU code writes into ('Data'), one block a compute shader writes into ('Result'
# for the CPU->GPU direction) or writes back into ('Data' itself, for the GPU->CPU direction).
SRC = '''\
layout(std430) buffer Data { uint data[]; };
layout(std430) buffer Result { uint result[]; };

[compute(1)]
void cs_double_into_result() {
    result[0] = data[0] * 2u;
}

[compute(1)]
void cs_gpu_writes_data() {
    data[0] = 777u;
}
'''


def _build(gl_ctx, make_shader_dir, name, src):
    from tlang import ShaderManager

    d = make_shader_dir({f'{name}.tlang': src})
    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d))
    return sm, sm[name]


def _require_real_pinned(gl_ctx):
    if not pinned_buffer_module.buffer_storage_supported(gl_ctx):
        pytest.skip("GL_ARB_buffer_storage not available on this context")


# ------------------------------------------------------------------
# Allocation, mapping, zero-copy access
# ------------------------------------------------------------------

def test_a_pinned_buffer_is_a_real_mapping_when_supported(gl_ctx):
    _require_real_pinned(gl_ctx)
    buf = create_pinned_buffer(gl_ctx, 64)
    try:
        assert buf.is_pinned is True
        assert isinstance(buf, PinnedBuffer)
        assert buf.size == 64
        assert isinstance(buf.glo, int) and buf.glo > 0
    finally:
        buf.release()


def test_mapping_is_zero_copy_in_both_directions(gl_ctx):
    _require_real_pinned(gl_ctx)
    buf = create_pinned_buffer(gl_ctx, 16)
    try:
        # write() through the mapping is immediately visible via the raw memoryview
        buf.write(b'ABCDEFGHIJKLMNOP', sync=False)
        assert bytes(buf.mapping) == b'ABCDEFGHIJKLMNOP'

        # writing directly through the raw memoryview is immediately visible via read()
        buf.mapping[0:4] = b'ZZZZ'
        assert buf.read(sync=False)[0:4] == b'ZZZZ'
    finally:
        buf.release()


def test_write_takes_an_array(gl_ctx):
    _require_real_pinned(gl_ctx)
    buf = create_pinned_buffer(gl_ctx, 16)
    try:
        buf.write(array.array('I', [1, 2, 3, 4]))
        assert buf.read() == _u32(1) + _u32(2) + _u32(3) + _u32(4)
        with pytest.raises(TlangError): buf.write(array.array('I', [1, 2]), offset=12)
    finally:
        buf.release()


def test_construction_never_touches_the_indexed_ssbo_binding_table(gl_ctx):
    """Regression for a prior hand-rolled attempt that called
    `glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, id)` in its constructor, hardcoding binding 0
    and stomping whatever tlang had already bound there. `tlang` allocates SSBO bindings itself; a pinned buffer must never bind itself anywhere on construction.
    """
    from OpenGL.GL import glBindBufferBase, glGetIntegeri_v, GL_SHADER_STORAGE_BUFFER, GL_SHADER_STORAGE_BUFFER_BINDING

    _require_real_pinned(gl_ctx)
    sentinel = gl_ctx.buffer(reserve=16)
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, sentinel.glo)
    before = glGetIntegeri_v(GL_SHADER_STORAGE_BUFFER_BINDING, 0)

    buf = create_pinned_buffer(gl_ctx, 64)
    try:
        after = glGetIntegeri_v(GL_SHADER_STORAGE_BUFFER_BINDING, 0)
        assert after == before, "constructing a PinnedBuffer must not touch binding index 0"
    finally:
        buf.release()
        sentinel.release()


# ------------------------------------------------------------------
# Real dispatch: both directions of visibility
# ------------------------------------------------------------------

def test_cpu_write_through_mapping_visible_to_compute_shader(gl_ctx, make_shader_dir):
    _require_real_pinned(gl_ctx)
    sm, shader = _build(gl_ctx, make_shader_dir, 'pinned_cpu_write', SRC)
    kernel = shader.kernels['cs_double_into_result']

    data = create_pinned_buffer(gl_ctx, 4)
    result = gl_ctx.buffer(reserve=4)
    try:
        # CPU -> GPU: coherent mapping needs no extra sync for THIS direction (see
        # PinnedBuffer's fencing-contract docstring) -- write() with sync=False is enough
        # since no GPU work has touched this buffer yet.
        data.write(_u32(21), sync=False)

        kernel.bind(Data=data, Result=result)
        kernel.dispatch(1, 1, 1)

        assert _read_u32(result.read()) == 42
    finally:
        data.release()


def test_gpu_write_visible_through_mapping_after_documented_sync(gl_ctx, make_shader_dir):
    _require_real_pinned(gl_ctx)
    sm, shader = _build(gl_ctx, make_shader_dir, 'pinned_gpu_write', SRC)
    kernel = shader.kernels['cs_gpu_writes_data']

    data = create_pinned_buffer(gl_ctx, 4)
    try:
        kernel.bind(Data=data)
        kernel.dispatch(1, 1, 1)

        # GPU -> CPU: this is the hazard fence()/wait() exist for. fence() right after the
        # dispatch, then read() with the (default) sync=True blocks until that fence signals.
        data.fence()
        assert _read_u32(data.read()) == 777
    finally:
        data.release()


def test_read_sync_true_is_the_default_and_waits_on_a_pending_fence(gl_ctx, make_shader_dir):
    """A plain `.read()` (no explicit `sync=`) must not hand back torn/stale data -- it should
    behave identically to an explicit `sync=True`."""
    _require_real_pinned(gl_ctx)
    sm, shader = _build(gl_ctx, make_shader_dir, 'pinned_default_sync', SRC)
    kernel = shader.kernels['cs_gpu_writes_data']

    data = create_pinned_buffer(gl_ctx, 4)
    try:
        kernel.bind(Data=data)
        kernel.dispatch(1, 1, 1)

        data.fence()
        assert _read_u32(data.read()) == 777  # default sync=True
    finally:
        data.release()


# ------------------------------------------------------------------
# kernel.bind() by name, exactly like a moderngl.Buffer
# ------------------------------------------------------------------

def test_binds_by_name_through_kernel_bind_like_a_moderngl_buffer(gl_ctx, make_shader_dir):
    _require_real_pinned(gl_ctx)
    sm, shader = _build(gl_ctx, make_shader_dir, 'pinned_kernel_bind', SRC)
    kernel_write = shader.kernels['cs_gpu_writes_data']
    kernel_double = shader.kernels['cs_double_into_result']

    data = create_pinned_buffer(gl_ctx, 4)
    result = gl_ctx.buffer(reserve=4)
    try:
        kernel_write.bind(Data=data, Result=result)
        kernel_write.dispatch(1, 1, 1)
        data.fence()
        assert _read_u32(data.read()) == 777

        kernel_double.bind(Data=data, Result=result)
        kernel_double.dispatch(1, 1, 1)
        assert _read_u32(result.read()) == 1554
    finally:
        data.release()


# ------------------------------------------------------------------
# Release / use-after-release
# ------------------------------------------------------------------

def test_release_frees_and_use_after_release_is_caught(gl_ctx):
    _require_real_pinned(gl_ctx)
    buf = create_pinned_buffer(gl_ctx, 32)
    buf.release()

    with pytest.raises(TlangError):
        buf.read()
    with pytest.raises(TlangError):
        buf.write(b'x' * 4)
    with pytest.raises(TlangError):
        _ = buf.mapping
    with pytest.raises(TlangError):
        _ = buf.glo

    buf.release()  # idempotent, like moderngl.Buffer.release() -- must not raise


# ------------------------------------------------------------------
# Fallback when GL_ARB_buffer_storage is unavailable
# ------------------------------------------------------------------

def test_fallback_used_when_extension_unavailable(gl_ctx, monkeypatch, caplog):
    monkeypatch.setattr(pinned_buffer_module, 'buffer_storage_supported', lambda ctx: False)

    with caplog.at_level('WARNING'):
        buf = create_pinned_buffer(gl_ctx, 64)
    try:
        assert isinstance(buf, PinnedBufferFallback)
        assert buf.is_pinned is False
        assert any('fall' in rec.message.lower() for rec in caplog.records)

        # read()/write() still work correctly, just not through a real mapping
        buf.write(_u32(9))
        assert _read_u32(buf.read(4)) == 9
        with pytest.raises(TlangError):
            _ = buf.mapping
    finally:
        buf.release()
