# -------------------------------------------------------------
# @file          test_binding_shadow.py
# @description   GL-marked tests for the shadow of GL's SSBO binding table: a dispatch writes
#                only the indices where the table differs from what the kernel recorded, and
#                dispatch semantics (buffers bound, errors raised) are exactly those of an
#                unconditional rebind.
# -------------------------------------------------------------

import ctypes
import struct

import moderngl
import pytest
from OpenGL.GL import (
    GL_SHADER_STORAGE_BUFFER_BINDING, GL_SHADER_STORAGE_BUFFER_SIZE, GL_SHADER_STORAGE_BUFFER,
    glBindBufferRange, glGetInteger64i_v, glGetIntegeri_v,
)

import tlang
from tlang.errors import TlangBindingError

pytestmark = pytest.mark.gl

SRC = '''\
layout(std430, binding = 0) buffer Shared { uint shared_data[]; };
layout(std430, binding = 0) buffer Other { uint other_data[]; };
layout(std430) buffer Second { uint second_data[]; };

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_a() { shared_data[0] = 111u; }

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_b() { shared_data[1] = 222u; }

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_other() { other_data[0] = 333u; }

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_pair() { other_data[1] = 444u; second_data[0] = 555u; }
'''


@pytest.fixture
def shader(gl_ctx, make_shader_dir):
    d = make_shader_dir({'shadow.tlang': SRC})
    sm = tlang.ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d))
    s = sm.get_shader('shadow')
    assert s is not None
    return s


@pytest.fixture
def counter(monkeypatch):
    """List of (binding, buffer glo) for every Buffer.bind_to_storage_buffer call."""
    calls = []
    original = moderngl.Buffer.bind_to_storage_buffer

    def spy(self, binding=0, *, offset=0, size=-1):
        calls.append((binding, self.glo))
        return original(self, binding, offset=offset, size=size)

    monkeypatch.setattr(moderngl.Buffer, 'bind_to_storage_buffer', spy)
    return calls


def _words(buf, n):
    return struct.unpack(f'{n}I', buf.read(4 * n))


def _gl_bound(index) -> int:
    slot = (ctypes.c_int * 1)()
    glGetIntegeri_v(GL_SHADER_STORAGE_BUFFER_BINDING, index, slot)
    return slot[0]


def test_shadow_hit_skips_binds_another_kernel_already_made(gl_ctx, shader, counter):
    a, b = shader.get_kernel('cs_a'), shader.get_kernel('cs_b')
    assert a.bindings['Shared'] == b.bindings['Shared']
    buf = gl_ctx.buffer(bytes(8))
    a.bind_ssbo('Shared', buf)
    b.bind_ssbo('Shared', buf)

    for _ in range(4):
        a.dispatch(1, 1, 1)
        b.dispatch(1, 1, 1)

    assert len(counter) == 1
    assert _gl_bound(a.bindings['Shared']) == buf.glo
    assert _words(buf, 2) == (111, 222)


def test_shadow_miss_when_another_kernel_overwrote_the_index(gl_ctx, shader, counter):
    a, other = shader.get_kernel('cs_a'), shader.get_kernel('cs_other')
    assert a.bindings['Shared'] == other.bindings['Other']
    buf_a, buf_o = gl_ctx.buffer(bytes(8)), gl_ctx.buffer(bytes(8))
    a.bind_ssbo('Shared', buf_a)
    other.bind_ssbo('Other', buf_o)

    a.dispatch(1, 1, 1)
    other.dispatch(1, 1, 1)
    a.dispatch(1, 1, 1)
    assert len(counter) == 3
    assert _gl_bound(a.bindings['Shared']) == buf_a.glo
    assert _words(buf_a, 1) == (111,) and _words(buf_o, 1) == (333,)


def test_invalidate_bindings_after_a_raw_rebind(gl_ctx, shader, counter):
    a = shader.get_kernel('cs_a')
    index = a.bindings['Shared']
    buf, intruder = gl_ctx.buffer(bytes(8)), gl_ctx.buffer(bytes(8))
    a.bind_ssbo('Shared', buf)
    a.dispatch(1, 1, 1)
    assert len(counter) == 1

    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, index, intruder.glo, 0, 8)
    tlang.invalidate_bindings(gl_ctx)
    a.dispatch(1, 1, 1)
    assert len(counter) == 2
    assert _gl_bound(index) == buf.glo
    assert _words(buf, 1) == (111,) and _words(intruder, 1) == (0,)


def test_bump_generation_after_a_raw_rebind_also_invalidates(gl_ctx, shader, counter):
    from tlang.runtime.kernel import bump_ssbo_table_generation

    a = shader.get_kernel('cs_a')
    index = a.bindings['Shared']
    buf, intruder = gl_ctx.buffer(bytes(8)), gl_ctx.buffer(bytes(8))
    a.bind_ssbo('Shared', buf)
    a.dispatch(1, 1, 1)

    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, index, intruder.glo, 0, 8)
    bump_ssbo_table_generation()
    a.dispatch(1, 1, 1)
    assert _gl_bound(index) == buf.glo


def test_released_buffer_whose_gl_name_is_reused_with_another_size(gl_ctx, shader):
    a = shader.get_kernel('cs_a')
    first = gl_ctx.buffer(bytes(8))
    a.bind_ssbo('Shared', first)
    a.dispatch(1, 1, 1)
    name = first.glo
    first.release()

    for _ in range(64):
        second = gl_ctx.buffer(reserve=256)
        if second.glo == name: break
        second.release()
    a.bind_ssbo('Shared', second)
    a.dispatch(1, 1, 1)
    assert _gl_bound(a.bindings['Shared']) == second.glo
    assert _words(second, 1) == (111,)


def test_pool_trim_then_new_temp_of_another_size(gl_ctx, shader):
    a = shader.get_kernel('cs_a')
    pool = tlang.BufferPool(gl_ctx)
    h = pool.alloc_temp(8)
    a.bind_ssbo('Shared', h)
    a.dispatch(1, 1, 1)
    pool.free_temp(h)
    pool.trim()

    h2 = pool.alloc_temp(4096)
    a.bind_ssbo('Shared', h2)
    a.dispatch(1, 1, 1)
    assert _gl_bound(a.bindings['Shared']) == h2.glo
    assert _words(h2, 1) == (111,)


def _gl_bound_size(index) -> int:
    slot = (ctypes.c_int64 * 1)()
    glGetInteger64i_v(GL_SHADER_STORAGE_BUFFER_SIZE, index, slot)
    return slot[0]


def test_resized_buffer_is_rebound_once_the_table_has_moved(gl_ctx, shader, counter):
    a, other = shader.get_kernel('cs_a'), shader.get_kernel('cs_other')
    buf, buf_o = gl_ctx.buffer(bytes(8)), gl_ctx.buffer(bytes(8))
    a.bind_ssbo('Shared', buf)
    other.bind_ssbo('Other', buf_o)
    index = a.bindings['Shared']
    a.dispatch(1, 1, 1)
    assert _gl_bound_size(index) == 8

    buf.orphan(64)
    other.dispatch(1, 1, 1)   # moves the table, so a's next dispatch re-asserts
    a.dispatch(1, 1, 1)
    assert _gl_bound(index) == buf.glo
    assert _gl_bound_size(index) == 64


def test_unchanged_buffer_is_not_rebound_after_the_table_moved(gl_ctx, shader, counter):
    a, b = shader.get_kernel('cs_a'), shader.get_kernel('cs_b')
    buf = gl_ctx.buffer(bytes(8))
    a.bind_ssbo('Shared', buf)
    b.bind_ssbo('Shared', buf)
    a.dispatch(1, 1, 1)
    b.dispatch(1, 1, 1)
    a.dispatch(1, 1, 1)
    assert len(counter) == 1


def test_freed_temp_raises_on_every_kernel_holding_it(gl_ctx, shader):
    a, b = shader.get_kernel('cs_a'), shader.get_kernel('cs_b')
    pool = tlang.BufferPool(gl_ctx)
    h = pool.alloc_temp(8)
    a.bind_ssbo('Shared', h)
    b.bind_ssbo('Shared', h)
    a.dispatch(1, 1, 1)
    b.dispatch(1, 1, 1)

    pool.free_temp(h)
    with pytest.raises(TlangBindingError, match='Shared'):
        a.dispatch(1, 1, 1)
    with pytest.raises(TlangBindingError, match='Shared'):
        b.dispatch(1, 1, 1)

    h2 = pool.alloc_temp(8)  # recycles the same GL buffer
    a.bind_ssbo('Shared', h2)
    a.dispatch(1, 1, 1)
    assert _words(h2, 1) == (111,)
    with pytest.raises(TlangBindingError, match='Shared'):
        b.dispatch(1, 1, 1)


def test_freed_temp_raises_even_when_the_table_already_holds_it(gl_ctx, shader, counter):
    a = shader.get_kernel('cs_a')
    pool = tlang.BufferPool(gl_ctx)
    h = pool.alloc_temp(8)
    a.bind_ssbo('Shared', h)
    a.dispatch(1, 1, 1)
    a.dispatch(1, 1, 1)
    pool.free_temp(h)
    with pytest.raises(TlangBindingError, match='freed'):
        a.dispatch(1, 1, 1)


def test_required_block_unbound_still_raises_when_another_kernel_filled_the_index(gl_ctx, shader):
    a, pair = shader.get_kernel('cs_a'), shader.get_kernel('cs_pair')
    buf = gl_ctx.buffer(bytes(8))
    a.bind_ssbo('Shared', buf)
    a.dispatch(1, 1, 1)
    pair.bind_ssbo('Other', gl_ctx.buffer(bytes(8)))
    with pytest.raises(TlangBindingError, match='Second'):
        pair.dispatch(1, 1, 1)


def test_two_kernels_sharing_indices_with_different_buffers_never_cross_wire(gl_ctx, shader):
    a, other, pair = shader.get_kernel('cs_a'), shader.get_kernel('cs_other'), shader.get_kernel('cs_pair')
    buf_a, buf_o, buf_p1, buf_p2 = (gl_ctx.buffer(bytes(8)) for _ in range(4))
    a.bind_ssbo('Shared', buf_a)
    other.bind_ssbo('Other', buf_o)
    pair.bind_ssbos(Other=buf_p1, Second=buf_p2)

    for _ in range(5):
        a.dispatch(1, 1, 1)
        assert _gl_bound(a.bindings['Shared']) == buf_a.glo
        pair.dispatch(1, 1, 1)
        assert _gl_bound(pair.bindings['Other']) == buf_p1.glo
        assert _gl_bound(pair.bindings['Second']) == buf_p2.glo
        other.dispatch(1, 1, 1)
        assert _gl_bound(other.bindings['Other']) == buf_o.glo
    assert _words(buf_a, 1) == (111,)
    assert _words(buf_o, 1) == (333,)
    assert _words(buf_p1, 2) == (0, 444)
    assert _words(buf_p2, 1) == (555,)
