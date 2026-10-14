import pytest

from tlang.runtime.buffer_pool import BufferPool

pytestmark = pytest.mark.gl


def test_persistent_names_lists_persistent_buffers_only(gl_ctx):
    pool = BufferPool(gl_ctx)
    pool.persistent_buffer('a', size=16)
    pool.persistent_buffer('b', size=16)
    handle = pool.alloc_temp(64, tag='scratch')
    pinned = pool.alloc_pinned(64, tag='pinned')
    assert pool.persistent_names() == ('a', 'b')
    assert {'scratch', 'pinned'} <= set(pool)
    pool.free_temp(handle)
    pool.free_pinned(pinned)
