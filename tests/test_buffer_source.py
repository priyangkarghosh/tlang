# -------------------------------------------------------------
# @file          test_buffer_source.py
# @description   `buffer_source`: where kernels find the buffers they aren't given.
# -------------------------------------------------------------

import struct

import pytest

from tlang.errors import TlangBindingError
from tlang.runtime.buffer_pool import BufferPool

pytestmark = pytest.mark.gl


SRC = '''\
layout(std430) buffer BufOne { uint one_data[]; };
layout(std430) buffer BufTwo { uint two_data[]; };

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_needs_one() {
    one_data[0] = 111u;
}

[shader('compute')]
[numthreads(1, 1, 1)]
void cs_needs_both() {
    one_data[0] = 111u;
    two_data[0] = 222u;
}
'''


def _read_u32(buf) -> int:
    (value,) = struct.unpack('I', buf.read(4))
    return value


def _build(gl_ctx, make_shader_dir, name, src):
    from tlang import ShaderManager

    d = make_shader_dir({f'{name}.tlang': src})
    sm = ShaderManager(ctx=gl_ctx, version='430 core', dir=str(d))
    return sm, sm[name]


def test_bind_no_args_resolves_from_pool_source(gl_ctx, make_shader_dir):
    sm, shader = _build(gl_ctx, make_shader_dir, 'src_pool', SRC)
    kernel = shader.kernels['cs_needs_one']

    pool = BufferPool(gl_ctx)
    buf = pool.persistent_buffer('BufOne', size=4)

    kernel.buffer_source = pool
    kernel.bind()
    kernel.dispatch(1, 1, 1)
    assert _read_u32(buf) == 111


def test_bind_no_args_resolves_from_plain_dict(gl_ctx, make_shader_dir):
    sm, shader = _build(gl_ctx, make_shader_dir, 'src_dict', SRC)
    kernel = shader.kernels['cs_needs_one']

    buf = gl_ctx.buffer(reserve=4)
    kernel.buffer_source = {'BufOne': buf}
    kernel.bind()
    kernel.dispatch(1, 1, 1)
    assert _read_u32(buf) == 111


def test_explicit_kwargs_override_source_for_that_call(gl_ctx, make_shader_dir):
    sm, shader = _build(gl_ctx, make_shader_dir, 'src_override', SRC)
    kernel = shader.kernels['cs_needs_both']

    from_source = gl_ctx.buffer(reserve=4)
    override = gl_ctx.buffer(reserve=4)
    kernel.buffer_source = {'BufOne': from_source, 'BufTwo': from_source}

    # BufTwo explicit -> override; BufOne still comes from the source.
    kernel.bind(BufTwo=override)
    kernel.dispatch(1, 1, 1)
    assert _read_u32(from_source) == 111
    assert _read_u32(override) == 222


def test_missing_block_raises_with_did_you_mean(gl_ctx, make_shader_dir):
    sm, shader = _build(gl_ctx, make_shader_dir, 'src_typo', SRC)
    kernel = shader.kernels['cs_needs_one']

    kernel.buffer_source = {'BufOnee': gl_ctx.buffer(reserve=4)}  # typo'd key
    with pytest.raises(TlangBindingError) as exc_info:
        kernel.dispatch()
    msg = str(exc_info.value)
    assert 'BufOne' in msg
    assert 'source' in msg.lower()
    assert 'BufOnee' in msg


def test_tagged_temp_freed_and_reallocated_between_frames_resolves_via_source(gl_ctx, make_shader_dir):
    sm, shader = _build(gl_ctx, make_shader_dir, 'src_frames', SRC)
    kernel = shader.kernels['cs_needs_one']

    pool = BufferPool(gl_ctx)
    kernel.buffer_source = pool

    # "frame" 1
    handle1 = pool.alloc_temp(4, tag='BufOne')
    kernel.bind()
    kernel.dispatch(1, 1, 1)
    assert _read_u32(handle1) == 111
    pool.free_temp(handle1)

    # "frame" 2 -- a brand new handle takes the same tag; bind() must resolve the NEW one.
    handle2 = pool.alloc_temp(4, tag='BufOne')
    kernel.bind()
    kernel.dispatch(1, 1, 1)
    assert _read_u32(handle2) == 111
    pool.free_temp(handle2)


def test_setting_source_on_shader_manager_reaches_whole_tree(gl_ctx, make_shader_dir):
    sm, shader = _build(gl_ctx, make_shader_dir, 'src_manager', SRC)
    kernel = shader.kernels['cs_needs_one']

    pool = BufferPool(gl_ctx)
    buf = pool.persistent_buffer('BufOne', size=4)

    sm.buffer_source = pool
    assert kernel.buffer_source is pool

    kernel.bind()
    kernel.dispatch(1, 1, 1)
    assert _read_u32(buf) == 111


def test_later_bind_keeps_recorded_buffers(gl_ctx, make_shader_dir):
    # a bind passing only some names keeps the buffers an earlier bind recorded for the rest
    sm, shader = _build(gl_ctx, make_shader_dir, 'src_keep', SRC)
    kernel = shader.kernels['cs_needs_both']
    one, two = gl_ctx.buffer(reserve=4), gl_ctx.buffer(reserve=4)
    kernel.bind(BufOne=one, BufTwo=two)
    other = gl_ctx.buffer(reserve=4)
    kernel.bind(BufTwo=other)
    kernel.dispatch(1)
    gl_ctx.finish()
    assert _read_u32(one) == 111
    assert _read_u32(other) == 222


def test_a_buffer_that_was_given_stays_until_another_is(gl_ctx, make_shader_dir):
    sm, shader = _build(gl_ctx, make_shader_dir, 'src_given', SRC)
    kernel = shader.kernels['cs_needs_one']
    sourced, given = gl_ctx.buffer(data=bytes(4)), gl_ctx.buffer(data=bytes(4))
    kernel.dispatch(BufOne=given)
    given.clear()

    kernel.buffer_source = {'BufOne': sourced}
    kernel.dispatch()
    assert (_read_u32(given), _read_u32(sourced)) == (111, 0)


def test_a_new_buffer_in_the_source_replaces_its_last(gl_ctx, make_shader_dir):
    sm, shader = _build(gl_ctx, make_shader_dir, 'src_new', SRC)
    kernel = shader.kernels['cs_needs_one']
    first, second = gl_ctx.buffer(data=bytes(4)), gl_ctx.buffer(data=bytes(4))
    kernel.buffer_source = source = {'BufOne': first}
    kernel.dispatch()
    first.clear()

    source['BufOne'] = second
    kernel.dispatch()
    assert (_read_u32(first), _read_u32(second)) == (0, 111)
