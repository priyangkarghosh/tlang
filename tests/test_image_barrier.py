# -------------------------------------------------------------
# @file          test_image_barrier.py
# @description   `Kernel.default_barrier_bits` covers image writes: a kernel whose artifact uses
#                an image uniform defaults to the image-access, texture-fetch, texture-update
#                and framebuffer bits on top of SHADER_STORAGE_BARRIER_BIT, mirroring how a used
#                atomic counter adds ATOMIC_COUNTER_BARRIER_BIT. Samplers alone add nothing, an
#                explicit `barrier_bits` still wins, and a write-then-sample chain reads back
#                what the first dispatch stored.
# -------------------------------------------------------------

import struct

import pytest
from moderngl import (
    ATOMIC_COUNTER_BARRIER_BIT, FRAMEBUFFER_BARRIER_BIT, PIXEL_BUFFER_BARRIER_BIT,
    SHADER_IMAGE_ACCESS_BARRIER_BIT, SHADER_STORAGE_BARRIER_BIT, TEXTURE_FETCH_BARRIER_BIT,
    TEXTURE_UPDATE_BARRIER_BIT,
)

from tlang.runtime.kernel import IMAGE_WRITE_BARRIER_BITS

pytestmark = pytest.mark.gl

SRC = """\
layout(std430) buffer Out { float result; };
layout(rgba8) uniform writeonly image2D dst;
uniform sampler2D src;

[shader('compute'), numthreads(1, 1, 1)]
void cs_write() { imageStore(dst, ivec2(0, 0), vec4(0.25, 0.5, 0.75, 1.0)); }

[shader('compute'), numthreads(1, 1, 1)]
void cs_sample() { result = texelFetch(src, ivec2(0, 0), 0).g; }

[shader('compute'), numthreads(1, 1, 1)]
void cs_plain() { result = 1.0; }
"""


def _kernels(build_manager, make_shader_dir):
    shader = build_manager(make_shader_dir({'img.tlang': SRC})).get_shader('img')
    return shader.get_kernel('cs_write'), shader.get_kernel('cs_sample'), shader.get_kernel('cs_plain')


def test_image_bits_cover_image_access_texture_fetch_update_and_framebuffer():
    assert IMAGE_WRITE_BARRIER_BITS & 0x28 == 0x28  # SHADER_IMAGE_ACCESS | TEXTURE_FETCH
    assert IMAGE_WRITE_BARRIER_BITS & TEXTURE_UPDATE_BARRIER_BIT
    assert IMAGE_WRITE_BARRIER_BITS & FRAMEBUFFER_BARRIER_BIT
    assert not IMAGE_WRITE_BARRIER_BITS & PIXEL_BUFFER_BARRIER_BIT


def test_a_kernel_using_an_image_defaults_to_the_image_bits(build_manager, make_shader_dir):
    write, sample, plain = _kernels(build_manager, make_shader_dir)
    bits = write.default_barrier_bits
    assert bits & SHADER_STORAGE_BARRIER_BIT  # unchanged base
    assert bits & SHADER_IMAGE_ACCESS_BARRIER_BIT and bits & TEXTURE_FETCH_BARRIER_BIT
    assert not bits & ATOMIC_COUNTER_BARRIER_BIT


def test_samplers_alone_and_no_images_add_nothing(build_manager, make_shader_dir):
    _write, sample, plain = _kernels(build_manager, make_shader_dir)
    assert sample.default_barrier_bits == SHADER_STORAGE_BARRIER_BIT
    assert plain.default_barrier_bits == SHADER_STORAGE_BARRIER_BIT


def test_bare_dispatch_issues_the_default_and_explicit_bits_win(build_manager, make_shader_dir, gl_ctx, monkeypatch):
    write, _sample, _plain = _kernels(build_manager, make_shader_dir)
    dst = gl_ctx.texture((1, 1), 4)
    write.bind_image('dst', dst, read=False, write=True)

    issued: list[int] = []
    real = type(gl_ctx).memory_barrier
    monkeypatch.setattr(type(gl_ctx), 'memory_barrier', lambda self, bits=-1, by_region=False: (issued.append(bits), real(self, bits, by_region)))

    write.dispatch(1)
    write.dispatch(1, barrier_bits=SHADER_STORAGE_BARRIER_BIT)
    assert issued == [write.default_barrier_bits, SHADER_STORAGE_BARRIER_BIT]
    dst.release()


def test_store_then_sample_reads_back_the_stored_texel(build_manager, make_shader_dir, gl_ctx):
    write, sample, _plain = _kernels(build_manager, make_shader_dir)
    tex = gl_ctx.texture((1, 1), 4)
    out = gl_ctx.buffer(reserve=4)

    write.bind_image('dst', tex, read=False, write=True)
    write.dispatch(1)  # no barrier_bits: the default must order the sample below
    sample.bind_texture('src', tex)
    sample.bind_ssbo('Out', out)
    sample.dispatch(1)

    assert struct.unpack('f', out.read())[0] == pytest.approx(0.5, abs=1 / 255)
    tex.release()
    out.release()
