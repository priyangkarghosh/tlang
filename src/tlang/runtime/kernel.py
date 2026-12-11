# -------------------------------------------------------------
# @file          kernel.py
# @author        Priyangkar Ghosh
# @created       2025-06-08
# @description   Kernel: a compute shader.
# @license       MIT
# -------------------------------------------------------------

import ctypes
import logging
import time
from collections.abc import Callable
from typing import Any

from moderngl import (
    ATOMIC_COUNTER_BARRIER_BIT, FRAMEBUFFER_BARRIER_BIT, SHADER_IMAGE_ACCESS_BARRIER_BIT,
    SHADER_STORAGE_BARRIER_BIT, TEXTURE_FETCH_BARRIER_BIT, TEXTURE_UPDATE_BARRIER_BIT, Buffer,
    Context,
)
from OpenGL.GL import (
    GL_ATOMIC_COUNTER_BUFFER, GL_COMPUTE_WORK_GROUP_SIZE, GL_DISPATCH_INDIRECT_BUFFER, glBindBuffer,
    glBindBufferRange, glDispatchComputeIndirect, glGetProgramiv, glUseProgram,
)

from tlang.runtime import gl_raw
from tlang.runtime.artifact import COUNTER_BYTES, NOTHING, Artifact, uniform_writes, values_equal
from tlang.runtime.binding_shadow import BUFFERS, COUNTERS, IMAGES, TABLES, TEXTURES, forget_all

logger = logging.getLogger(__name__)

# what may read an image after a kernel wrote it: imageLoad, texture(), Texture.read(), drawing
IMAGE_WRITE_BARRIER_BITS = (
    SHADER_IMAGE_ACCESS_BARRIER_BIT | TEXTURE_FETCH_BARRIER_BIT | TEXTURE_UPDATE_BARRIER_BIT
    | FRAMEBUFFER_BARRIER_BIT
)

# called after a raw GL bind
bump_ssbo_table_generation = BUFFERS.bump
bump_texture_table_generation = TEXTURES.bump
bump_image_table_generation = IMAGES.bump
bump_counter_table_generation = COUNTERS.bump


def ssbo_table_generation() -> int: return BUFFERS.generation


def texture_table_generation() -> int: return TEXTURES.generation


def invalidate_bindings(ctx: Context | None = None) -> None:
    """Has every kernel and pipeline bind its resources again before it next runs.

    Call it after binding, resizing or releasing anything outside tlang.
    """
    forget_all(ctx)
    for table in TABLES: table.bump()


class Kernel(Artifact):
    """A compute shader. Get one with `shader.get_kernel(name)`.

    Example:
        kernel.bind(_input=texture, _output=buffer)
        kernel.dispatch_for(width, height, exposure=1.5)

    Resources stay bound to it until they are replaced, whatever other kernels bind.
    """
    __slots__ = ('_scan_writes', '_usage', '_local_size', '_barrier_bits')

    _KIND = 'Kernel'
    _RAN = 'dispatched'
    _RUNNING = 'dispatching'
    _OPT_OUT = ', or pass allow_unbound={...}'

    _values_equal = staticmethod(values_equal)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        # for a Graph: finds what its GLSL writes, then keeps what it reads and writes
        self._scan_writes: Callable[[], tuple[dict[str, set[str]], set[str]]] = lambda: ({}, set())
        self._usage: Any = None

        self._local_size: tuple[int, int, int] | None = None
        bits = SHADER_STORAGE_BARRIER_BIT
        if self._atomic_counters: bits |= ATOMIC_COUNTER_BARRIER_BIT
        if self._image_units: bits |= IMAGE_WRITE_BARRIER_BITS
        self._barrier_bits: int = bits

    @property
    def default_barrier_bits(self) -> int:
        """The barrier after a dispatch that isn't given `barrier_bits`."""
        return self._barrier_bits

    @default_barrier_bits.setter
    def default_barrier_bits(self, bits: int) -> None:
        self._barrier_bits = bits

    @property
    def local_size(self) -> tuple[int, int, int]:
        """The size of a work group, from `[numthreads(...)]`."""
        if self._local_size is None:
            # numthreads may be given a macro, which only the driver can resolve
            sizes = (ctypes.c_int * 3)()
            gl_raw.call(glGetProgramiv, self.glo, GL_COMPUTE_WORK_GROUP_SIZE, sizes)
            self._local_size = sizes[0], sizes[1], sizes[2]
        return self._local_size

    def dispatch(
        self, group_x: int = 1, group_y: int = 1, group_z: int = 1, barrier: bool = True,
        barrier_bits: int | None = None, allow_unbound: frozenset[str] | set[str] = NOTHING,
        **bindings: Any,
    ) -> None:
        """Binds `bindings`, then runs this many work groups."""
        if bindings: self._bind(bindings)
        self._assert_bindings(allow_unbound)
        self._mglo.run(group_x, group_y, group_z)
        if barrier: self._barrier(barrier_bits)

    def dispatch_for(
        self, x: int, y: int = 1, z: int = 1, elems_per_thread: int = 1, barrier: bool = True,
        barrier_bits: int | None = None, allow_unbound: frozenset[str] | set[str] = NOTHING,
        **bindings: Any,
    ) -> None:
        """Binds `bindings`, then runs enough work groups for this many threads.

        `elems_per_thread` is how many of `x` each thread handles.
        """
        size_x, size_y, size_z = self.local_size
        groups = -(-x // (size_x * elems_per_thread)), -(-y // size_y), -(-z // size_z)
        if bindings: self._bind(bindings)
        self.dispatch(*groups, barrier, barrier_bits, allow_unbound)

    def dispatch_indirect(
        self, buffer: Buffer, offset: int = 0, barrier: bool = True,
        barrier_bits: int | None = None, allow_unbound: frozenset[str] | set[str] = NOTHING,
        **bindings: Any,
    ) -> None:
        """Binds `bindings`, then runs the work-group counts at `offset` bytes in `buffer`."""
        if bindings: self._bind(bindings)
        self._assert_bindings(allow_unbound)
        if hasattr(buffer, 'mglo'): self._mglo.run_indirect(buffer, offset)
        else:
            # a pinned buffer isn't moderngl's
            gl_raw.call(glUseProgram, self.glo)
            gl_raw.call(glBindBuffer, GL_DISPATCH_INDIRECT_BUFFER, buffer.glo)
            gl_raw.clear_stale_errors('dispatch')
            glDispatchComputeIndirect(offset)
        if barrier: self._barrier(barrier_bits)

    def dispatch_timed(
        self, group_x: int = 1, group_y: int = 1, group_z: int = 1,
        allow_unbound: frozenset[str] | set[str] = NOTHING, **bindings: Any,
    ) -> float:
        """Dispatches and waits for the GPU. Returns the milliseconds it took."""
        if bindings: self._bind(bindings)
        self._ctx.finish()
        start = time.perf_counter()
        self.dispatch(group_x, group_y, group_z, allow_unbound=allow_unbound)
        self._ctx.memory_barrier()
        self._ctx.finish()
        ms = (time.perf_counter() - start) * 1000
        logger.info('Time for kernel "%s": %.3f ms', self.name, ms)
        return ms

    def _barrier(self, bits: int | None) -> None:
        self._ctx.memory_barrier(self._barrier_bits if bits is None else bits)

    def bind_atomic_counter(self, binding: int, buffer: Buffer, offset: int = 0) -> None:
        """Binds a buffer to an atomic-counter binding by its index, at once."""
        gl_raw.call(glBindBufferRange, GL_ATOMIC_COUNTER_BUFFER, binding, buffer.glo, offset,
                    COUNTER_BYTES)

    def bind_atomic_counters(self, *buffers: tuple[int, Buffer] | tuple[int, Buffer, int]) -> None:
        for args in buffers: self.bind_atomic_counter(*args)


__all__ = [
    'IMAGE_WRITE_BARRIER_BITS', 'Kernel', 'bump_counter_table_generation',
    'bump_image_table_generation', 'bump_ssbo_table_generation', 'bump_texture_table_generation',
    'invalidate_bindings', 'ssbo_table_generation', 'texture_table_generation', 'uniform_writes',
]
