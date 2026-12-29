# -------------------------------------------------------------
# @file          kernel.py
# @author        Priyangkar Ghosh
# @created       2025-06-08
# @description   Kernel: a compute shader.
# @license       MIT
# -------------------------------------------------------------

import ctypes
from typing import Any

import numpy as np
from moderngl import (
    ATOMIC_COUNTER_BARRIER_BIT, COMMAND_BARRIER_BIT, FRAMEBUFFER_BARRIER_BIT, SHADER_IMAGE_ACCESS_BARRIER_BIT,
    SHADER_STORAGE_BARRIER_BIT, TEXTURE_FETCH_BARRIER_BIT, TEXTURE_UPDATE_BARRIER_BIT, Context,
)
from OpenGL.GL import (
    GL_COMPUTE_WORK_GROUP_SIZE, GL_DISPATCH_INDIRECT_BUFFER, glBindBuffer,
    glDispatchComputeIndirect, glGetProgramiv, glUseProgram,
)

from tlang.runtime import gl_raw
from tlang.runtime.artifact import NOTHING, Artifact
from tlang.runtime.binding_shadow import TABLES, forget_all

# what may read an image after a kernel wrote it: imageLoad, texture(), Texture.read(), drawing
IMAGE_WRITE_BARRIER_BITS = (
    SHADER_IMAGE_ACCESS_BARRIER_BIT | TEXTURE_FETCH_BARRIER_BIT | TEXTURE_UPDATE_BARRIER_BIT
    | FRAMEBUFFER_BARRIER_BIT
)

# what GL promises
LEAST_MAX_GROUPS = 65535, 65535, 65535


def invalidate_bindings(ctx: Context | None = None) -> None:
    """Has every kernel and pipeline bind its resources again before it next runs.

    Call it after binding, resizing or releasing anything outside tlang.
    """
    forget_all(ctx)
    for table in TABLES: table.bump()


class Kernel(Artifact):
    """A compute shader. Get one from the `ShaderManager`, by name.

    Example:
        blur = shaders.fx.blur
        blur.bind(_input=texture, _output=buffer)
        blur.dispatch_for(width, height, exposure=1.5)

    Resources stay bound to it until they are replaced, whatever other kernels bind.
    """
    __slots__ = ('_local_size', '_barrier_bits', '_max_groups')

    _KIND = 'Kernel'
    _RAN = 'dispatched'
    _RUNNING = 'dispatching'
    _OPT_OUT = ', or pass allow_unbound={...}'

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        self._local_size: tuple[int, int, int] | None = None
        bits = SHADER_STORAGE_BARRIER_BIT
        if self._atomic_counters: bits |= ATOMIC_COUNTER_BARRIER_BIT
        if self._image_units: bits |= IMAGE_WRITE_BARRIER_BITS
        self._barrier_bits: int = bits
        self._max_groups: tuple[int, int, int] = \
            self._ctx.info.get('GL_MAX_COMPUTE_WORK_GROUP_COUNT', LEAST_MAX_GROUPS)

    @property
    def default_barrier_bits(self) -> int:
        """The barrier after a dispatch that isn't given one."""
        return self._barrier_bits

    @default_barrier_bits.setter
    def default_barrier_bits(self, bits: int) -> None:
        self._barrier_bits = bits

    @property
    def local_size(self) -> tuple[int, int, int]:
        """The size of a work group, from `[compute(...)]`."""
        if self._local_size is None:
            # [compute] may be given a macro, which only the driver can resolve
            sizes = (ctypes.c_int * 3)()
            gl_raw.call(glGetProgramiv, self.glo, GL_COMPUTE_WORK_GROUP_SIZE, sizes)
            self._local_size = sizes[0], sizes[1], sizes[2]
        return self._local_size

    def dispatch(
        self, x: int = 1, y: int = 1, z: int = 1, /, *, barrier: bool | int = True,
        allow_unbound: frozenset[str] | set[str] = NOTHING, **bindings: Any,
    ) -> None:
        """Binds `bindings`, then runs this many work groups.

        `barrier` is False for no barrier after it, or a barrier's bits.
        """
        self._prepare(bindings, allow_unbound)
        most_x, most_y, most_z = self._max_groups
        try:
            # GL ignores any other count
            if not (0 <= x <= most_x and 0 <= y <= most_y and 0 <= z <= most_z): raise TypeError
            self._mglo.run(x, y, z)
        except TypeError:
            self._check_groups(x, y, z)
            raise
        if barrier: self._ctx.memory_barrier(self._barrier_bits if barrier is True else barrier)

    def dispatch_for(
        self, x: int, y: int = 1, z: int = 1, /, *, barrier: bool | int = True,
        allow_unbound: frozenset[str] | set[str] = NOTHING, **bindings: Any,
    ) -> None:
        """Like `dispatch()`, with enough work groups for this many threads."""
        groups = self.groups_for(x, y, z)
        self.dispatch(*groups, barrier=barrier, allow_unbound=allow_unbound, **bindings)

    def dispatch_indirect(
        self, buffer: Any, offset: int = 0, /, *, barrier: bool | int = True,
        allow_unbound: frozenset[str] | set[str] = NOTHING, **bindings: Any,
    ) -> None:
        """Like `dispatch()`, with the work-group counts at `offset` bytes in `buffer`.

        A barrier before it has it read the counts that a shader wrote, unless `barrier` is False.
        """
        self._check_counts(buffer, offset, 3)
        self._prepare(bindings, allow_unbound)
        if barrier: self._ctx.memory_barrier(COMMAND_BARRIER_BIT)
        if hasattr(buffer, 'mglo'): self._mglo.run_indirect(buffer, offset)
        else:
            # a pinned buffer isn't moderngl's
            gl_raw.call(glUseProgram, self.glo)
            gl_raw.call(glBindBuffer, GL_DISPATCH_INDIRECT_BUFFER, buffer.glo)
            gl_raw.clear_stale_errors('dispatch')
            glDispatchComputeIndirect(offset)
        if barrier: self._ctx.memory_barrier(self._barrier_bits if barrier is True else barrier)

    def _check_groups(self, *groups: Any) -> None:
        if not all(isinstance(n, (int, np.integer)) and n >= 0 for n in groups):
            raise self._error(f"takes whole numbers of work groups, not {groups}")
        for axis, n, most in zip('xyz', groups, self._max_groups):
            if n <= most: continue
            size = ', '.join(map(str, self.local_size))
            raise self._error(f"runs at most {most} work groups in {axis} on this driver, not {n}: "
                              f"make them larger than [compute({size})], or use another axis too")

    def groups_for(self, x: int, y: int = 1, z: int = 1, /) -> tuple[int, int, int]:
        """How many work groups this many threads need."""
        size_x, size_y, size_z = self.local_size
        return -(-x // size_x), -(-y // size_y), -(-z // size_z)


__all__ = ['IMAGE_WRITE_BARRIER_BITS', 'Kernel', 'invalidate_bindings']
