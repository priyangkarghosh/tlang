# -------------------------------------------------------------
# @file          pinned_buffer.py
# @author        Priyangkar Ghosh
# @created       2026-09-10
# @description   PinnedBuffer: a buffer whose memory the CPU reads and writes directly.
# @license       MIT
# -------------------------------------------------------------

import ctypes
import logging

from moderngl import Context

from OpenGL.GL import (
    glGenBuffers, glBindBuffer, glDeleteBuffers, glMapBufferRange, glUnmapBuffer,
    glBindBufferRange, GL_SHADER_STORAGE_BUFFER,
    GL_MAP_READ_BIT, GL_MAP_WRITE_BIT, GL_MAP_PERSISTENT_BIT, GL_MAP_COHERENT_BIT,
    glFenceSync, glClientWaitSync, glDeleteSync,
    GL_SYNC_GPU_COMMANDS_COMPLETE, GL_SYNC_FLUSH_COMMANDS_BIT,
    GL_TIMEOUT_EXPIRED, GL_WAIT_FAILED,
)
from OpenGL.GL.ARB.buffer_storage import glBufferStorage

from tlang.errors import TlangError
from tlang.runtime import gl_raw
from tlang.runtime.binding_shadow import forget_buffer

logger = logging.getLogger(__name__)

# a fence that takes longer never signals: the context was lost, say
_DEFAULT_WAIT_TIMEOUT_NS = 5_000_000_000


def buffer_storage_supported(ctx: Context) -> bool:
    """Whether GL can pin buffers (`GL_ARB_buffer_storage`)."""
    try:
        return 'GL_ARB_buffer_storage' in ctx.extensions
    except Exception:  # pragma: no cover
        return False


class PinnedBuffer:
    """A buffer whose memory the CPU reads and writes directly.

    Kernels and pipelines take it as they do a `moderngl.Buffer`. Call `fence()` after a dispatch
    that uses it: `read()` and `write()` then wait for that dispatch, unless given `sync=False`.

    Example:
        kernel.dispatch(_out=buffer)
        buffer.fence()
        data = buffer.read()
    """

    __slots__ = ('_glo', '_size', '_mv', '_fence', '_released', '_read', '_write')

    def __init__(self, ctx: Context, size: int, *, read: bool = True, write: bool = True) -> None:
        if size <= 0: raise TlangError(f"Pinned buffer size must be positive, got {size}")
        if not (read or write):
            raise TlangError("Pinned buffer needs at least one of read=True/write=True")

        self._size = size
        self._fence = None
        self._released = False
        self._read = read
        self._write = write

        flags = GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT
        if read: flags |= GL_MAP_READ_BIT
        if write: flags |= GL_MAP_WRITE_BIT

        gl_raw.clear_stale_errors('glGenBuffers')
        glo = int(glGenBuffers(1))  # PyOpenGL may give a numpy uint32
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, glo)
        try:
            glBufferStorage(GL_SHADER_STORAGE_BUFFER, size, None, flags)
            ptr = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, size, flags)
        finally:
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)

        if not ptr:
            glDeleteBuffers(1, [glo])
            raise TlangError("glMapBufferRange returned NULL while mapping a persistent buffer")

        self._glo = glo
        addr = ctypes.cast(ptr, ctypes.c_void_p).value
        # a view of c_ubyte, or an uncast one, can't be assigned slices
        self._mv = memoryview((ctypes.c_char * size).from_address(addr)).cast('B')
        logger.debug(f"Mapped persistent buffer glo={glo} size={size} read={read} write={write}")

    def _check_alive(self) -> None:
        if self._released: raise TlangError("Use of pinned buffer after release()")

    @property
    def is_pinned(self) -> bool:
        """True, as the CPU sees its memory."""
        return True

    @property
    def glo(self) -> int:
        self._check_alive()
        return self._glo

    @property
    def size(self) -> int:
        return self._size

    @property
    def mapping(self) -> memoryview:
        """Its memory. Reading or writing it waits for nothing: see `fence()`.

        An array made from it must not be used after `release()`, which crashes Python.
        """
        self._check_alive()
        return self._mv

    def bind_to_storage_buffer(self, binding: int, offset: int = 0, size: int = -1) -> None:
        self._check_alive()
        sz = self._size - offset if size == -1 else size
        gl_raw.call(glBindBufferRange, GL_SHADER_STORAGE_BUFFER, binding, self._glo, offset, sz)

    def fence(self) -> None:
        """Has the next `read()`, `write()` or `wait()` wait for all GL work so far."""
        self._check_alive()
        gl_raw.clear_stale_errors('glFenceSync')
        if self._fence is not None: glDeleteSync(self._fence)
        self._fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0)

    def wait(self, timeout_ns: int = _DEFAULT_WAIT_TIMEOUT_NS) -> None:
        """Waits for the GL work before the last `fence()`."""
        self._check_alive()
        if self._fence is None: return
        gl_raw.clear_stale_errors('glClientWaitSync')
        status = glClientWaitSync(self._fence, GL_SYNC_FLUSH_COMMANDS_BIT, timeout_ns)
        if status == GL_WAIT_FAILED:
            raise TlangError("glClientWaitSync failed while waiting on a pinned buffer's fence")
        if status == GL_TIMEOUT_EXPIRED:
            raise TlangError(
                f"Timed out after {timeout_ns}ns waiting for the GPU to finish with a pinned "
                f"buffer")
        glDeleteSync(self._fence)
        self._fence = None

    def _done(self) -> bool:
        # whether the GL work before the last fence() has finished, without waiting for it
        if self._fence is None: return True
        status = glClientWaitSync(self._fence, 0, 0)
        if status == GL_WAIT_FAILED:
            raise TlangError("glClientWaitSync failed while checking a pinned buffer's fence")
        if status == GL_TIMEOUT_EXPIRED: return False
        glDeleteSync(self._fence)
        self._fence = None
        return True

    def read(self, size: int = -1, offset: int = 0, *, sync: bool = True) -> bytes:
        """Reads `size` bytes at `offset`, or all the rest."""
        self._check_alive()
        if not self._read: raise TlangError("Pinned buffer was allocated with read=False")
        sz = self._size - offset if size == -1 else size
        if offset < 0 or sz < 0 or offset + sz > self._size:
            raise TlangError(
                f"read(size={size}, offset={offset}) out of bounds for buffer of size {self._size}")
        if sync: self.wait()
        return bytes(self._mv[offset:offset + sz])

    def write(self, data: bytes, offset: int = 0, *, sync: bool = True) -> None:
        """Writes `data` at `offset`."""
        self._check_alive()
        if not self._write: raise TlangError("Pinned buffer was allocated with write=False")
        if not isinstance(data, bytes): data = memoryview(data).cast('B')
        n = len(data)
        if offset < 0 or offset + n > self._size:
            raise TlangError(
                f"write of {n} bytes at offset {offset} overflows buffer of size {self._size}")
        if sync: self.wait()
        self._mv[offset:offset + n] = data

    def release(self) -> None:
        """Releases it. A second call does nothing."""
        if self._released: return
        self._released = True
        forget_buffer(self)
        gl_raw.clear_stale_errors('glDeleteBuffers')
        if self._fence is not None:
            glDeleteSync(self._fence)
            self._fence = None
        self._mv.release()
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, self._glo)
        glUnmapBuffer(GL_SHADER_STORAGE_BUFFER)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)
        glDeleteBuffers(1, [self._glo])
        logger.debug(f"Released pinned buffer glo={self._glo}")

    def __del__(self) -> None:
        try:
            if not getattr(self, '_released', True): self.release()
        except Exception:  # pragma: no cover
            pass  # Python is shutting down

    def __repr__(self) -> str:
        state = 'released' if self._released else 'alive'
        return f'<PinnedBuffer glo={getattr(self, "_glo", "?")} size={self._size} {state}>'


class PinnedBufferFallback:
    """A `PinnedBuffer` where GL can't pin buffers. The driver copies its data instead.

    It has no `mapping`, and `is_pinned` is False.
    """

    __slots__ = ('_buf', '_read', '_write')

    def __init__(self, ctx: Context, size: int, *, read: bool = True, write: bool = True) -> None:
        if not (read or write):
            raise TlangError("Pinned buffer needs at least one of read=True/write=True")
        self._buf = ctx.buffer(reserve=size, dynamic=True)
        self._read = read
        self._write = write

    @property
    def is_pinned(self) -> bool:
        """False, as the CPU can't see its memory."""
        return False

    @property
    def glo(self) -> int:
        return self._buf.glo

    @property
    def size(self) -> int:
        return self._buf.size

    @property
    def mapping(self):
        raise TlangError(
            "No real persistent mapping is available (GL_ARB_buffer_storage fallback); "
            "use read()/write() instead of .mapping"
        )

    def bind_to_storage_buffer(self, binding: int, offset: int = 0, size: int = -1) -> None:
        self._buf.bind_to_storage_buffer(binding, offset=offset, size=size)

    def fence(self) -> None:
        pass  # the driver orders reads and writes itself

    def wait(self, timeout_ns: int = _DEFAULT_WAIT_TIMEOUT_NS) -> None:
        pass

    def _done(self) -> bool:
        return True

    def read(self, size: int = -1, offset: int = 0, *, sync: bool = True) -> bytes:
        if not self._read: raise TlangError("Pinned buffer was allocated with read=False")
        return self._buf.read(size, offset)

    def write(self, data: bytes, offset: int = 0, *, sync: bool = True) -> None:
        if not self._write: raise TlangError("Pinned buffer was allocated with write=False")
        self._buf.write(data, offset)

    def release(self) -> None:
        forget_buffer(self)
        self._buf.release()

    def __repr__(self) -> str:
        return f'<PinnedBufferFallback size={self.size}>'


def create_pinned_buffer(
    ctx: Context, size: int, *, read: bool = True, write: bool = True,
) -> 'PinnedBuffer | PinnedBufferFallback':
    """Makes a `PinnedBuffer`, or a `PinnedBufferFallback` where GL can't pin buffers."""
    if buffer_storage_supported(ctx):
        return PinnedBuffer(ctx, size, read=read, write=write)
    logger.warning(
        "GL_ARB_buffer_storage not available on this context -- falling back to a plain "
        "moderngl.Buffer for a pinned-buffer allocation (no real persistent mapping; "
        ".is_pinned is False on the result)"
    )
    return PinnedBufferFallback(ctx, size, read=read, write=write)


def is_busy(buffer: PinnedBuffer | PinnedBufferFallback) -> bool:
    """Whether a `wait()` would wait."""
    fence = getattr(buffer, '_fence', None)
    if fence is None: return False
    gl_raw.clear_stale_errors('glClientWaitSync')
    return glClientWaitSync(fence, 0, 0) == GL_TIMEOUT_EXPIRED


__all__ = [
    'PinnedBuffer',
    'PinnedBufferFallback',
    'buffer_storage_supported',
    'create_pinned_buffer',
    'is_busy',
]
