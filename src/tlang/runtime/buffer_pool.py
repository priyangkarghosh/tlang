# -------------------------------------------------------------
# @file          buffer_pool.py
# @author        Priyangkar Ghosh
# @created       2025-09-03
# @description   BufferPool: buffers by name, and scratch buffers that are reused.
# @license       MIT
# -------------------------------------------------------------

import logging
from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

from moderngl import Buffer, Context

from tlang.errors import TlangError
from tlang.runtime.binding_shadow import death_epoch, forget_buffer
from tlang.runtime.pinned_buffer import PinnedBuffer, PinnedBufferFallback, create_pinned_buffer

logger = logging.getLogger(__name__)

PinnedBufferLike = PinnedBuffer | PinnedBufferFallback

_POISON_BYTE = b'\xCD'


def clear_buffer(
    buffer: Buffer, pattern: bytes | None = None, *, size: int = -1, offset: int = 0,
) -> None:
    """Fills a buffer with zeros, or with `pattern` repeated."""
    buffer.clear(size=size, offset=offset, chunk=pattern)


def _release(buf) -> None:
    forget_buffer(buf)
    buf.release()


@dataclass(slots=True, frozen=True)
class BufferPoolMetrics:
    """A `BufferPool`'s usage at one moment."""
    bytes_pooled: int  # scratch, free
    bytes_checked_out: int  # scratch, in use
    high_water_mark: int  # the most scratch there has been
    hits: int  # alloc_temp() calls that reused a buffer
    misses: int  # and those that made one
    persistent_bytes: int
    persistent_count: int


class TempHandle:
    """A scratch buffer from `alloc_temp()`. Works as a `moderngl.Buffer`.

    Using it after `free_temp()` raises.
    """
    __slots__ = ('_buffer', '_size_class', '_requested_size', '_alive', '_tag')

    def __init__(
        self, buffer: Buffer, size_class: int, requested_size: int, tag: str | None = None,
    ) -> None:
        self._buffer = buffer
        self._size_class = size_class
        self._requested_size = requested_size
        self._alive = True
        self._tag = tag

    def _kill(self) -> Buffer:
        if not self._alive: raise TlangError("Buffer handle already freed (double free)")
        self._alive = False
        death_epoch[0] += 1
        return self._buffer

    @property
    def alive(self) -> bool:
        return self._alive

    @property
    def size_class(self) -> int:
        return self._size_class

    @property
    def requested_size(self) -> int:
        return self._requested_size

    @property
    def tag(self) -> str | None:
        return self._tag

    def __getattr__(self, item: str):
        if not self._alive:
            raise TlangError(
                f"Use of buffer handle after free: '{item}' accessed on a freed temp buffer")
        return getattr(self._buffer, item)

    def __repr__(self) -> str:
        state = 'alive' if self._alive else 'freed'
        tagged = f" tag='{self._tag}'" if self._tag else ''
        return (f'<TempHandle size_class={self._size_class} requested={self._requested_size}'
                f'{tagged} {state}>')


class BufferPool(Mapping[str, Buffer]):
    """Buffers by name, and scratch buffers that are reused.

    Example:
        pool = BufferPool(ctx)
        pool.persistent_buffer('Particles', size=1 << 20)

        kernel.buffer_source = pool
        with pool.temp(4096, tag='Sorted'):
            kernel.dispatch()

    `persistent_buffer()` makes a buffer that stays, `alloc_temp()` one to be reused, and
    `alloc_pinned()` one the CPU reads and writes directly. They share one namespace.

    With `debug_poison`, freed scratch buffers are filled with 0xCD, so a late read is easy to see.
    """

    def __init__(self, ctx: Context, min_size: int = 256, *, debug_poison: bool = False) -> None:
        self._ctx = ctx
        self._min_size = min_size
        self.debug_poison = debug_poison

        self._persistent: dict[str, Buffer] = {}
        self._pinned: dict[str, PinnedBufferLike] = {}
        self._pinned_untagged: list[PinnedBufferLike] = []

        self._free: dict[int, list[Buffer]] = {}  # per size class
        self._checked_out: dict[int, TempHandle] = {}  # by its buffer's id
        self._frame_stack: list[list[TempHandle]] = []  # innermost frame() last
        self._tags: dict[str, TempHandle] = {}

        self._bytes_pooled = 0
        self._bytes_checked_out = 0
        self._high_water_mark = 0
        self._hits = 0
        self._misses = 0

    def __getitem__(self, name: str) -> Buffer:
        if (buf := self._persistent.get(name)) is not None: return buf
        if (buf := self._pinned.get(name)) is not None: return buf
        if (handle := self._tags.get(name)) is not None: return handle
        raise KeyError(name)

    def __contains__(self, name: object) -> bool:
        return name in self._persistent or name in self._pinned or name in self._tags

    def __iter__(self) -> Iterator[str]:
        yield from self._persistent
        yield from self._pinned
        yield from self._tags

    def __len__(self) -> int:
        return len(self._persistent) + len(self._pinned) + len(self._tags)

    def persistent_names(self) -> tuple[str, ...]:
        """The persistent buffers' names, in the order they were made."""
        return tuple(self._persistent)

    def _claim_name(self, name: str, kind: str) -> None:
        if name in self._persistent:
            raise TlangError(
                f"Cannot register {kind} '{name}': a persistent buffer '{name}' already exists")
        if name in self._pinned:
            raise TlangError(
                f"Cannot register {kind} '{name}': a pinned buffer '{name}' already exists")
        if name in self._tags:
            raise TlangError(
                f"Cannot register {kind} '{name}': a temporary is already tagged '{name}'")

    def _align(self, size: int) -> int:
        # the next power of two
        if size < 0: raise TlangError(f"Buffer size must be non-negative, got {size}")
        return 1 << (max(size, self._min_size) - 1).bit_length()

    def persistent_buffer(
        self, name: str, contents: bytes | None = None, size: int | None = None,
        dynamic: bool = True,
    ) -> Buffer:
        """Returns the buffer of this name, creating it the first time.

        It lives until `clear()`.
        """
        if (ret := self._persistent.get(name)) is not None: return ret
        self._claim_name(name, 'persistent buffer')
        if contents is not None: buf = self._ctx.buffer(data=contents, dynamic=dynamic)
        elif size is not None: buf = self._ctx.buffer(reserve=size, dynamic=dynamic)
        else: raise TlangError("No buffer size or content was provided")

        self._persistent[name] = buf
        logger.debug(f"Created persistent buffer '{name}' of size {buf.size}")
        return buf

    def alloc_pinned(
        self, size: int, *, tag: str | None = None, read: bool = True, write: bool = True,
    ) -> PinnedBufferLike:
        """Makes a buffer whose memory the CPU reads and writes directly: see `PinnedBuffer`.

        With a `tag`, `pool[tag]` is this buffer. It lives until `free_pinned()` or `clear()`.
        """
        if tag is not None: self._claim_name(tag, 'pinned buffer')
        buf = create_pinned_buffer(self._ctx, size, read=read, write=write)
        if tag is not None: self._pinned[tag] = buf
        else: self._pinned_untagged.append(buf)
        logger.debug(
            f"Allocated pinned buffer of size {size} (tag={tag!r}, is_pinned={buf.is_pinned})")
        return buf

    def free_pinned(self, tag_or_buffer: 'str | PinnedBufferLike') -> None:
        """Releases a pinned buffer, given its tag or the buffer."""
        if isinstance(tag_or_buffer, str):
            buf = self._pinned.pop(tag_or_buffer, None)
            if buf is None: raise TlangError(f"No pinned buffer tagged '{tag_or_buffer}'")
        else:
            buf = tag_or_buffer
            if buf in self._pinned_untagged:
                self._pinned_untagged.remove(buf)
            elif (tag := next((k for k, v in self._pinned.items() if v is buf), None)) is not None:
                del self._pinned[tag]
            else:
                raise TlangError("free_pinned was given a buffer this pool did not allocate")
        buf.release()

    def alloc_temp(self, size: int, *, zero: bool = False, tag: str | None = None) -> TempHandle:
        """Returns a scratch buffer of at least `size` bytes. `free_temp()` gives it back.

        It holds whatever the last user left, unless `zero`. With a `tag`, `pool[tag]` is this
        buffer until it is freed.
        """
        if tag is not None: self._claim_name(tag, 'tagged temp')

        aligned = self._align(size)
        bucket = self._free.get(aligned)
        if bucket:
            buf = bucket.pop()
            self._bytes_pooled -= aligned
            self._hits += 1
            logger.debug(f"Reusing pooled buffer of size {aligned} for request {size}")
        else:
            buf = self._ctx.buffer(reserve=aligned, dynamic=True)
            self._misses += 1
            logger.info(f"Allocating new buffer of size {aligned} for request {size}")

        if zero: clear_buffer(buf)

        handle = TempHandle(buf, aligned, size, tag)
        self._checked_out[id(buf)] = handle
        self._bytes_checked_out += aligned
        self._high_water_mark = max(
            self._high_water_mark, self._bytes_pooled + self._bytes_checked_out)
        if self._frame_stack: self._frame_stack[-1].append(handle)
        if tag is not None: self._tags[tag] = handle
        return handle

    def free_temp(self, handle: TempHandle) -> None:
        """Gives a scratch buffer back, to be reused. Its tag is free again too."""
        if not isinstance(handle, TempHandle):
            raise TlangError(f"free_temp expects a TempHandle, got {type(handle).__name__}")
        tag = handle.tag
        if handle.alive and self._checked_out.get(id(handle._buffer)) is not handle:
            raise TlangError("Buffer handle was not tracked as checked out by this pool")
        buf = handle._kill()
        self._checked_out.pop(id(buf))

        if tag is not None: self._tags.pop(tag, None)

        self._bytes_checked_out -= handle.size_class
        if self.debug_poison: clear_buffer(buf, _POISON_BYTE)
        self._free.setdefault(handle.size_class, []).append(buf)
        self._bytes_pooled += handle.size_class
        logger.debug(f"Returned buffer of size {handle.size_class} to pool")

    @contextmanager
    def temp(
        self, size: int, *, zero: bool = False, tag: str | None = None,
    ) -> Generator[TempHandle]:
        """A scratch buffer for the length of a `with` block."""
        handle = self.alloc_temp(size, zero=zero, tag=tag)
        try:
            yield handle
        finally:
            if handle.alive: self.free_temp(handle)

    @contextmanager
    def frame(self) -> Generator[None]:
        """Frees every scratch buffer allocated in the `with` block. Frames can nest."""
        self._frame_stack.append([])
        try:
            yield
        finally:
            pending = self._frame_stack.pop()
            for handle in pending:
                if handle.alive: self.free_temp(handle)

    def metrics(self) -> BufferPoolMetrics:
        persistent_bytes = sum(buf.size for buf in self._persistent.values())
        return BufferPoolMetrics(
            bytes_pooled=self._bytes_pooled,
            bytes_checked_out=self._bytes_checked_out,
            high_water_mark=self._high_water_mark,
            hits=self._hits,
            misses=self._misses,
            persistent_bytes=persistent_bytes,
            persistent_count=len(self._persistent),
        )

    def trim(self) -> int:
        """Releases the scratch buffers that nothing is using. Returns how many bytes."""
        released = self._bytes_pooled
        for bucket in self._free.values():
            for buf in bucket: _release(buf)
        self._free.clear()
        self._bytes_pooled = 0
        if released: logger.info(f"Trimmed {released} bytes of idle pooled buffers")
        return released

    def clear(self) -> None:
        """Releases every buffer, even those in use."""
        if self._checked_out:
            logger.warning(
                f"Clearing BufferPool with {len(self._checked_out)} buffer(s) still checked out")

        for buf in self._persistent.values(): _release(buf)
        for buf in self._pinned.values(): buf.release()
        for buf in self._pinned_untagged: buf.release()
        for bucket in self._free.values():
            for buf in bucket: _release(buf)
        for handle in list(self._checked_out.values()):
            _release(handle._kill())

        self._persistent.clear()
        self._pinned.clear()
        self._pinned_untagged.clear()
        self._free.clear()
        self._checked_out.clear()
        for handles in self._frame_stack: handles.clear()  # an open frame() still pops its own
        self._tags.clear()
        self._bytes_pooled = 0
        self._bytes_checked_out = 0

        logger.info("Cleared all buffers from pool and persistent storage")
