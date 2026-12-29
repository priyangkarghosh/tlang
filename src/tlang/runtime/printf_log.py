# -------------------------------------------------------------
# @file          printf_log.py
# @author        Priyangkar Ghosh
# @created       2026-09-10
# @description   The Python side of `printf(...)`: the buffer it writes to, and reading its lines
#                back. `printf_glsl.py` is the GLSL side.
# @license       MIT
# -------------------------------------------------------------

import logging
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import regex as re
from moderngl import Context

from tlang.errors import SourceLocation, TlangError
from tlang.runtime.pinned_buffer import create_pinned_buffer

logger = logging.getLogger(__name__)

# The buffer is a ring of fixed-size records, with `ready` saying whose turn each slot is (Vyukov's
# bounded queue):
#
#     buffer TlangPrintfLog {
#         uint tlang_pf_reserved;        // positions claimed so far
#         uint tlang_pf_dropped;         // records that found the ring full
#         uint tlang_pf_ready[CAPACITY];
#         uint tlang_pf_data[];          // per slot, the call site's id, then its arguments
#     };
#
# - `ready[slot] == pos`: free. A thread claims it by moving `reserved` from `pos` to `pos + 1`.
# - `ready[slot] == pos + 1`: written. Python reads it, then sets `pos + CAPACITY` to free it.
#
# A thread that finds its slot taken drops the record and leaves `reserved` alone. A plain
# `atomicAdd` would leave a gap there, which Python could never read past.
MAX_PRINTF_ARGS = 8  # every record has room for this many
RECORD_WORDS = 1 + MAX_PRINTF_ARGS
RECORD_BYTES = RECORD_WORDS * 4

HEADER_WORDS = 2
HEADER_BYTES = HEADER_WORDS * 4

DEFAULT_LOG_CAPACITY = 4096  # records

# tries a thread gets at a slot, as each can be lost to another thread. one dispatch gets about
# twice this many records through, whatever the ring's capacity
CAS_SPIN_LIMIT = 64

BUFFER_HANDLE = 'TlangPrintfLog'
RESERVED_FIELD = 'tlang_pf_reserved'
DROPPED_FIELD = 'tlang_pf_dropped'
READY_FIELD = 'tlang_pf_ready'
DATA_FIELD = 'tlang_pf_data'

VALUE_SPECIFIERS = ('d', 'u', 'f', 'x')


def buffer_size_for_capacity(capacity: int) -> int:
    return HEADER_BYTES + capacity * 4 + capacity * RECORD_BYTES


@dataclass(slots=True, frozen=True)
class PrintfCallSite:
    """One `printf(...)` in the GLSL."""
    module: str
    line: int
    format_id: int
    format: str
    specifiers: tuple[str, ...]

    @property
    def location(self) -> SourceLocation:
        return SourceLocation(self.module, self.line)


class PrintfTable:
    """Every `printf(...)` in a tree, by the id that its records carry."""

    __slots__ = ('_formats', '_format_list', '_callsites')

    def __init__(self) -> None:
        self._formats: dict[str, int] = {}
        self._format_list: list[str] = []
        self._callsites: list[PrintfCallSite] = []

    def intern_format(self, text: str) -> int:
        if (fid := self._formats.get(text)) is not None: return fid
        fid = len(self._format_list)
        self._formats[text] = fid
        self._format_list.append(text)
        return fid

    def register_callsite(
        self, module: str, line: int, format_text: str, specifiers: list[str],
    ) -> int:
        format_id = self.intern_format(format_text)
        callsite_id = len(self._callsites)
        self._callsites.append(
            PrintfCallSite(module, line, format_id, format_text, tuple(specifiers)))
        return callsite_id

    def callsite(self, callsite_id: int) -> PrintfCallSite:
        return self._callsites[callsite_id]

    def format(self, format_id: int) -> str:
        return self._format_list[format_id]

    def __len__(self) -> int:
        return len(self._callsites)

    def snapshot(self) -> tuple[list[str], list['PrintfCallSite']]:
        return list(self._format_list), list(self._callsites)

    def restore(self, formats: list[str], callsites: list['PrintfCallSite']) -> None:
        """Goes back to a `snapshot()`. In place, as a `PrintfLog` holds this table."""
        self._format_list = list(formats)
        self._formats = {text: fid for fid, text in enumerate(self._format_list)}
        self._callsites = list(callsites)


_SPEC_PATTERN = re.compile(r'%(.)')
_PY_SPEC = {'d': '%d', 'u': '%d', 'f': '%f', 'x': '%x', '%': '%%'}


def to_python_format(fmt: str) -> str:
    return _SPEC_PATTERN.sub(lambda m: _PY_SPEC[m.group(1)], fmt)


def format_record(callsite: PrintfCallSite, values: tuple) -> str:
    """A record as the line to show: `module:line  message`."""
    msg = to_python_format(callsite.format) % tuple(values)
    return f'{callsite.location}  {msg.rstrip(chr(10))}'


def decode_records_numpy(raw: bytes, count: int, table: PrintfTable) -> list[tuple[int, tuple]]:
    """The call-site id and values of each record in `raw`."""
    if count == 0: return []
    arr = np.frombuffer(raw, dtype='<u4', count=count * RECORD_WORDS).reshape(count, RECORD_WORDS)
    callsite_ids = arr[:, 0]
    out: list[tuple | None] = [None] * count

    for cid in np.unique(callsite_ids).tolist():
        cid = int(cid)
        idxs = np.nonzero(callsite_ids == cid)[0]
        specifiers = table.callsite(cid).specifiers
        n = len(specifiers)
        cols = arr[idxs, 1:1 + n]

        decoded_cols = []
        for k, spec in enumerate(specifiers):
            col = cols[:, k]
            if spec in ('u', 'x'):
                decoded_cols.append(col.astype(np.int64))
            elif spec == 'd':
                decoded_cols.append(col.view(np.int32).astype(np.int64))
            elif spec == 'f':
                decoded_cols.append(col.view(np.float32).astype(np.float64))
            else:  # pragma: no cover
                raise TlangError(f"printf: unknown specifier '{spec}' in decoded call site {cid}")

        # by column, as one array of ints and floats would turn the ints to floats
        rows = (list(zip(*(col.tolist() for col in decoded_cols))) if decoded_cols
                else [()] * len(idxs))
        for pos, idx in enumerate(idxs.tolist()):
            out[idx] = (cid, rows[pos])

    return out  # type: ignore[return-value]


class PrintfLog:
    """The buffer that every `printf(...)` of a `ShaderManager(debug=True)` writes to.

    It is pinned, so that a thread without a GL context can read it.
    """

    __slots__ = ('_ctx', '_capacity', '_table', '_buffer', '_read_cursor', '_lock')

    def __init__(
        self, ctx: Context, table: PrintfTable, capacity: int = DEFAULT_LOG_CAPACITY,
    ) -> None:
        if capacity <= 0:
            raise TlangError(f"printf log capacity must be positive, got {capacity}")
        self._ctx = ctx
        self._capacity = capacity
        self._table = table
        self._buffer = create_pinned_buffer(ctx, buffer_size_for_capacity(capacity))
        self._read_cursor = 0  # the next position to read
        self._lock = threading.Lock()  # against the streaming thread
        self.clear()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def buffer(self):
        """The buffer. tlang binds it."""
        return self._buffer

    @property
    def table(self) -> PrintfTable:
        return self._table

    @property
    def is_pinned(self) -> bool:
        return self._buffer.is_pinned

    def clear(self) -> None:
        """Forgets every record."""
        header = struct.pack('<II', 0, 0)
        ready_init = np.arange(self._capacity, dtype='<u4').tobytes()
        with self._lock:
            self._wait_for_gpu()
            self._buffer.write(header + ready_init)
            self._read_cursor = 0

    def _wait_for_gpu(self) -> None:
        self._ctx.memory_barrier()
        self._buffer.fence()
        self._buffer.wait()

    def _fetch(self, offset: int, size: int, *, use_mapping: bool) -> bytes:
        if use_mapping:
            if not self._buffer.is_pinned:
                raise TlangError("printf log has no real mapping (GL_ARB_buffer_storage fallback) "
                                 "-- poll with use_mapping=False")
            return bytes(self._buffer.mapping[offset:offset + size])
        return self._buffer.read(size, offset=offset)

    def _mark_slots_free(self, slot: int, packed: bytes, *, use_mapping: bool) -> None:
        offset = HEADER_BYTES + slot * 4
        if use_mapping:
            self._buffer.mapping[offset:offset + len(packed)] = packed
        else:
            self._buffer.write(packed, offset=offset, sync=False)

    def poll(self, *, use_mapping: bool) -> list[tuple[int, tuple]]:
        """The call-site id and values of each new record.

        With `use_mapping` it makes no GL call, and doesn't wait for the GPU.
        """
        with self._lock: return self._poll(use_mapping=use_mapping)

    def _poll(self, *, use_mapping: bool) -> list[tuple[int, tuple]]:
        if not use_mapping: self._wait_for_gpu()
        r = self._read_cursor
        ready_raw = self._fetch(HEADER_BYTES, self._capacity * 4, use_mapping=use_mapping)
        ready = np.frombuffer(ready_raw, dtype='<u4')

        start_slot = r % self._capacity
        positions = np.arange(r, r + self._capacity, dtype=np.int64)
        published = np.roll(ready, -start_slot) == (positions + 1).astype('<u4')
        n_ready = self._capacity if published.all() else int(published.argmin())
        if n_ready == 0: return []

        data_offset = HEADER_BYTES + self._capacity * 4
        first_chunk = min(n_ready, self._capacity - start_slot)
        chunks = [(start_slot, first_chunk)]
        if n_ready > first_chunk:
            chunks.append((0, n_ready - first_chunk))

        raw = b''.join(
            self._fetch(
                data_offset + slot0 * RECORD_BYTES, cnt * RECORD_BYTES, use_mapping=use_mapping)
            for slot0, cnt in chunks
        )
        results = decode_records_numpy(raw, n_ready, self._table)

        freed = (positions[:n_ready] + self._capacity).astype('<u4').tobytes()
        for slot0, cnt in chunks:
            packed, freed = freed[:cnt * 4], freed[cnt * 4:]
            self._mark_slots_free(slot0, packed, use_mapping=use_mapping)
        self._read_cursor = r + n_ready
        return results

    @property
    def dropped(self) -> int:
        self._wait_for_gpu()
        _reserved, dropped = struct.unpack('<II', self._fetch(0, HEADER_BYTES, use_mapping=False))
        return int(dropped)

    def release(self) -> None:
        with self._lock: self._buffer.release()


class PrintfStream:
    """What shaders `printf(...)`, as `shaders.stdout`.

    Example:
        for line in shaders.stdout.drain(): print(line)

        shaders.stdout.stream(print)  # or as they come, until stop()
    """

    __slots__ = ('_log', '_thread', '_stop_event')

    def __init__(self, log: PrintfLog) -> None:
        self._log = log
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    @property
    def dropped(self) -> int:
        """How many records were lost: the log was full, or too many threads printed."""
        return self._log.dropped

    @property
    def capacity(self) -> int:
        return self._log.capacity

    def clear(self) -> None:
        """Forgets every record, and how many were dropped."""
        self._log.clear()

    @staticmethod
    def _dedup(lines: list[str]) -> list[str]:
        """Runs of one line become that line and a count."""
        out: list[str] = []
        last: str | None = None
        run = 0

        def flush():
            if last is None: return
            out.append(last if run == 1 else f'{last}  (x{run})')

        for line in lines:
            if line == last:
                run += 1
                continue
            flush()
            last, run = line, 1
        flush()
        return out

    def _formatted(self, use_mapping: bool, *, dedup: bool) -> list[str]:
        records = self._log.poll(use_mapping=use_mapping)
        lines = [self._line(self._log.table.callsite(cid), values) for cid, values in records]
        return self._dedup(lines) if dedup else lines

    @staticmethod
    def _line(callsite: PrintfCallSite, values: tuple) -> str:
        # the records of a poll are gone from the buffer, so one bad line must not lose the others
        try: return format_record(callsite, values)
        except (KeyError, TypeError, ValueError) as error:
            logger.warning('printf at %s: %r takes no %s: %s',
                           callsite.location, callsite.format, values, error)
            return f'{callsite.location}  {callsite.format!r} {values}'

    def drain(self, *, dedup: bool = True) -> list[str]:
        """Returns the lines since the last time. Waits for the GPU.

        With `dedup`, a line repeated in a row comes once with a count.
        """
        return self._formatted(use_mapping=False, dedup=dedup)

    def stream(
        self, sink: Callable[[str], None] = print, *,
        poll_interval: float = 0.02, rate_limit: float | None = 200.0, dedup: bool = True,
    ) -> None:
        """Calls `sink` with each line, on a thread of its own, until `stop()`.

        At most `rate_limit` lines a second get through. The rest are counted. An exception from
        `sink` is logged, and the next line still comes.
        """
        if self._thread is not None and self._thread.is_alive():
            raise TlangError("printf stream is already running -- call stop() first")

        use_mapping = self._log.is_pinned  # the thread has no GL context
        if not use_mapping:
            logger.warning(
                "printf stream: GL_ARB_buffer_storage unavailable -- streaming thread will "
                "call .read() across threads, which most GL bindings do not guarantee is "
                "safe; prefer drain() from the render thread instead"
            )

        self._stop_event.clear()

        def _send(line: str) -> None:
            try: sink(line)
            except Exception: logger.exception('printf stream: the sink raised on %r', line)

        def _run() -> None:
            bucket = rate_limit if rate_limit is not None else 0.0
            last_refill = time.monotonic()
            suppressed = 0
            while not self._stop_event.is_set():
                for line in self._formatted(use_mapping, dedup=dedup):
                    if rate_limit is not None:
                        now = time.monotonic()
                        bucket = min(rate_limit, bucket + (now - last_refill) * rate_limit)
                        last_refill = now
                        if bucket < 1.0:
                            suppressed += 1
                            continue
                        bucket -= 1.0
                    if suppressed:
                        _send(f'... {suppressed} line(s) suppressed by rate limit ...')
                        suppressed = 0
                    _send(line)
                self._stop_event.wait(poll_interval)
            if suppressed: _send(f'... {suppressed} line(s) suppressed by rate limit ...')

        self._thread = threading.Thread(target=_run, name='tlang-printf-stream', daemon=True)
        self._thread.start()

    def stop(self, *, timeout: float = 2.0) -> None:
        """Stops `stream()`."""
        if self._thread is None: return
        self._stop_event.set()
        self._thread.join(timeout=timeout)
        self._thread = None

    def release(self) -> None:
        self.stop()
        self._log.release()


__all__ = [
    'MAX_PRINTF_ARGS', 'RECORD_WORDS', 'RECORD_BYTES', 'HEADER_WORDS', 'HEADER_BYTES',
    'DEFAULT_LOG_CAPACITY', 'VALUE_SPECIFIERS',
    'BUFFER_HANDLE', 'RESERVED_FIELD', 'DROPPED_FIELD', 'READY_FIELD', 'DATA_FIELD',
    'CAS_SPIN_LIMIT',
    'buffer_size_for_capacity', 'to_python_format', 'format_record', 'decode_records_numpy',
    'PrintfCallSite', 'PrintfTable', 'PrintfLog', 'PrintfStream',
]
