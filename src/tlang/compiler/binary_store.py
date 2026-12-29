# -------------------------------------------------------------
# @file          binary_store.py
# @description   Keeps compiled programs on disk. A driver's own cache is shared with every other
#                app, and drops what it has no room for.
# @license       MIT
# -------------------------------------------------------------

import hashlib
import logging
import os
import struct
import zlib
from collections.abc import Iterable, Mapping
from pathlib import Path

from tlang.compiler.build_cache import (
    MAX_DECOMPRESSED, default_cache_dir, prune_directory, write_whole,
)
from tlang.compiler.program_binary import ProgramBinary

logger = logging.getLogger(__name__)

SUFFIX = '.program'
# a hash of the rest, then the binary's format. A driver may crash on a damaged binary
_HEADER = struct.Struct('<32sI')


class BinaryStore:
    """Compiled programs by `Compiled.key`. A bad entry is a miss."""

    def __init__(self, directory: str | os.PathLike | None) -> None:
        self.directory = Path(directory) if directory is not None else default_cache_dir()

    def get(self, keys: Iterable[str]) -> dict[str, ProgramBinary]:
        """Those of `keys` that it has."""
        found = {}
        for key in keys:
            path = self._path(key)
            try:
                blob = path.read_bytes()
                os.utime(path)
            except OSError: continue
            try: found[key] = _decode(blob)
            except (ValueError, struct.error, zlib.error) as e:
                logger.warning("Ignoring unreadable program cache entry %s: %s", path, e)
        return found

    def put(self, binaries: Mapping[str, ProgramBinary]) -> None:
        if not binaries: return
        try:
            for key, binary in binaries.items(): write_whole(self._path(key), _encode(binary))
            prune_directory(self.directory)
        except OSError as e:
            logger.warning("Could not write compiled programs under %s: %s", self.directory, e)

    def forget(self, key: str) -> None:
        try: self._path(key).unlink()
        except OSError: pass

    def _path(self, key: str) -> Path:
        return self.directory / f'{key}{SUFFIX}'


def _digest(kind: int, packed: bytes) -> bytes:
    return hashlib.sha256(struct.pack('<I', kind) + packed).digest()


def _encode(binary: ProgramBinary) -> bytes:
    packed = zlib.compress(binary.data, 1)
    return _HEADER.pack(_digest(binary.format, packed), binary.format) + packed


def _decode(blob: bytes) -> ProgramBinary:
    digest, kind = _HEADER.unpack_from(blob)
    packed = blob[_HEADER.size:]
    if digest != _digest(kind, packed): raise ValueError('it is damaged')
    return ProgramBinary(kind, zlib.decompressobj().decompress(packed, MAX_DECOMPRESSED))
