# -------------------------------------------------------------
# @file          entry_store.py
# @description   Keeps the parts of a build on disk, for a build that has some of them the same: each
#                stage's GLSL, and each compiled program.
# @license       MIT
# -------------------------------------------------------------

import hashlib
import json
import logging
import os
import struct
import zlib
from collections.abc import Callable, Iterable, Mapping, Sized
from pathlib import Path
from typing import NamedTuple

from tlang.compiler.access_scan import Writes
from tlang.compiler.build_cache import (
    MAX_DECOMPRESSED, default_cache_dir, dependency_versions, prune_directory, tlang_fingerprint,
    write_whole,
)
from tlang.compiler.program_binary import ProgramBinary

logger = logging.getLogger(__name__)

_DIGEST_BYTES = hashlib.sha256().digest_size
_FORMAT = struct.Struct('<I')


def hashed(*parts: str) -> str:
    """The key of an entry that `parts` decide."""
    text = ''.join(f'{len(part)}:{part}' for part in parts)
    return hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest()


class EntryStore:
    """Files of bytes by a `hashed` key. A damaged one is a miss."""

    suffix: str

    def __init__(self, directory: str | os.PathLike | None) -> None:
        self.directory = Path(directory) if directory is not None else default_cache_dir()

    def forget(self, key: str) -> None:
        try: self._path(key).unlink()
        except OSError: pass

    def _path(self, key: str) -> Path:
        return self.directory / f'{key}{self.suffix}'

    def _load(self, key: str) -> bytes | None:
        path = self._path(key)
        try:
            blob = path.read_bytes()
            os.utime(path)
        except OSError: return None

        # a driver may crash on a damaged binary
        packed = blob[_DIGEST_BYTES:]
        if hashlib.sha256(packed).digest() == blob[:_DIGEST_BYTES]:
            return zlib.decompressobj().decompress(packed, MAX_DECOMPRESSED)
        logger.warning("Ignoring damaged shader cache entry %s", path)
        return None

    def _save(self, entries: Mapping[str, bytes]) -> None:
        if not entries: return
        try:
            for key, data in entries.items():
                packed = zlib.compress(data, 1)
                write_whole(self._path(key), hashlib.sha256(packed).digest() + packed)
            prune_directory(self.directory)
        except OSError as e:
            logger.warning("Could not write shader cache entries under %s: %s", self.directory, e)


class BinaryStore(EntryStore):
    """Compiled programs. A driver's own cache is shared with every other app, and drops some."""

    suffix = '.program'

    def get(self, keys: Iterable[str]) -> dict[str, ProgramBinary]:
        """Those of `keys` that it has."""
        found = {}
        for key in keys:
            if (blob := self._load(key)) is None: continue
            found[key] = ProgramBinary(_FORMAT.unpack_from(blob)[0], blob[_FORMAT.size:])
        return found

    def put(self, binaries: Mapping[str, ProgramBinary]) -> None:
        self._save({key: _FORMAT.pack(kind) + data for key, (kind, data) in binaries.items()})


class Stage(NamedTuple):
    """A stage's GLSL, without what it doesn't use."""
    src: str
    needed: str  # functions to put above it
    images: dict[str, str]  # the image made for each sampler written, and the sampler
    writes: Writes


class StageStore(EntryStore):
    """Stages, as they were made."""

    suffix = '.stage'

    def __init__(self, directory: str | os.PathLike | None, warnings: Sized) -> None:
        """`warnings` grows by those that are logged. A stage that has one isn't kept."""
        super().__init__(directory)
        self._warnings = warnings
        self._made: dict[str, bytes] = {}

    def reduced(self, key: str, make: Callable[[], Stage]) -> Stage:
        """What `make` gives, or gave for the same `key`."""
        key = hashed(tlang_fingerprint(), repr(dependency_versions()), key)
        if (blob := self._load(key)) is not None:
            src, needed, images, writes = json.loads(blob)
            return Stage(src, needed, images, tuple(writes))
        before = len(self._warnings)
        made = make()
        if len(self._warnings) == before: self._made[key] = json.dumps(made).encode()
        return made

    def save(self) -> None:
        """Writes the new ones."""
        self._save(self._made)
        self._made = {}
