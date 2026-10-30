# -------------------------------------------------------------
# @file          build_cache.py
# @author        Priyangkar Ghosh
# @created       2026-10-29
# @description   Caches a ShaderManager tree's front-end output (generated GLSL, binding canons,
#                reflection metadata) in-process and on disk, keyed by every build input.
# @license       MIT
# -------------------------------------------------------------

import hashlib
import logging
import os
import json
import sys
import tempfile
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger(__name__)

# Bump whenever a record's layout or meaning changes; it is part of every key.
FORMAT = 2

ENV_DISABLE = 'TLANG_CACHE'
ENV_DIR = 'TLANG_CACHE_DIR'
ENV_MAX_MB = 'TLANG_CACHE_MAX_MB'
DEFAULT_MAX_MB = 1024
MEMO_ENTRIES = 8


@dataclass(frozen=True)
class LogLine:
    logger: str
    level: int
    message: str


@dataclass
class TreeRecord:
    """Everything a successful `ShaderManager` build produced, minus GL objects: per module a
    `ShaderRecord` (see `tlang.compiler.shader`), the printf table's contents, and every
    WARNING-or-worse line the build logged, replayed in order on a hit."""
    shaders: dict[str, Any]
    printf_formats: list[str]
    printf_callsites: list[Any]
    log: list[LogLine] = field(default_factory=list)



# ---------------------------------------------------------------------------
# Disk encoding: JSON only, never pickle, so reading an entry can never run code. Every value
# is plain JSON or one of these tagged shapes, and only the whitelisted dataclasses and enums
# below are ever reconstructed; anything else fails the decode, which is a miss.
#   {"t": [...]}                tuple
#   {"fs": [...]}               frozenset
#   {"m": [[key, value], ...]}  dict (keys need not be strings)
#   {"e": "Enum", "v": value}   enum member
#   {"d": "Class", "f": {...}}  dataclass, by field name
# ---------------------------------------------------------------------------

def _classes() -> dict[str, type]:
    from tlang.compiler.shader import KernelPlan, ProgramPlan, ShaderRecord
    from tlang.frontend.interface_registry import ExternConst, InterfaceDecl, InterfaceKind, InterfaceMember
    from tlang.runtime.printf_log import PrintfCallSite
    from tlang.shader_stages import ShaderStage
    return {c.__name__: c for c in (
        TreeRecord, LogLine, ShaderRecord, KernelPlan, ProgramPlan, InterfaceDecl, InterfaceMember,
        ExternConst, PrintfCallSite, InterfaceKind, ShaderStage,
    )}


def _encode(value: Any, classes: dict[str, type]) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)) and not isinstance(value, Enum):
        return value
    if isinstance(value, Enum):
        if classes.get(type(value).__name__) is not type(value): raise TypeError(f'unregistered enum {type(value)!r}')
        return {'e': type(value).__name__, 'v': value.value}
    if is_dataclass(value) and not isinstance(value, type):
        if classes.get(type(value).__name__) is not type(value): raise TypeError(f'unregistered class {type(value)!r}')
        return {'d': type(value).__name__, 'f': {f.name: _encode(getattr(value, f.name), classes) for f in fields(value)}}
    if isinstance(value, tuple): return {'t': [_encode(v, classes) for v in value]}
    if isinstance(value, frozenset): return {'fs': sorted((_encode(v, classes) for v in value), key=repr)}
    if isinstance(value, list): return [_encode(v, classes) for v in value]
    if isinstance(value, dict): return {'m': [[_encode(k, classes), _encode(v, classes)] for k, v in value.items()]}
    raise TypeError(f'cannot encode {type(value)!r}')


def _decode(value: Any, classes: dict[str, type]) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)): return value
    if isinstance(value, list): return [_decode(v, classes) for v in value]
    if not isinstance(value, dict) or len(value) not in (1, 2): raise ValueError('malformed entry')
    if 't' in value: return tuple(_decode(v, classes) for v in value['t'])
    if 'fs' in value: return frozenset(_decode(v, classes) for v in value['fs'])
    if 'm' in value: return {_hashable(_decode(k, classes)): _decode(v, classes) for k, v in value['m']}
    if 'e' in value:
        cls = classes[value['e']]
        if not issubclass(cls, Enum): raise ValueError(f'{value["e"]} is not an enum')
        return cls(value['v'])
    if 'd' in value:
        cls = classes[value['d']]
        if not is_dataclass(cls): raise ValueError(f'{value["d"]} is not a dataclass')
        names = {f.name for f in fields(cls)}
        data = {k: _decode(v, classes) for k, v in value['f'].items()}
        if set(data) != names: raise ValueError(f'{value["d"]} fields do not match')
        return cls(**data)
    raise ValueError('malformed entry')


def _hashable(key: Any) -> Any:
    if isinstance(key, list): return tuple(_hashable(k) for k in key)
    return key


def encode_record(record: TreeRecord) -> bytes:
    payload = {'format': FORMAT, 'record': _encode(record, _classes())}
    return zlib.compress(json.dumps(payload, separators=(',', ':'), allow_nan=True).encode('utf-8'), 1)


def decode_record(blob: bytes) -> TreeRecord:
    payload = json.loads(zlib.decompress(blob).decode('utf-8'))
    if not isinstance(payload, dict) or payload.get('format') != FORMAT: raise ValueError('old or foreign format')
    record = _decode(payload['record'], _classes())
    if not isinstance(record, TreeRecord): raise TypeError(type(record).__name__)
    return record


def cache_enabled(flag: bool | None) -> bool:
    if flag is not None: return flag
    return os.environ.get(ENV_DISABLE, '1').strip().lower() not in ('0', 'false', 'off', 'no')


def default_cache_dir() -> Path:
    if (env := os.environ.get(ENV_DIR)): return Path(env)
    if sys.platform.startswith('win') and (local := os.environ.get('LOCALAPPDATA')):
        return Path(local) / 'tlang' / 'cache'
    base = os.environ.get('XDG_CACHE_HOME') or str(Path.home() / '.cache')
    return Path(base) / 'tlang'


_fingerprint: str | None = None


def tlang_fingerprint() -> str:
    """Hash of tlang's own version and every `.py` file in the package, so an edit to an
    editable install invalidates every record without a version bump."""
    global _fingerprint
    if _fingerprint is None:
        import tlang
        root = Path(tlang.__file__).resolve().parent
        h = hashlib.sha256(str(getattr(tlang, '__version__', '')).encode())
        for path in sorted(root.rglob('*.py')):
            h.update(path.relative_to(root).as_posix().encode() + b'\0')
            h.update(path.read_bytes() + b'\0')
        _fingerprint = h.hexdigest()
    return _fingerprint


def _canonical(value: Any) -> str:
    return f'{type(value).__module__}.{type(value).__qualname__}:{value!r}'


def tree_key(
    texts: Mapping[str, str], constants: Mapping[str, Any], version: str,
    flags: Mapping[str, Any], gl_info: Mapping[str, Any],
) -> str:
    """Key over every input a tree build reads: each module's name and text, the constants
    (type and repr), the GLSL version, the build flags, `gl_info` (`binding_registry.context_limits`:
    vendor, renderer, version and every limit the allocators read), tlang's own source and
    the record format."""
    h = hashlib.sha256()

    def put(*parts: str) -> None:
        for part in parts:
            h.update(part.encode('utf-8', 'surrogatepass'))
            h.update(b'\0')

    put('format', str(FORMAT), 'tlang', tlang_fingerprint(), 'python', sys.version, 'version', version)
    for name, value in sorted(flags.items()): put('flag', name, _canonical(value))
    for name, value in sorted(constants.items(), key=lambda kv: str(kv[0])): put('const', str(name), _canonical(value))
    for name, value in sorted(gl_info.items(), key=lambda kv: str(kv[0])): put('gl', str(name), _canonical(value))
    for name, text in sorted(texts.items()): put('module', name, hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest())
    return h.hexdigest()


class BuildCache:
    """Process-wide memo in front of an on-disk store. Records are treated as immutable by
    every consumer; a disk read that fails for any reason is a miss."""

    _memo: 'OrderedDict[str, TreeRecord]' = OrderedDict()

    def __init__(self, directory: str | os.PathLike | None) -> None:
        self.directory = Path(directory) if directory is not None else default_cache_dir()

    def _path(self, key: str) -> Path:
        return self.directory / f'{key}.tree'

    def get(self, key: str) -> tuple[TreeRecord | None, str]:
        if (record := BuildCache._memo.get(key)) is not None:
            BuildCache._memo.move_to_end(key)
            return record, 'memo'
        path = self._path(key)
        try:
            blob = path.read_bytes()
        except OSError:
            return None, 'miss'
        try:
            record = decode_record(blob)
        except Exception as e:
            logger.warning("Ignoring unreadable shader cache entry %s: %s", path, e)
            return None, 'miss'
        try: os.utime(path)
        except OSError: pass
        self._remember(key, record)
        return record, 'disk'

    def put(self, key: str, record: TreeRecord) -> None:
        self._remember(key, record)
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            blob = encode_record(record)
            fd, tmp = tempfile.mkstemp(dir=self.directory, prefix='.tmp-', suffix='.tree')
            try:
                with os.fdopen(fd, 'wb') as f: f.write(blob)
                os.replace(tmp, self._path(key))
            except BaseException:
                try: os.unlink(tmp)
                except OSError: pass
                raise
            self._prune()
        except Exception as e:
            logger.warning("Could not write shader cache entry under %s: %s", self.directory, e)

    @staticmethod
    def _remember(key: str, record: TreeRecord) -> None:
        BuildCache._memo[key] = record
        BuildCache._memo.move_to_end(key)
        while len(BuildCache._memo) > MEMO_ENTRIES: BuildCache._memo.popitem(last=False)

    def _prune(self) -> None:
        try: limit = float(os.environ.get(ENV_MAX_MB, DEFAULT_MAX_MB)) * 1024 * 1024
        except ValueError: limit = DEFAULT_MAX_MB * 1024 * 1024
        entries = []
        for path in self.directory.glob('*.tree'):
            try: st = path.stat()
            except OSError: continue
            entries.append((st.st_mtime, st.st_size, path))
        total = sum(size for _, size, _ in entries)
        if total <= limit: return
        for _, size, path in sorted(entries):
            if total <= 0.8 * limit: break
            try:
                path.unlink()
                total -= size
            except OSError:
                pass

    @staticmethod
    def clear_memo() -> None:
        BuildCache._memo.clear()


class LogCapture(logging.Handler):
    """Collects WARNING-or-worse records logged under `tlang` while a tree builds."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lines: list[LogLine] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(LogLine(record.name, record.levelno, record.getMessage()))
