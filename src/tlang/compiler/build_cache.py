# -------------------------------------------------------------
# @file          build_cache.py
# @author        Priyangkar Ghosh
# @created       2026-10-29
# @description   Caches a ShaderManager tree's front-end output (generated GLSL, binding canons,
#                reflection metadata) in-process and on disk, keyed by every build input.
# @license       MIT
# -------------------------------------------------------------

import contextvars
import hashlib
import json
import logging
import math
import os
import pickle
import sys
import tempfile
import time
import types
import typing
import zlib
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from importlib import metadata
from pathlib import Path
from typing import Any, Iterator, Mapping

logger = logging.getLogger(__name__)

# Bump whenever a record's layout or meaning changes; it is part of every key.
FORMAT = 3

ENV_DISABLE = 'TLANG_CACHE'
ENV_DIR = 'TLANG_CACHE_DIR'
ENV_MAX_MB = 'TLANG_CACHE_MAX_MB'
DEFAULT_MAX_MB = 1024
MEMO_ENTRIES = 8
# Bytes a single entry may decompress to; a larger one is treated as corrupt (a miss).
MAX_DECOMPRESSED = 256 * 1024 * 1024
# Seconds after which a leftover temp file from an interrupted write is deleted by a prune.
STALE_TEMP_SECONDS = 3600
TEMP_PREFIX = '.tmp-'
# Third-party packages whose behaviour feeds the generated text or its reflection.
DEPENDENCIES = ('jinja2', 'regex', 'moderngl')


@dataclass(frozen=True)
class LogLine:
    logger: str
    level: int
    message: str


@dataclass
class TreeRecord:
    """Everything a successful `ShaderManager` build produced, minus GL objects: per module a
    `ShaderRecord` (see `tlang.compiler.shader`), the printf table's contents, and every
    WARNING-or-worse line the front end logged, replayed in order on a hit."""
    shaders: dict[str, 'ShaderRecord']
    printf_formats: list[str]
    printf_callsites: list['PrintfCallSite']
    log: list[LogLine] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Disk encoding: JSON only, never pickle, so reading an entry can never run code. Every value
# is plain JSON or one of these tagged shapes, and only the whitelisted dataclasses and enums
# below are ever reconstructed, each field checked against its annotation; anything else fails
# the decode, which is a miss.
#   {"t": [...]}                tuple
#   {"fs": [...]}               frozenset
#   {"m": [[key, value], ...]}  dict (keys need not be strings)
#   {"e": "Enum", "v": value}   enum member
#   {"d": "Class", "f": {...}}  dataclass, by field name
# ---------------------------------------------------------------------------

_class_table: dict[str, type] | None = None
_hint_table: dict[type, dict[str, Any]] = {}


def _classes() -> dict[str, type]:
    global _class_table
    if _class_table is None:
        from tlang.compiler.shader import KernelPlan, ProgramPlan, ShaderRecord
        from tlang.frontend.interface_registry import ExternConst, InterfaceDecl, InterfaceKind, InterfaceMember
        from tlang.runtime.printf_log import PrintfCallSite
        from tlang.shader_stages import ShaderStage
        _class_table = {c.__name__: c for c in (
            TreeRecord, LogLine, ShaderRecord, KernelPlan, ProgramPlan, InterfaceDecl, InterfaceMember,
            ExternConst, PrintfCallSite, InterfaceKind, ShaderStage,
        )}
    return _class_table


def _hints(cls: type) -> dict[str, Any]:
    if (hints := _hint_table.get(cls)) is None:
        module = sys.modules[cls.__module__].__dict__
        hints = _hint_table[cls] = typing.get_type_hints(cls, globalns=module, localns=_classes())
    return hints


def _conforms(value: Any, hint: Any) -> bool:
    if hint is Any: return True
    if hint is None or hint is type(None): return value is None
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin is typing.Union or origin is types.UnionType:
        return any(_conforms(value, a) for a in args)
    if origin is dict:
        return isinstance(value, dict) and all(_conforms(k, args[0]) and _conforms(v, args[1]) for k, v in value.items())
    if origin is tuple:
        if not isinstance(value, tuple): return False
        if len(args) == 2 and args[1] is Ellipsis: return all(_conforms(v, args[0]) for v in value)
        return len(value) == len(args) and all(_conforms(v, a) for v, a in zip(value, args))
    if origin in (list, frozenset, set):
        return isinstance(value, origin) and all(_conforms(v, args[0]) for v in value)
    if hint is int: return type(value) is int
    if hint is float: return type(value) is float
    if hint is bool: return type(value) is bool
    if hint is str: return type(value) is str
    if isinstance(hint, type): return isinstance(value, hint)
    return False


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
    if 'm' in value: return {_decode(k, classes): _decode(v, classes) for k, v in value['m']}
    if 'e' in value:
        cls = classes[value['e']]
        if not issubclass(cls, Enum): raise ValueError(f'{value["e"]} is not an enum')
        return cls(value['v'])
    if 'd' in value:
        cls = classes[value['d']]
        if not is_dataclass(cls): raise ValueError(f'{value["d"]} is not a dataclass')
        hints = _hints(cls)
        data = {k: _decode(v, classes) for k, v in value['f'].items()}
        if set(data) != {f.name for f in fields(cls)}: raise ValueError(f'{value["d"]} fields do not match')
        for name, item in data.items():
            if not _conforms(item, hints[name]): raise TypeError(f'{value["d"]}.{name} has the wrong type')
        return cls(**data)
    raise ValueError('malformed entry')


def encode_record(record: TreeRecord, key: str) -> bytes:
    payload = {'format': FORMAT, 'key': key, 'record': _encode(record, _classes())}
    return zlib.compress(json.dumps(payload, separators=(',', ':'), allow_nan=True).encode('utf-8'), 1)


def decode_record(blob: bytes, key: str) -> TreeRecord:
    inflater = zlib.decompressobj()
    raw = inflater.decompress(blob, MAX_DECOMPRESSED)
    if inflater.unconsumed_tail: raise ValueError(f'decompresses past {MAX_DECOMPRESSED} bytes')
    if not inflater.eof: raise ValueError('truncated entry')
    payload = json.loads(raw.decode('utf-8'))
    if not isinstance(payload, dict) or payload.get('format') != FORMAT: raise ValueError('old or foreign format')
    if payload.get('key') != key: raise ValueError('entry belongs to another key')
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
_dependency_versions: tuple[tuple[str, str], ...] | None = None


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


def dependency_versions() -> tuple[tuple[str, str], ...]:
    global _dependency_versions
    if _dependency_versions is None:
        found = []
        for name in DEPENDENCIES:
            try: version = metadata.version(name)
            except metadata.PackageNotFoundError: version = str(getattr(sys.modules.get(name), '__version__', 'unknown'))
            found.append((name, version))
        _dependency_versions = tuple(found)
    return _dependency_versions


def _canonical(value: Any) -> str:
    """Type-qualified text for a key. Sets and dicts are canonicalised by sorting, so the text
    does not depend on the hash seed. Raises for a value it can't tell from another."""
    kind = f'{type(value).__module__}.{type(value).__qualname__}'
    if isinstance(value, (set, frozenset)):
        return f'{kind}:{{{",".join(sorted(_canonical(v) for v in value))}}}'
    if isinstance(value, dict):
        items = sorted(f'{_canonical(k)}={_canonical(v)}' for k, v in value.items())
        return f'{kind}:{{{",".join(items)}}}'
    if isinstance(value, (list, tuple)):
        return f'{kind}:[{",".join(_canonical(v) for v in value)}]'
    if value is None or isinstance(value, (bool, int, float, str, bytes)): return f'{kind}:{value!r}'
    # a repr may say less than the value: numpy's leaves out the middle of a long array
    return f'{kind}:{pickle.dumps(value).hex()}'


def tree_key(
    texts: Mapping[str, str], constants: Mapping[str, Any], version: str,
    flags: Mapping[str, Any], gl_info: Mapping[str, Any],
) -> str:
    """Key over every input a tree build reads: each module's name and text, the constants
    (see `_canonical`), the GLSL version, the build flags, `gl_info`
    (`binding_registry.context_limits`: vendor, renderer, version and every limit the allocators
    read), tlang's own source, the versions in `DEPENDENCIES`, Python's and the record format."""
    h = hashlib.sha256()

    def put(*parts: str) -> None:
        for part in parts:
            h.update(part.encode('utf-8', 'surrogatepass'))
            h.update(b'\0')

    put('format', str(FORMAT), 'tlang', tlang_fingerprint(), 'python', sys.version, 'version', version)
    for name, dep_version in dependency_versions(): put('dependency', name, dep_version)
    for name, value in sorted(flags.items()): put('flag', name, _canonical(value))
    for name, value in sorted(constants.items(), key=lambda kv: str(kv[0])): put('const', str(name), _canonical(value))
    for name, value in sorted(gl_info.items(), key=lambda kv: str(kv[0])): put('gl', str(name), _canonical(value))
    for name, text in sorted(texts.items()): put('module', name, hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest())
    return h.hexdigest()


def _size_limit() -> float:
    raw = os.environ.get(ENV_MAX_MB)
    if raw is None: return DEFAULT_MAX_MB * 1024 * 1024
    try:
        mb = float(raw)
        if not math.isfinite(mb) or mb <= 0: raise ValueError(raw)
    except ValueError:
        logger.warning("%s=%r is not a positive number of megabytes; using %d", ENV_MAX_MB, raw, DEFAULT_MAX_MB)
        mb = DEFAULT_MAX_MB
    return mb * 1024 * 1024


def prune_directory(directory: Path, pattern: str) -> None:
    """Delete the least recently used `pattern` entries until the directory is under 80 % of
    TLANG_CACHE_MAX_MB, once it is over it, and any temp file older than STALE_TEMP_SECONDS."""
    limit = _size_limit()
    now = time.time()
    entries = []
    for path in directory.glob(pattern):
        try: st = path.stat()
        except OSError: continue
        if path.name.startswith(TEMP_PREFIX):
            if now - st.st_mtime > STALE_TEMP_SECONDS:
                try: path.unlink()
                except OSError: pass
            continue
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
            record = decode_record(blob, key)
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
            blob = encode_record(record, key)
            fd, tmp = tempfile.mkstemp(dir=self.directory, prefix=TEMP_PREFIX, suffix='.tree')
            try:
                with os.fdopen(fd, 'wb') as f: f.write(blob)
                os.replace(tmp, self._path(key))
            except BaseException:
                try: os.unlink(tmp)
                except OSError: pass
                raise
            prune_directory(self.directory, '*.tree')
        except Exception as e:
            logger.warning("Could not write shader cache entry under %s: %s", self.directory, e)

    def forget(self, key: str) -> None:
        BuildCache._memo.pop(key, None)
        try: self._path(key).unlink()
        except OSError: pass

    @staticmethod
    def _remember(key: str, record: TreeRecord) -> None:
        BuildCache._memo[key] = record
        BuildCache._memo.move_to_end(key)
        while len(BuildCache._memo) > MEMO_ENTRIES: BuildCache._memo.popitem(last=False)

    @staticmethod
    def clear_memo() -> None:
        BuildCache._memo.clear()


# True while a Shader links GL objects; LogCapture skips those records, since a hit re-runs the
# link step and logs them live.
_linking: contextvars.ContextVar[bool] = contextvars.ContextVar('tlang_linking', default=False)


@contextmanager
def link_step() -> Iterator[None]:
    token = _linking.set(True)
    try: yield
    finally: _linking.reset(token)


class LogCapture(logging.Handler):
    """Collects WARNING-or-worse records logged under `tlang` by the front end while a tree
    builds. `capture()` lowers the `tlang` logger to WARNING for the build when its effective
    level is higher, and forwards only what the caller's own level would have let through."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lines: list[LogLine] = []
        self._forward_from: int | None = None
        self._others: list[logging.Handler] = []
        self._parent: logging.Logger | None = None
        self._unhandled = False

    def emit(self, record: logging.LogRecord) -> None:
        if not _linking.get():
            self.lines.append(LogLine(record.name, record.levelno, record.getMessage()))
        if self._forward_from is not None and record.levelno >= self._forward_from:
            for handler in self._others:
                if record.levelno >= handler.level: handler.handle(record)
            if self._parent is not None: self._parent.handle(record)
        elif self._unhandled and logging.lastResort is not None and record.levelno >= logging.lastResort.level:
            logging.lastResort.handle(record)  # what logging does when nothing else handles it

    @contextmanager
    def capture(self, name: str = 'tlang') -> Iterator['LogCapture']:
        target = logging.getLogger(name)
        level, propagate, handlers = target.level, target.propagate, list(target.handlers)
        effective = target.getEffectiveLevel()
        self._unhandled = not target.hasHandlers()
        if effective > logging.WARNING:
            # Lowered for the build only; the caller's handlers still see just what `effective` allowed.
            self._forward_from, self._others = effective, handlers
            self._parent = target.parent if propagate else None
            for handler in handlers: target.removeHandler(handler)
            target.setLevel(logging.WARNING)
            target.propagate = False
        target.addHandler(self)
        try:
            yield self
        finally:
            target.removeHandler(self)
            if self._forward_from is not None:
                for handler in handlers: target.addHandler(handler)
            target.setLevel(level)
            target.propagate = propagate
            self._forward_from, self._others, self._parent = None, [], None
