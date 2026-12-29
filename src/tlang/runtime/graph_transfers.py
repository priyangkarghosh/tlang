# -------------------------------------------------------------
# @file          graph_transfers.py
# @description   A graph's clears, copies and uploads: what each touches, and the calls it makes.
# @license       MIT
# -------------------------------------------------------------

from collections.abc import Callable
from dataclasses import dataclass, field
from math import inf
from typing import Any

import moderngl as mgl
import numpy as np
from OpenGL import GL

from tlang.errors import TlangError
from tlang.runtime.buffer import Buffer, clear_texel
from tlang.runtime.double import Double
from tlang.runtime.graph_ops import Op, gl_function
from tlang.runtime.graph_passes import Access, Pass, resources_of
from tlang.runtime.texture import Texture
from tlang.runtime.texture_views import first_level

_BUFFER_BITS = int(mgl.BUFFER_UPDATE_BARRIER_BIT)
# a clear may draw, and a copy is either to GL
TEXTURE_BITS = int(mgl.TEXTURE_UPDATE_BARRIER_BIT | mgl.FRAMEBUFFER_BARRIER_BIT)


@dataclass(eq=False)
class Transfer(Pass):
    """A pass that GL does without a shader."""
    target: Any = None
    where: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # a Double's newest is what is written, as it is for a kernel
        if isinstance(self.target, Double): self.target = self.target.now
        self._check(self.target)
        self.resources = [self.target]
        self.find_accesses()  # raises for a place that isn't there

    def _check(self, value: Any) -> None:
        if isinstance(value, (Buffer, Texture)): return
        raise TlangError(f"a graph can {self.name} a tlang Buffer or Texture, not {value!r}: "
                         f"use graph.call()")

    @property
    def draws(self) -> bool:
        """Whether it uses the state that a graph's draws set."""
        return False

    def find_accesses(self) -> list[Access]:
        raise NotImplementedError

    def op(self, take: Callable[[Any], Any]) -> Op:
        """The call to make. `take` gives what is in a resource's place in this launch."""
        raise NotImplementedError


def _part(texture: Texture, level: int, write: bool) -> list[Access]:
    level += first_level(texture)
    return [Access(r, level, level + 1, write, TEXTURE_BITS) for r in resources_of(texture)]


def _bytes(buffer: Buffer, offset: int, size: int, write: bool) -> list[Access]:
    return [Access(r, offset, offset + size, write, _BUFFER_BITS) for r in resources_of(buffer)]


@dataclass(eq=False)
class Clear(Transfer):
    """Sets all of a resource to a value."""
    value: Any = 0

    @property
    def draws(self) -> bool: return isinstance(self.target, Texture)

    def find_accesses(self) -> list[Access]:
        bits = _BUFFER_BITS
        if isinstance(self.target, Texture):
            bits = TEXTURE_BITS
            self.target._clear_values(self.value)
        elif isinstance(self.value, bool) or self.value != 0:
            raise TlangError(f'a buffer is cleared to 0, not to {self.value!r}')
        return [Access(r, 0, inf, True, bits) for r in resources_of(self.target)]

    def op(self, take: Callable[[Any], Any]) -> Op:
        target = take(self.target)
        if isinstance(target, Texture): return target.clear, (self.value,)
        return gl_function('glClearNamedBufferData'), (target.glo, *clear_texel(target.size), None)


@dataclass(eq=False)
class Copy(Transfer):
    """Copies a resource, or a part of it, to another."""
    source: Any = None

    def __post_init__(self) -> None:
        if isinstance(self.source, Double):
            raise TlangError('a graph copies one of a Double: give its now or its last')
        self._check(self.source)
        super().__post_init__()
        self.resources.append(self.source)

    def _check(self, value: Any) -> None:
        super()._check(value)
        if isinstance(value, Texture) == isinstance(self.source, Texture): return
        raise TlangError(f"a graph can't copy {self.source!r} to {value!r}: both must be "
                         f"textures, or both buffers")

    def _range(
        self, *, offset: int = 0, to_offset: int = 0, size: int = -1,
    ) -> tuple[int, int, int]:
        size = self.source._within(size, offset)
        self.target._within(size, to_offset)
        if self.source is self.target and abs(offset - to_offset) < size:
            raise TlangError(f"{self.source} can't be copied onto itself: its {size} bytes at "
                             f"{offset} and at {to_offset} overlap")
        return offset, to_offset, size

    def find_accesses(self) -> list[Access]:
        if isinstance(self.source, Texture):
            self.source._copy_args(self.target, **self.where)
            return _part(self.source, self.where.get('from_level', 0), False) \
                + _part(self.target, self.where.get('level', 0), True)
        offset, to_offset, size = self._range(**self.where)
        return _bytes(self.source, offset, size, False) + _bytes(self.target, to_offset, size, True)

    def op(self, take: Callable[[Any], Any]) -> Op:
        source, target = take(self.source), take(self.target)
        if isinstance(source, Texture):
            return gl_function('glCopyImageSubData'), source._copy_args(target, **self.where)
        return gl_function('glCopyNamedBufferSubData'), (source.glo, target.glo,
                                                         *self._range(**self.where))


@dataclass(eq=False)
class Upload(Transfer):
    """Writes data from Python."""
    data: Any = b''  # or a function that gives it

    def find_accesses(self) -> list[Access]:
        if isinstance(self.target, Texture):
            box = self.target._upload_box(**self.where)
            if not callable(self.data): self.target._check_pixels(self.data, box)
            return _part(self.target, self.where.get('level', 0), True)
        offset = self._offset(**self.where)
        size = self.target.size - offset
        if not callable(self.data): size = self.target._within(memoryview(self.data).nbytes, offset)
        return _bytes(self.target, offset, size, True)

    def _offset(self, *, offset: int = 0) -> int:
        self.target._within(0, offset)
        return offset

    def op(self, take: Callable[[Any], Any]) -> Op:
        return self._write, (take(self.target),)

    def _write(self, target: Any) -> None:
        data = self.data() if callable(self.data) else self.data
        if isinstance(target, Texture): return target.upload(data, **self.where)
        if isinstance(data, np.ndarray): data = np.ascontiguousarray(data)
        offset = self._offset(**self.where)
        target._within(memoryview(data).nbytes, offset)
        target._gl.write(data, offset)


def clear_of(run: Any, writes: tuple[Any, ...]) -> Any:
    """The resource that `run` clears to zeros, if it's a `clear` method and nothing else."""
    if getattr(run, '__func__', None) not in (Buffer.clear, Texture.clear): return None
    return run.__self__ if len(writes) == 1 and writes[0] is run.__self__ else None
