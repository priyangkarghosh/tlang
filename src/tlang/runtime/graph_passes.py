# -------------------------------------------------------------
# @file          graph_passes.py
# @description   A graph's passes, and what each one reads and writes.
# @license       MIT
# -------------------------------------------------------------

import ctypes
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cache
from math import inf
from typing import Any

import moderngl as mgl
from OpenGL import GL

from tlang.errors import TlangError
from tlang.runtime.artifact import Artifact
from tlang.runtime.draw_targets import screen, targets_of
from tlang.runtime.kernel import Kernel
from tlang.runtime.reflection import program_resources
from tlang.runtime.resource_kinds import TEXTURE_TYPES
from tlang.shader_utils import list_count

INDIRECT_BYTES = 16  # three uints, or a draw's four
_REFERENCED = (
    GL.GL_REFERENCED_BY_COMPUTE_SHADER, GL.GL_REFERENCED_BY_VERTEX_SHADER,
    GL.GL_REFERENCED_BY_FRAGMENT_SHADER, GL.GL_REFERENCED_BY_GEOMETRY_SHADER,
    GL.GL_REFERENCED_BY_TESS_CONTROL_SHADER, GL.GL_REFERENCED_BY_TESS_EVALUATION_SHADER,
)

Resource = tuple[str, int]  # 'texture' or 'buffer', then its GL name

# GL name of a view -> that of the texture it shows
_viewed: dict[int, int] = {}


def alias(texture: Any, view: Any) -> None:
    """Tells graphs that `view` is a `glTextureView` of `texture`."""
    _asked.cache_clear()
    _viewed[view.glo] = _shown(texture.glo)


def _shown(glo: int) -> int:
    # GL gives a deleted view's name to the next texture, though only a view surely has fixed levels
    if glo not in _viewed or not _asked(glo, GL.GL_TEXTURE_IMMUTABLE_FORMAT): return glo
    return _viewed[glo]


def _first_level(texture: Any) -> int:
    # a view's level 0 can be any level of the texture
    glo = texture.glo
    return 0 if _shown(glo) == glo else _asked(glo, GL.GL_TEXTURE_VIEW_MIN_LEVEL)


@cache
def _asked(texture: int, what: int) -> int:
    # the cache is cleared whenever a name may be another texture's
    value = ctypes.c_int()
    if GL.glIsTexture(texture): GL.glGetTextureParameteriv(texture, what, value)
    return value.value


def _resource(value: Any) -> Resource:
    if isinstance(value, TEXTURE_TYPES): return 'texture', _shown(value.glo)
    if isinstance(value, mgl.Renderbuffer): return 'renderbuffer', value.glo
    if isinstance(value, mgl.Framebuffer): return 'framebuffer', value.glo
    return 'buffer', value.glo


def resources_of(value: Any) -> list[Resource]:
    """The resources in a texture, buffer or framebuffer, which is those it draws into."""
    if value is screen: return [('screen', 0)]
    if isinstance(value, mgl.Framebuffer):
        drawn = [*(value.color_attachments or ()), value.depth_attachment]
        return [_resource(r) for r in drawn if r is not None] or [_resource(value)]
    is_buffer = hasattr(value, 'bind_to_storage_buffer')
    if is_buffer or isinstance(value, (*TEXTURE_TYPES, mgl.Renderbuffer)): return [_resource(value)]
    raise TlangError(f'graph.call() uses textures, buffers and framebuffers, not {value!r}')


def forget_views() -> None:
    """Asks GL about each texture again, as a deleted one's name goes to another."""
    _asked.cache_clear()


@dataclass(frozen=True)
class Access:
    """A part of a resource that a pass reads or writes."""
    resource: Resource
    lo: float  # bytes of a buffer, or levels of a texture
    hi: float
    write: bool
    bits: int  # the barrier it needs


@dataclass(eq=False)
class Pass:
    """A step of a graph."""
    name: str
    accesses: list[Access] = field(default_factory=list)
    part: int = 0  # which disjoint() it's in
    epoch: int = 0  # no barriers within an epoch
    resources: list[Any] = field(default_factory=list)  # all it uses

    @property
    def width(self) -> tuple[int, float]:
        # issue order within an epoch
        return 0, 0.0


@dataclass(eq=False)
class Call(Pass):
    """A function of the caller's."""
    run: Callable[[], None] = lambda: None
    everything: bool = False  # it may touch anything
    clear_buffer: Any = None  # a Buffer cleared natively via glClearNamedBufferData


@dataclass(eq=False)
class Shaded(Pass):
    """A kernel's run or a pipeline's."""
    artifact: Artifact = None  # type: ignore[assignment]
    bindings: dict[str, Any] = field(default_factory=dict)  # its own
    indirect: tuple[Any, int] | None = None
    # everything it uses
    buffers: dict[str, tuple[Any, int, int, int]] = field(default_factory=dict)
    textures: dict[int, Any] = field(default_factory=dict)  # per unit
    images: dict[str, tuple[Any, bool, bool, int, int]] = field(default_factory=dict)
    uniforms: dict[str, Any] = field(default_factory=dict)

    def find_accesses(self) -> list[Access]:
        """What it reads and writes, once it has its resources."""
        usage, out = _usage(self.artifact), []
        for name, (buffer, offset, size, _) in self.buffers.items():
            end = offset + size if size >= 0 else inf
            for lo, hi, write in usage.blocks.get(name, ()):
                out.append(Access(_resource(buffer), offset + lo, min(offset + hi, end), write,
                                  mgl.SHADER_STORAGE_BARRIER_BIT))
        for tex in self.textures.values():
            out.append(Access(_resource(tex), 0, inf, False, mgl.TEXTURE_FETCH_BARRIER_BIT))
        for name, (tex, _, _, level, _) in self.images.items():
            level += _first_level(tex)
            out.append(Access(_resource(tex), level, level + 1, name in usage.images,
                              mgl.SHADER_IMAGE_ACCESS_BARRIER_BIT))
        if self.indirect is not None:
            buffer, offset = self.indirect
            out.append(Access(_resource(buffer), offset, offset + INDIRECT_BYTES, False,
                              mgl.COMMAND_BARRIER_BIT))
        return out


@dataclass(eq=False)
class Dispatch(Shaded):
    """A kernel's run."""
    groups: tuple[int, int, int] | None = None

    @property
    def kernel(self) -> Kernel:
        return self.artifact  # type: ignore[return-value]

    @property
    def width(self) -> tuple[int, float]:
        # narrow passes first: a wide one fills the GPU and holds up the next
        if self.groups is None: return 1, 0
        threads = 1
        for count, size in zip(self.groups, self.kernel.local_size): threads *= count * size
        return 2, threads


@dataclass(eq=False)
class Draw(Shaded):
    """A pipeline's run."""
    draw: Callable[..., None] = lambda: None
    size: tuple[Any, ...] = ()  # what `draw` takes first
    to: Any = None
    options: dict[str, Any] = field(default_factory=dict)

    def find_accesses(self) -> list[Access]:
        drawn = [r for target in targets_of(self.to) for r in resources_of(target)]
        return super().find_accesses() + [
            Access(r, 0, inf, True, mgl.FRAMEBUFFER_BARRIER_BIT) for r in drawn]


def _is_written(block_writes: Mapping[str, bool] | None, path: str) -> bool:
    # a block or root member the scan didn't find counts as written
    root = path.split('.', 1)[0]
    if block_writes is None or root not in block_writes: return True
    if block_writes[root]: return True
    prefix = path + '.'
    for written, is_w in block_writes.items():
        if not is_w: continue
        if written == path or path.startswith(written + '.') or written.startswith(prefix):
            return True
    return False


class _Usage:
    """What a kernel or pipeline reads and writes."""

    def __init__(self, artifact: Artifact) -> None:
        writes, images = artifact._scan_writes()
        self.images = {artifact._image_names.get(name, name) for name in images}
        # per block, the byte ranges used and whether each may be written
        self.blocks: dict[str, list[tuple[float, float, bool]]] = {}
        self.lists: frozenset[str] = frozenset()
        handles = {binding: handle for handle, binding in artifact.bindings.items()}

        blocks = {b.index: b for b in map(artifact.mglo.__getitem__, artifact.mglo)
                  if isinstance(b, mgl.StorageBlock)}
        # per block, each member's first byte and whether it is used
        members: dict[int, dict[str, list[int]]] = {index: {} for index in blocks}
        variables = program_resources(
            artifact.glo, GL.GL_BUFFER_VARIABLE, GL.GL_BLOCK_INDEX, GL.GL_OFFSET,
            *_REFERENCED)
        for name, index, offset, *stages in variables:
            # keep struct field paths intact, but collapse at the first array dimension
            member = name.removeprefix(blocks[index].name + '.').split('[')[0]
            held = members[index].setdefault(member, [offset, 0])
            held[0], held[1] = min(held[0], offset), held[1] | any(stages)
        lists = set()
        for index, held in members.items():
            if (handle := handles.get(blocks[index].binding)) is None: continue
            if list_count(handle) in held: lists.add(handle)
            starts = sorted(lo for lo, _ in held.values())
            block_writes = writes.get(blocks[index].name)
            self.blocks[handle] = [
                (lo, next((s for s in starts if s > lo), inf), _is_written(block_writes, member))
                for member, (lo, used) in held.items() if used
            ]
        self.lists = frozenset(lists)


def lists_of(artifact: Artifact) -> frozenset[str]:
    """The names of the `[list]`s it uses."""
    return _usage(artifact).lists


def _usage(artifact: Artifact) -> _Usage:
    if artifact._usage is None: artifact._usage = _Usage(artifact)
    return artifact._usage
