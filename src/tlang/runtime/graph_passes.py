# -------------------------------------------------------------
# @file          graph_passes.py
# @description   A graph's passes, and what each one reads and writes.
# @license       MIT
# -------------------------------------------------------------

import ctypes
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from math import inf
from typing import Any

import moderngl as mgl
from OpenGL import GL

from tlang.errors import TlangError
from tlang.runtime import gl_raw
from tlang.runtime.artifact import Artifact, ImageRecord
from tlang.runtime.draw_targets import attached_by, screen, targets_of
from tlang.runtime.kernel import Kernel
from tlang.runtime.reflection import program_resources
from tlang.runtime.resource_kinds import TEXTURE_TYPES
from tlang.runtime.texture_views import Level, first_level, storage_of
from tlang.shader_utils import list_count

logger = logging.getLogger(__name__)

INDIRECT_BYTES = 16  # three uints, or a draw's four
_REFERENCED = (
    GL.GL_REFERENCED_BY_COMPUTE_SHADER, GL.GL_REFERENCED_BY_VERTEX_SHADER,
    GL.GL_REFERENCED_BY_FRAGMENT_SHADER, GL.GL_REFERENCED_BY_GEOMETRY_SHADER,
    GL.GL_REFERENCED_BY_TESS_CONTROL_SHADER, GL.GL_REFERENCED_BY_TESS_EVALUATION_SHADER,
)

Resource = tuple[str, int]  # 'texture' or 'buffer', then its GL name


def _resource(value: Any) -> Resource:
    if isinstance(value, TEXTURE_TYPES): return 'texture', storage_of(value.glo)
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


@dataclass(eq=False)
class Shaded(Pass):
    """A kernel's run or a pipeline's."""
    artifact: Artifact = None  # type: ignore[assignment]
    bindings: dict[str, Any] = field(default_factory=dict)  # its own
    indirect: tuple[Any, int] | None = None
    # everything it uses
    buffers: dict[str, tuple[Any, int, int, int]] = field(default_factory=dict)
    textures: dict[int, Any] = field(default_factory=dict)  # per unit
    images: dict[tuple[str, int], ImageRecord] = field(default_factory=dict)  # by name and unit
    blocks: dict[str, tuple[Any, int, int, int]] = field(default_factory=dict)  # of uniforms
    counters: dict[int, tuple[Any, int, int]] = field(default_factory=dict)  # per binding
    uniforms: dict[str, Any] = field(default_factory=dict)

    def find_accesses(self) -> list[Access]:
        """What it reads and writes, once it has its resources."""
        usage, out = usage_of(self.artifact), []
        for name, (buffer, offset, size, _) in self.buffers.items():
            end = offset + size if size >= 0 else inf
            for lo, hi, write in usage.blocks.get(name, ()):
                out.append(Access(_resource(buffer), offset + lo, min(offset + hi, end), write,
                                  mgl.SHADER_STORAGE_BARRIER_BIT))
        for buffer, offset, size, _ in self.blocks.values():
            end = offset + size if size >= 0 else inf
            out.append(Access(_resource(buffer), offset, end, False, mgl.UNIFORM_BARRIER_BIT))
        for buffer, offset, size in self.counters.values():
            out.append(Access(_resource(buffer), offset, offset + size, True,
                              mgl.ATOMIC_COUNTER_BARRIER_BIT))
        for tex in self.textures.values():
            out.append(Access(_resource(tex), 0, inf, False, mgl.TEXTURE_FETCH_BARRIER_BIT))
        for (name, _), (tex, _, _, level, _) in self.images.items():
            level += first_level(tex)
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
    size: tuple[Any, ...] = ()  # what the draw takes first
    to: Any = None
    options: dict[str, Any] = field(default_factory=dict)

    def find_accesses(self) -> list[Access]:
        out = super().find_accesses()
        for target in attached_by(self.to):
            first, end = 0, inf
            if isinstance(target, Level):
                first = target.level + first_level(target.texture)
                target, end = target.texture, first + 1
            out += [Access(r, first, end, True, mgl.FRAMEBUFFER_BARRIER_BIT)
                    for r in resources_of(target)]
        return out


def _vertex_buffers(vao: mgl.VertexArray) -> list[tuple[Resource, int]]:
    """The buffers of a vertex array, each with the barrier that reading it needs."""
    before, name = (ctypes.c_int * 1)(), (ctypes.c_int * 1)()
    gl_raw.call(GL.glGetIntegerv, GL.GL_VERTEX_ARRAY_BINDING, before)
    gl_raw.call(GL.glBindVertexArray, vao.glo)
    found: set[tuple[int, int]] = set()
    try:
        for at in range(gl_raw.get_integer('GL_MAX_VERTEX_ATTRIBS') or 0):
            gl_raw.call(GL.glGetVertexAttribiv, at, GL.GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING, name)
            found.add((name[0], mgl.VERTEX_ATTRIB_ARRAY_BARRIER_BIT))
        gl_raw.call(GL.glGetIntegerv, GL.GL_ELEMENT_ARRAY_BUFFER_BINDING, name)
        found.add((name[0], mgl.ELEMENT_ARRAY_BARRIER_BIT))
    finally: gl_raw.call(GL.glBindVertexArray, before[0])
    return [(('buffer', glo), bits) for glo, bits in sorted(found) if glo]


@dataclass(eq=False)
class VertexDraw(Draw):
    """A pipeline's run over a vertex array."""
    vao: Any = None
    mode: int = 0
    commands: Any = None  # the buffer of an indirect one
    fixed: list[tuple[Resource, int]] = field(default_factory=list)  # its buffers, never swapped

    def find_accesses(self) -> list[Access]:
        self.fixed = _vertex_buffers(self.vao)
        out = super().find_accesses()
        out += [Access(r, 0, inf, False, bits) for r, bits in self.fixed]
        if self.commands is not None:
            out.append(Access(_resource(self.commands), 0, inf, False, mgl.COMMAND_BARRIER_BIT))
        return out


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


# uses a buffer in each way that a driver may fail to report, and what it should then say
_PROBE = '''#version 450
layout(local_size_x = 1) in;
struct Args { uvec4 used; uvec4 other; };
layout(std430) buffer A { uint a[]; };
layout(std430) buffer B { uint b[]; };
layout(std430) buffer C { uvec4 head; uint items[]; } c;
layout(std430) buffer D { Args d; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    a[i] = b[i + 1u];
    c.items[i] = 1u;
    d.used = uvec4(i);
}
'''
_PROBE_USES = {('a[0]', 0), ('b[0]', 0), ('C.items[0]', 16), ('d.used', 0)}
_exact: dict[tuple[str, str], bool] = {}  # per driver, whether it reports all of them


def _probe(ctx: mgl.Context) -> list[tuple]:
    """The members of the probe's buffers, their offsets and the stages that use them."""
    kernel = ctx.compute_shader(_PROBE)
    try:
        return program_resources(kernel.glo, GL.GL_BUFFER_VARIABLE, GL.GL_OFFSET, *_REFERENCED)
    finally: kernel.release()


def _reports_all(ctx: mgl.Context) -> bool:
    """Whether the driver can be trusted when it says that a part of a buffer is unused."""
    driver = ctx.info['GL_RENDERER'], ctx.info['GL_VERSION']
    if driver not in _exact:
        try: used = {(name, offset) for name, offset, *stages in _probe(ctx) if any(stages)}
        except mgl.Error as e:
            logger.info("Counting whole buffers as used, as the probe didn't compile: %s", e)
            used = set()
        _exact[driver] = _PROBE_USES <= used
    return _exact[driver]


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
        lists, is_exact = set(), _reports_all(artifact._ctx)
        for index, held in members.items():
            if (handle := handles.get(blocks[index].binding)) is None: continue
            if list_count(handle) in held: lists.add(handle)
            starts = sorted(lo for lo, _ in held.values())
            block_writes = writes.get(blocks[index].name)
            if not is_exact:
                is_written = not held or any(_is_written(block_writes, m) for m in held)
                self.blocks[handle] = [(0, inf, is_written)]
                continue
            self.blocks[handle] = [
                (lo, next((s for s in starts if s > lo), inf), _is_written(block_writes, member))
                for member, (lo, used) in held.items() if used
            ]
        self.lists = frozenset(lists)


def lists_of(artifact: Artifact) -> frozenset[str]:
    """The names of the `[list]`s it uses."""
    return usage_of(artifact).lists


def usage_of(artifact: Artifact) -> _Usage:
    if artifact._usage is None: artifact._usage = _Usage(artifact)
    return artifact._usage
