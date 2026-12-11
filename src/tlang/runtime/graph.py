# -------------------------------------------------------------
# @file          graph.py
# @description   A frame's passes, laid out once and launched every frame: tlang orders them, places
#                the barriers and replays the GL calls.
# @license       MIT
# -------------------------------------------------------------

import ctypes
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache
from math import inf
from typing import Any

import moderngl as mgl
from OpenGL import GL, platform

from tlang.errors import SourceLocation, TlangBindingError, TlangError
from tlang.runtime import kernel as kernels
from tlang.runtime.binding_shadow import is_released
from tlang.runtime.kernel import IMAGE_WRITE_BARRIER_BITS, Kernel
from tlang.runtime.printf_log import BUFFER_HANDLE as PRINTF_BUFFER_HANDLE
from tlang.runtime.resource_kinds import (
    BUFFER, IMAGE, SAMPLER, UNIFORM, fits_declared, mismatch_error,
)

# what the passes' writes are visible to after a launch, and either side of a call
END_BARRIER_BITS = (
    mgl.SHADER_STORAGE_BARRIER_BIT | mgl.COMMAND_BARRIER_BIT | mgl.ATOMIC_COUNTER_BARRIER_BIT
    | mgl.BUFFER_UPDATE_BARRIER_BIT | IMAGE_WRITE_BARRIER_BITS
)
# options of a kernel's dispatch that a graph's doesn't have
KERNEL_OPTIONS = {'barrier', 'barrier_bits', 'allow_unbound', 'elems_per_thread'}
INDIRECT_BYTES = 12  # three uints
IMAGE_DEFAULTS = (True, True, 0, 0)  # read, write, level, format
_IMAGE_ACCESS = {
    (True, True): GL.GL_READ_WRITE, (True, False): GL.GL_READ_ONLY, (False, True): GL.GL_WRITE_ONLY,
}

_U, _I, _P = ctypes.c_uint, ctypes.c_int, ctypes.c_ssize_t
_SIGNATURES = {
    'glUseProgram': (_U,), 'glDispatchCompute': (_U, _U, _U), 'glDispatchComputeIndirect': (_P,),
    'glMemoryBarrier': (_U,), 'glBindBuffer': (_U, _U), 'glBindBufferRange': (_U, _U, _U, _P, _P),
    'glBindTextureUnit': (_U, _U), 'glBindTextures': (_U, _I, ctypes.c_void_p),
    'glBindImageTexture': (_U, _U, _I, ctypes.c_ubyte, _I, _U, _U),
}

Op = tuple[Callable[..., Any], tuple[Any, ...]]
Resource = tuple[str, int]  # 'texture' or 'buffer', then its GL name


@cache
def _gl(name: str) -> Callable[..., None]:
    # the driver's own function: PyOpenGL's wrapper costs more than most of these calls
    address = platform.PLATFORM.getExtensionProcedure(name.encode())
    return ctypes.CFUNCTYPE(None, *_SIGNATURES[name])(address)


# a texture view's GL name -> the name of the texture it shows
_viewed: dict[int, int] = {}


def alias(texture: Any, view: Any) -> None:
    """Tells graphs that `view` is a `glTextureView` of `texture`, as GL can't be asked."""
    _viewed[view.glo] = _viewed.get(texture.glo, texture.glo)


def _resource(value: Any) -> Resource:
    if isinstance(value, (mgl.Texture, mgl.TextureArray, mgl.Texture3D, mgl.TextureCube)):
        return 'texture', _viewed.get(value.glo, value.glo)
    return 'buffer', value.glo


def _same(a: Any, b: Any) -> bool:
    return a is b or (type(a) is type(b) and Kernel._values_equal(a, b))


@dataclass(frozen=True)
class _Access:
    resource: Resource
    lo: float  # bytes of a buffer, levels of a texture, hi excluded
    hi: float
    write: bool
    bits: int  # the barrier that makes earlier writes visible to it


@dataclass(eq=False)
class _Pass:
    name: str
    accesses: list[_Access] = field(default_factory=list)
    part: int = 0  # passes of one disjoint() share it
    epoch: int = 0  # passes of one epoch run with no barrier between them

    @property
    def width(self) -> tuple[int, float]:
        # issue order within an epoch
        return 0, 0.0


@dataclass(eq=False)
class _Call(_Pass):
    run: Callable[[], None] = lambda: None
    everything: bool = False  # it touches what it doesn't say


@dataclass(eq=False)
class _Dispatch(_Pass):
    kernel: Kernel = None  # type: ignore[assignment]
    groups: tuple[int, int, int] | None = None
    indirect: tuple[Any, int] | None = None
    bindings: dict[str, Any] = field(default_factory=dict)  # what the dispatch was given
    # what the kernel takes of those and of the graph's, by kind
    buffers: dict[str, tuple[Any, int, int, int]] = field(default_factory=dict)
    textures: dict[int, Any] = field(default_factory=dict)  # per unit
    images: dict[str, tuple[Any, bool, bool, int, int]] = field(default_factory=dict)
    uniforms: dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> tuple[int, float]:
        # a wide pass fills the GPU and the next waits for all of it to start, so the narrow go
        # first
        if self.groups is None: return 1, 0
        threads = 1
        for count, size in zip(self.groups, self.kernel.local_size): threads *= count * size
        return 2, threads


class _Usage:
    """What a kernel's code reads and writes, by name."""

    def __init__(self, kernel: Kernel) -> None:
        writes, self.images = kernel._scan_writes()
        # per block handle, the byte ranges it uses and whether it may write each
        self.blocks: dict[str, list[tuple[float, float, bool]]] = {}
        handles = {binding: handle for handle, binding in kernel.bindings.items()}

        blocks = _resources(kernel.glo, GL.GL_SHADER_STORAGE_BLOCK, GL.GL_BUFFER_BINDING)
        # per block, each member's first byte and whether it's used
        members: list[dict[str, list[int]]] = [{} for _ in blocks]
        variables = _resources(kernel.glo, GL.GL_BUFFER_VARIABLE, GL.GL_BLOCK_INDEX, GL.GL_OFFSET,
                               GL.GL_REFERENCED_BY_COMPUTE_SHADER)
        for name, index, offset, used in variables:
            member = name.removeprefix(blocks[index][0] + '.').split('.')[0].split('[')[0]
            held = members[index].setdefault(member, [offset, 0])
            held[0], held[1] = min(held[0], offset), held[1] | used
        for (block, binding), held in zip(blocks, members):
            if (handle := handles.get(binding)) is None: continue
            starts = sorted(lo for lo, _ in held.values())
            self.blocks[handle] = [
                (lo, next((s for s in starts if s > lo), inf), member in writes.get(block, held))
                for member, (lo, used) in held.items() if used
            ]


def _resources(program: int, interface: int, *props: int) -> list[tuple[Any, ...]]:
    """Each resource of a program's interface: its name, then these properties of it."""
    count, length, out = _I(), _I(), []
    wanted = (_U * len(props))(*props)
    GL.glGetProgramInterfaceiv(program, interface, GL.GL_ACTIVE_RESOURCES, count)
    GL.glGetProgramInterfaceiv(program, interface, GL.GL_MAX_NAME_LENGTH, length)
    for i in range(count.value):
        name, values = ctypes.create_string_buffer(length.value + 1), (_I * len(props))()
        GL.glGetProgramResourceName(program, interface, i, length.value + 1, None, name)
        GL.glGetProgramResourceiv(
            program, interface, i, len(props), wanted, len(props), None, values)
        out.append((name.value.decode(), *values))
    return out


def _usage(kernel: Kernel) -> _Usage:
    if kernel._usage is None: kernel._usage = _Usage(kernel)
    return kernel._usage


class Graph:
    """A frame's passes, laid out once and launched every frame.

    Example:
        graph = Graph(ctx)
        graph.bind(_scene=scene, _blurred=blurred)
        graph.dispatch_for(blur, w, h, _out=blurred)
        graph.dispatch_for(tonemap, w, h, _out=screen)

        graph.launch(exposure=e)  # every frame

    A launch gives what running the passes in turn would. Those that touch nothing of each other's
    overlap on the GPU, and the barriers between the rest come from what each kernel's GLSL reads
    and writes.

    The first launch, and the first after a change, finds the order. It takes some
    milliseconds, so what changes every frame goes to `launch()` as a uniform.
    """

    def __init__(self, ctx: mgl.Context) -> None:
        self.ctx = ctx
        self._launches = 0
        self.clear()

    def clear(self) -> None:
        """Forgets the passes and the bindings."""
        self._passes: list[_Pass] = []
        self._bindings: dict[str, Any] = {}
        self._part = self._parts = 0
        self._swaps: list[tuple[Any, Any]] = []
        # per name a launch gives, the uniforms it sets
        self._uniforms: dict[str, list[tuple[Kernel, Any]]] = {}
        # the uniforms every launch leaves as they were
        self._settled: list[tuple[Kernel, str, Any]] = []
        self._values: dict[str, Any] = {}
        self._names: frozenset[str] = frozenset()
        self._held: list[Any] = []  # every texture and buffer the dispatches use
        self._changed()

    def _changed(self) -> None:
        # the next launch builds it again
        self._epochs: list[list[_Pass]] = []
        self._plans: list[list[tuple[_Pass, list[Op]]]] = []
        self._ops: list[list[Op]] = []
        self._writes = -1

    def bind(self, **values: Any) -> None:
        """Names resources and uniforms for every dispatch, earlier and later ones alike.

        Each kernel takes the names it declares. A dispatch's own bindings come first, then these,
        then the kernel's `buffer_source`.
        """
        held = self._bindings
        if all(n in held and _same(held[n], v) for n, v in values.items()): return
        self._bindings |= values
        self._changed()

    @property
    def bindings(self) -> dict[str, Any]:
        """What `bind()` and the last launch gave, with swapped resources in their places.

        A draw in `call()` binds its pipeline with it, as the graph binds only kernels.
        """
        return {n: self.current(v) for n, v in self._bindings.items()} | self._values

    def dispatch(self, kernel: Kernel, x: int = 1, y: int = 1, z: int = 1, /,
                 **bindings: Any) -> None:
        """Adds `kernel.dispatch(x, y, z, **bindings)`.

        Raises `TlangError` if the kernel has atomic counters or uniform blocks: use `call()`.
        """
        self._add(kernel, bindings, groups=(x, y, z))

    def dispatch_for(self, kernel: Kernel, x: int, y: int = 1, z: int = 1, /,
                     **bindings: Any) -> None:
        """Adds `kernel.dispatch_for(x, y, z, **bindings)`, which covers that many invocations."""
        groups = tuple(-(-n // size) for n, size in zip((x, y, z), kernel.local_size))
        self._add(kernel, bindings, groups=groups)

    def dispatch_indirect(self, kernel: Kernel, buffer: mgl.Buffer, offset: int = 0, /,
                          **bindings: Any) -> None:
        """Adds `kernel.dispatch_indirect(buffer, offset, **bindings)`."""
        self._add(kernel, bindings, indirect=(buffer, offset))

    def _add(self, kernel: Kernel, bindings: dict[str, Any], **size: Any) -> None:
        # it would otherwise pass for a binding that the kernel doesn't use
        if options := KERNEL_OPTIONS & bindings.keys():
            raise TlangError(f"a graph's dispatch of '{kernel.name}' takes no '{min(options)}'")
        if kernel.atomic_counters or kernel.uniform_blocks:
            raise TlangError(
                f"kernel '{kernel.name}' has an atomic counter or a uniform block, which graphs "
                f"don't support: dispatch it in graph.call()")
        node = _Dispatch(kernel.name, part=self._part, kernel=kernel, bindings=bindings, **size)
        self._passes.append(node)
        self._changed()

    def swap(self, a: Any, b: Any) -> None:
        """Has `a` and `b` take each other's place every other launch.

        They are textures, buffers or equally long tuples of them.
        """
        if isinstance(a, (tuple, list)):
            for x, y in zip(a, b, strict=True): self.swap(x, y)
            return
        self._swaps.append((a, b))
        self._changed()

    def current(self, resource: Any) -> Any:
        """What took `resource`'s place in the last launch."""
        in_place = self._launches == 0 or self._launches % 2 == 1
        return resource if in_place else self._swapped().get(id(resource), resource)

    def _swapped(self) -> dict[int, Any]:
        return {id(x): y for a, b in self._swaps for x, y in ((a, b), (b, a))}

    @contextmanager
    def disjoint(self) -> Iterator[None]:
        """Lets the passes added inside overlap, though they write the same resources.

        They must write different parts of them. tlang can't check that.
        """
        self._parts += 1
        self._part = self._parts
        try: yield
        finally: self._part = 0

    def call(self, run: Callable[[], None], *, reads: Iterable[Any] | None = None,
             writes: Iterable[Any] = ()) -> None:
        """Adds a pass that isn't a dispatch, such as a draw or a copy. Every launch calls `run`.

        `reads` and `writes` are the textures and buffers it uses. Without `reads` it waits for
        every pass before it, and those after wait for it.
        """
        name = getattr(run, '__name__', 'call')
        node = _Call(name, part=self._part, run=run, everything=reads is None)
        for held, write in ((reads or (), False), (writes, True)):
            node.accesses += [_Access(_resource(r), 0, inf, write, END_BARRIER_BITS) for r in held]
        self._passes.append(node)
        self._changed()

    def _resolve(self, p: _Dispatch) -> None:
        # finds what the pass's kernel takes, and from where
        k, source = p.kernel, p.kernel.buffer_source or {}
        p.buffers, p.textures, p.images, p.uniforms = {}, {}, {}, {}
        for name, declared in k.resource_declarations.items():
            kind = declared[0]
            if name in p.bindings: value = p.bindings[name]
            elif name in self._bindings: value = self._bindings[name]
            elif name == PRINTF_BUFFER_HANDLE: value = k._ssbo_bindings[name][0]
            elif kind == BUFFER and name in source: value = source[name]
            elif kind == UNIFORM: continue
            else:
                raise TlangBindingError(
                    f"kernel '{k.name}' needs the {kind} '{name}', which neither its dispatch in "
                    f"the graph nor graph.bind() gives", SourceLocation(module=k.name))

            if not fits_declared(declared, value):
                raise mismatch_error('Kernel', k.name, name, declared, value)
            first, *rest = value if isinstance(value, tuple) else (value,)
            if hasattr(first, 'alive'):
                raise TlangBindingError(
                    f"kernel '{k.name}': a graph can't hold the temp buffer given as '{name}', "
                    f"which will be another's by the next launch", SourceLocation(module=k.name))
            if kind == BUFFER:
                offset, size = (*rest, *(0, -1)[len(rest):])
                p.buffers[name] = first, offset, size, k._resolve_ssbo_binding(name)
            elif kind == SAMPLER:
                units = k.texture_units[name]
                if isinstance(units, tuple): p.textures |= zip(units, value, strict=True)
                else: p.textures[units] = first
            elif kind == IMAGE: p.images[name] = (first, *rest, *IMAGE_DEFAULTS[len(rest):])
            else: p.uniforms[name] = value

    def _find_accesses(self, p: _Dispatch) -> list[_Access]:
        usage, out = _usage(p.kernel), []
        for name, (buffer, offset, size, _) in p.buffers.items():
            end = offset + size if size >= 0 else inf
            for lo, hi, write in usage.blocks.get(name, ()):
                out.append(_Access(_resource(buffer), offset + lo, min(offset + hi, end), write,
                                   mgl.SHADER_STORAGE_BARRIER_BIT))
        for tex in p.textures.values():
            out.append(_Access(_resource(tex), 0, inf, False, mgl.TEXTURE_FETCH_BARRIER_BIT))
        for name, (tex, _, _, level, _) in p.images.items():
            out.append(_Access(_resource(tex), level, level + 1, name in usage.images,
                               mgl.SHADER_IMAGE_ACCESS_BARRIER_BIT))
        if p.indirect is not None:
            buffer, offset = p.indirect
            out.append(_Access(_resource(buffer), offset, offset + INDIRECT_BYTES, False,
                               mgl.COMMAND_BARRIER_BIT))
        return out

    def _order(self) -> None:
        # each pass goes in the epoch after the last one that it conflicts with
        seen: dict[Resource, list[tuple[_Access, _Pass]]] = {}
        floor, last = 0, -1
        for p in self._passes:
            if isinstance(p, _Dispatch):
                self._resolve(p)
                p.accesses = self._find_accesses(p)
            p.epoch = floor
            for a in p.accesses:
                for b, q in seen.get(a.resource, ()):
                    if p.part and p.part == q.part: continue
                    if (a.write or b.write) and a.lo < b.hi and b.lo < a.hi:
                        p.epoch = max(p.epoch, q.epoch + 1)
            if isinstance(p, _Call) and p.everything:
                p.epoch = last + 1
                floor = p.epoch + 1
            last = max(last, p.epoch)
            for a in p.accesses: seen.setdefault(a.resource, []).append((a, p))
        self._epochs = [[] for _ in range(max(p.epoch for p in self._passes) + 1)]
        for p in self._passes: self._epochs[p.epoch].append(p)
        for passes in self._epochs: passes.sort(key=lambda p: p.width)

    def _build(self, names: frozenset[str]) -> None:
        self._order()
        self._names = names
        dispatches = [p for p in self._passes if isinstance(p, _Dispatch)]
        used = {id(p.kernel): p.kernel for p in dispatches}.values()
        for name in names:
            kinds = {k._plan[name][0] for k in used if name in k._plan}
            kinds |= {BUFFER for k in used if name in k._bindings}
            if others := kinds - {UNIFORM}:
                raise TlangBindingError(
                    f"launch() takes uniforms, and '{name}' is a {others.pop()}: bind() another, "
                    f"or swap() it")
        self._uniforms = {
            name: [(k, k._plan[name][1]) for k in used if k._plan.get(name, ('',))[0] == UNIFORM]
            for name in names
        }

        # a program's uniforms outlive a dispatch, so one that a pass left out would be another's
        for k in used:
            given = [names | p.uniforms.keys() for p in dispatches if p.kernel is k]
            if partly := set.union(*map(set, given)) - set.intersection(*map(set, given)):
                raise TlangBindingError(
                    f"kernel '{k.name}' is in the graph {len(given)} times, and not each gives the "
                    f"uniform '{min(partly)}'", SourceLocation(module=k.name))

        # a uniform keeps its value between launches, so each sets only those that change within it
        order = [p for passes in self._epochs for p in passes if isinstance(p, _Dispatch)]
        last = {(id(p.kernel), name): value for p in order for name, value in p.uniforms.items()}
        changing = {(id(p.kernel), name) for p in order for name, value in p.uniforms.items()
                    if not Kernel._values_equal(value, last[id(p.kernel), name])}
        kernel_of = {id(k): k for k in used}
        self._settled = [(kernel_of[k], name, value) for (k, name), value in last.items()
                         if name not in names]
        swaps = ({}, self._swapped()) if self._swaps else ({},)
        made = _Made()
        self._plans = [self._emit(swapped, changing, last, made) for swapped in swaps]
        self._ops = [[op for _, ops in plan for op in ops] for plan in self._plans]
        self._writes = -1

        held: dict[int, Any] = {id(r): r for pair in self._swaps for r in pair}
        for p in dispatches:
            if p.indirect is not None: held[id(p.indirect[0])] = p.indirect[0]
            held |= {id(tex): tex for tex in p.textures.values()}
            held |= {id(r): r for r, *_ in (*p.images.values(), *p.buffers.values())}
        self._held = list(held.values())

    def _emit(self, swapped: Mapping[int, Any], changing: set[tuple[int, str]],
              last: Mapping[tuple[int, str], Any], made: '_Made') -> list[tuple[_Pass, list[Op]]]:
        bound: dict[Any, Any] = {}  # what this launch has left bound so far
        values = dict(last)
        plan: list[tuple[_Pass, list[Op]]] = []

        def put(slot: Any, value: Any, fn: str, *args: Any) -> None:
            if bound.get(slot) == value: return
            bound[slot] = value
            ops.append((_gl(fn), args))

        for epoch, passes in enumerate(self._epochs):
            bits = 0
            if epoch:
                for p in passes:
                    bits |= END_BARRIER_BITS if isinstance(p, _Call) and p.everything else 0
                    for a in p.accesses: bits |= a.bits
                if any(isinstance(p, _Call) for p in self._epochs[epoch - 1]):
                    bits |= END_BARRIER_BITS
            for p in passes:
                ops: list[Op] = []
                if bits: ops.append((_gl('glMemoryBarrier'), (bits,)))
                bits = 0
                plan.append((p, ops))
                if isinstance(p, _Call):
                    ops.append((p.run, ()))
                    bound.clear()
                    continue

                k = p.kernel
                take = lambda value: swapped.get(id(value), value)
                units = {u: take(t).glo for u, t in p.textures.items()}
                stale = {u: glo for u, glo in units.items() if bound.get(('texture', u)) != glo}
                if len(stale) > 2:
                    first, end = min(stale), max(stale) + 1
                    run = [units.get(u, bound.get(('texture', u), 0)) for u in range(first, end)]
                    bound.update({('texture', u): glo for u, glo in zip(range(first, end), run)})
                    ops.append((_gl('glBindTextures'), (first, len(run), (_U * len(run))(*run))))
                else:
                    for u, glo in stale.items():
                        put(('texture', u), glo, 'glBindTextureUnit', u, glo)
                for n, (tex, read, write, level, form) in p.images.items():
                    tex, unit = take(tex), k._image_units[n]
                    form = form or made.image_format(tex, level)
                    args = (tex.glo, level, 1, 0, _IMAGE_ACCESS[read, write], form)
                    put(('image', unit), args, 'glBindImageTexture', unit, *args)
                for buffer, offset, size, index in p.buffers.values():
                    buffer = take(buffer)
                    args = (buffer.glo, offset, size if size >= 0 else buffer.size - offset)
                    target = GL.GL_SHADER_STORAGE_BUFFER
                    put(('buffer', index), args, 'glBindBufferRange', target, index, *args)
                for n, value in p.uniforms.items():
                    key = id(k), n
                    if key not in changing or n in self._names: continue
                    if k._values_equal(values[key], value): continue
                    values[key] = value
                    ops.append(made.uniform_op(p, n, value))
                put('program', k.glo, 'glUseProgram', k.glo)
                if p.groups is not None: ops.append((_gl('glDispatchCompute'), p.groups))
                else:
                    buffer, offset = take(p.indirect[0]), p.indirect[1]
                    target = GL.GL_DISPATCH_INDIRECT_BUFFER
                    put('indirect', buffer.glo, 'glBindBuffer', target, buffer.glo)
                    ops.append((_gl('glDispatchComputeIndirect'), (offset,)))
        plan[-1][1].append((_gl('glMemoryBarrier'), (END_BARRIER_BITS,)))
        return plan

    def _ready(self, values: Mapping[str, Any]) -> int:
        # builds it if it must, sets the launch's uniforms, and returns which plan is due
        if not self._passes: raise TlangError('the graph has no passes')
        if not self._plans or self._names != values.keys(): self._build(frozenset(values))

        for held in self._held:
            if is_released(held):
                raise TlangBindingError(
                    f'{held!r} is in the graph and was released: clear() the graph and lay it out '
                    f'again, or bind() another')

        # something else has set a kernel's uniforms since the last launch
        if self._writes != kernels.uniform_writes[0]:
            for k, name, value in self._settled: k.set_uniform(name, value)
            for name, targets in self._uniforms.items():
                for k, _ in targets: k.set_uniform(name, values[name])
            self._values = dict(values)
            kernels.uniform_writes[0] += 1
            self._writes = kernels.uniform_writes[0]
        for name, value in values.items():
            if Kernel._values_equal(self._values.get(name), value): continue
            self._values[name] = value
            for k, uniform in self._uniforms[name]:
                k._uniform_cache[name] = value
                uniform.value = value

        due = self._launches % len(self._plans)
        self._launches += 1
        return due

    def _done(self) -> None:
        kernels.invalidate_bindings(self.ctx)
        kernels.bump_texture_table_generation()
        kernels.bump_image_table_generation()

    def launch(self, **values: Any) -> None:
        """Runs the passes, with these uniforms in place of any they were given.

        Raises `TlangBindingError` if a kernel isn't given what it needs, or if a resource of the
        graph was released.
        """
        due = self._ready(values)
        try:
            for fn, args in self._ops[due]: fn(*args)
        finally: self._done()

    def profile(self, **values: Any) -> list[tuple[str, float]]:
        """Launches with the passes one at a time, and returns each one's name and GPU ms.

        Waits for the GPU.
        """
        queries = []
        due = self._ready(values)
        for p, ops in self._plans[due]:
            query = self.ctx.query(time=True)
            with query:
                for fn, args in ops: fn(*args)
                self.ctx.memory_barrier()
            queries.append((p.name, query))
        self._done()
        return [(name, query.elapsed / 1e6) for name, query in queries]

    def __str__(self) -> str:
        if not self._epochs and self._passes: self._order()
        rows = ('  '.join(p.name for p in passes) for passes in self._epochs)
        return '\n'.join(f'{i:3d}  {row}' for i, row in enumerate(rows))


class _Packed:
    """Stands in for a moderngl `Uniform`, to keep the bytes that setting one would send."""

    def __init__(self, uniform: Any) -> None:
        self.__dict__.update(uniform.__dict__)
        self.data = b''

    def write(self, data: bytes) -> None:
        self.data = data


class _Made:
    """What both plans of a graph ask for, made once."""

    def __init__(self) -> None:
        self._formats: dict[tuple[int, int], int] = {}
        self._uniforms: dict[tuple[int, str], Op] = {}

    def image_format(self, tex: Any, level: int) -> int:
        key = tex.glo, level
        if key not in self._formats:
            value = _I()
            GL.glGetTextureLevelParameteriv(*key, GL.GL_TEXTURE_INTERNAL_FORMAT, value)
            self._formats[key] = value.value
        return self._formats[key]

    def uniform_op(self, p: _Dispatch, name: str, value: Any) -> Op:
        key = id(p), name
        if key not in self._uniforms:
            uniform = p.kernel._plan[name][1]
            packed = _Packed(uniform)
            type(uniform).value.fset(packed, value)
            self._uniforms[key] = uniform.ctx._write_uniform, (
                uniform.program_obj, uniform.location, uniform.gl_type, uniform.array_length,
                uniform.element_size, packed.data)
        return self._uniforms[key]
