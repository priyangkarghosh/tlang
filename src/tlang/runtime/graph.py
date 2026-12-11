# -------------------------------------------------------------
# @file          graph.py
# @description   A frame's passes, recorded once in the order they are written and launched every
#                frame: tlang orders them, places the barriers and replays the GL calls.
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

from tlang.errors import TlangBindingError, TlangError
from tlang.runtime import kernel as kernels
from tlang.runtime.binding_shadow import is_released
from tlang.runtime.kernel import IMAGE_WRITE_BARRIER_BITS, Kernel
from tlang.runtime.resource_kinds import BUFFER, UNIFORM

# what the passes' writes are visible to after a launch, and either side of a call
END_BARRIER_BITS = (
    mgl.SHADER_STORAGE_BARRIER_BIT | mgl.COMMAND_BARRIER_BIT | mgl.ATOMIC_COUNTER_BARRIER_BIT
    | mgl.BUFFER_UPDATE_BARRIER_BIT | IMAGE_WRITE_BARRIER_BITS
)
INDIRECT_BYTES = 12  # three uints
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
    buffers: dict[str, tuple[Any, int, int, int]] = field(default_factory=dict)
    textures: dict[str, Any] = field(default_factory=dict)
    images: dict[str, tuple[Any, bool, bool, int, int]] = field(default_factory=dict)
    uniforms: dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> tuple[int, float]:
        # a wide pass fills the GPU and the next waits for all of it to start, so the narrow go
        # first. one that samples a texture it writes goes before them, as the driver has it wait
        # for everything issued earlier
        written = {a.resource for a in self.accesses if a.write and a.resource[0] == 'texture'}
        if any(not a.write and a.resource in written for a in self.accesses): return 0, 0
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
    """A frame's passes, recorded once and launched every frame.

    Example:
        if not graph.recorded:
            with graph.record():
                blur.dispatch_for(w, h, _input=a, _out=b)
                tonemap.dispatch_for(w, h, _input=b, _out=c)
        graph.launch(exposure=e)

    Dispatches run nothing while it records. A launch gives what running them in turn would. Passes
    that touch nothing of each other's overlap on the GPU, and the barriers between the rest come
    from what each kernel's GLSL reads and writes.

    The recording holds the textures and buffers themselves. Call `clear()` and record again after
    replacing one.
    """

    def __init__(self, ctx: mgl.Context) -> None:
        self.ctx = ctx
        self._launches = 0
        self.clear()

    def clear(self) -> None:
        """Forgets what was recorded."""
        self._passes: list[_Pass] = []
        self._part = self._parts = 0
        self._swaps: list[tuple[Any, Any]] = []
        self._plans: list[list[tuple[_Pass, list[Op]]]] = []
        self._ops: list[list[Op]] = []
        self._epochs: list[list[_Pass]] = []
        self._names: frozenset[str] = frozenset()
        # per name a launch gives, the uniforms it sets
        self._uniforms: dict[str, list[tuple[Kernel, Any]]] = {}
        # the uniforms every launch leaves as they were
        self._settled: list[tuple[Kernel, str, Any]] = []
        self._values: dict[str, Any] = {}
        self._held: list[Any] = []  # every texture and buffer the dispatches use
        self._writes = -1

    @property
    def recorded(self) -> bool:
        """Whether there is anything to launch."""
        return bool(self._passes)

    @contextmanager
    def record(self) -> Iterator[None]:
        """Adds the dispatches made inside to the graph, in place of running them.

        Raises `TlangError` for a draw or a kernel with atomic counters or uniform blocks. Those go
        in `call()`. An error inside clears the graph.
        """
        if kernels.recorder[0] is not None: raise TlangError('a graph is already recording')
        kernels.recorder[0] = self
        try:
            yield
        except BaseException:
            self.clear()
            raise
        finally:
            kernels.recorder[0] = None

    def swap(self, a: Any, b: Any) -> None:
        """Has `a` and `b` take each other's place every other launch.

        They are textures, buffers or equally long tuples of them.
        """
        if isinstance(a, (tuple, list)):
            for x, y in zip(a, b, strict=True): self.swap(x, y)
        else: self._swaps.append((a, b))

    def current(self, resource: Any) -> Any:
        """What took `resource`'s place in the last launch."""
        in_place = self._launches == 0 or self._launches % 2 == 1
        return resource if in_place else self._swapped().get(id(resource), resource)

    def _swapped(self) -> dict[int, Any]:
        return {id(x): y for a, b in self._swaps for x, y in ((a, b), (b, a))}

    @contextmanager
    def disjoint(self) -> Iterator[None]:
        """Lets the passes recorded inside overlap, though they write the same resources.

        They must write different parts of them. tlang can't check that.
        """
        self._parts += 1
        self._part = self._parts
        try: yield
        finally: self._part = 0

    def call(self, run: Callable[[], None], *, reads: Iterable[Any] | None = None,
             writes: Iterable[Any] = ()) -> None:
        """Records a pass that isn't a dispatch, such as a draw or a copy. Every launch calls `run`.

        `reads` and `writes` are the textures and buffers it uses. Without `reads` it waits for
        every pass before it, and those after wait for it.
        """
        name = getattr(run, '__name__', 'call')
        node = _Call(name, part=self._part, run=run, everything=reads is None)
        for held, write in ((reads or (), False), (writes, True)):
            node.accesses += [_Access(_resource(r), 0, inf, write, END_BARRIER_BITS) for r in held]
        self._passes.append(node)

    def _add(self, kernel: Kernel, groups: tuple[int, int, int] | None,
             indirect: tuple[Any, int] | None) -> None:
        # kernels call this while the graph records
        if kernel._atomic_counters or kernel.uniform_blocks:
            raise TlangError(
                f"kernel '{kernel.name}' has an atomic counter or a uniform block, which graphs "
                f"don't support: dispatch it in graph.call()")
        if kernel._mortal:
            raise TlangBindingError(
                f"kernel '{kernel.name}': a graph can't hold the temp buffer bound to "
                f"'{next(iter(kernel._mortal))}', which will be another's by the next launch")

        buffers = {n: (raw, offset, size, index)
                   for n, (_, offset, size, index, raw) in kernel._ssbo_bindings.items()}
        self._passes.append(_Dispatch(
            kernel.name, part=self._part, kernel=kernel, groups=groups, indirect=indirect,
            buffers=buffers,
            textures=dict(kernel._texture_bindings), images=dict(kernel._image_bindings),
            uniforms=dict(kernel._uniform_cache),
        ))

    def _find_accesses(self, p: _Dispatch) -> list[_Access]:
        usage, out = _usage(p.kernel), []
        for name, (buffer, offset, size, _) in p.buffers.items():
            end = offset + size if size >= 0 else inf
            for lo, hi, write in usage.blocks.get(name, ()):
                out.append(_Access(_resource(buffer), offset + lo, min(offset + hi, end), write,
                                   mgl.SHADER_STORAGE_BARRIER_BIT))
        for name, tex in p.textures.items():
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
            if isinstance(p, _Dispatch): p.accesses = self._find_accesses(p)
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
        for k in used: k.resource_declarations  # fills _plan
        for name in names:
            kinds = {k._plan[name][0] for k in used if name in k._plan}
            kinds |= {BUFFER for k in used if name in k._bindings}
            if others := kinds - {UNIFORM}:
                raise TlangBindingError(
                    f"launch() takes uniforms, and '{name}' is a {others.pop()}: record again to "
                    f"change it, or swap() it")
        self._uniforms = {
            name: [(k, k._plan[name][1]) for k in used if k._plan.get(name, ('',))[0] == UNIFORM]
            for name in names
        }

        # a uniform keeps its value between launches, so each sets only those that change within it
        order = [p for passes in self._epochs for p in passes if isinstance(p, _Dispatch)]
        last = {(id(p.kernel), name): value for p in order for name, value in p.uniforms.items()}
        changing = {(id(p.kernel), name) for p in order for name, value in p.uniforms.items()
                    if not Kernel._values_equal(value, last[id(p.kernel), name])}
        self._settled = [(k, name, value) for k in used for name in k._uniform_cache
                         if name not in names and (value := last.get((id(k), name))) is not None]
        swaps = ({}, self._swapped()) if self._swaps else ({},)
        self._plans = [self._emit(swapped, changing, last) for swapped in swaps]
        self._ops = [[op for _, ops in plan for op in ops] for plan in self._plans]
        self._writes = -1

        held: dict[int, Any] = {}
        for p in dispatches:
            held |= {id(tex): tex for tex in p.textures.values()}
            held |= {id(r): r for r, *_ in (*p.images.values(), *p.buffers.values())}
        self._held = list(held.values())

    def _emit(self, swapped: Mapping[int, Any], changing: set[tuple[int, str]],
              last: Mapping[tuple[int, str], Any]) -> list[tuple[_Pass, list[Op]]]:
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
                units = {k._texture_units[n]: take(t).glo for n, t in p.textures.items()}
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
                    form = form or _image_format(tex, level)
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
                    ops.append(_uniform_op(k._plan[n][1], value))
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
        if not self._passes: raise TlangError('the graph has nothing recorded')
        if not self._plans or self._names != values.keys(): self._build(frozenset(values))

        for held in self._held:
            if is_released(held):
                raise TlangBindingError(
                    f'{held!r} was released after the graph recorded it: clear() the graph and '
                    f'record again')

        # something else has set a kernel's uniforms since the last launch
        if self._writes != kernels.uniform_writes[0]:
            for k, name, value in self._settled: k.set_uniform(name, value)
            for name, targets in self._uniforms.items():
                for k, _ in targets: k.set_uniform(name, values[name])
            self._values = dict(values)
            kernels.uniform_writes[0] += 1
            self._writes = kernels.uniform_writes[0]
        for name, value in values.items():
            if self._values.get(name) == value: continue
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
        """Runs the passes, with these uniforms in place of those recorded.

        Raises `TlangBindingError` for a texture or a buffer, or if one it recorded was released.
        """
        due = self._ready(values)
        for fn, args in self._ops[due]: fn(*args)
        self._done()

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


def _image_format(tex: Any, level: int) -> int:
    value = _I()
    GL.glGetTextureLevelParameteriv(tex.glo, level, GL.GL_TEXTURE_INTERNAL_FORMAT, value)
    return value.value


def _uniform_op(uniform: Any, value: Any) -> Op:
    # moderngl's own packing, kept for every launch
    class Packed:
        pass
    data: list[bytes] = []
    stand_in = Packed()
    stand_in.__dict__.update(uniform.__dict__)
    stand_in.write = data.append
    type(uniform).value.fset(stand_in, value)
    return uniform.ctx._write_uniform, (
        uniform.program_obj, uniform.location, uniform.gl_type, uniform.array_length,
        uniform.element_size, data[0])
