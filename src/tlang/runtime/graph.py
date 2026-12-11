# -------------------------------------------------------------
# @file          graph.py
# @description   Graph: a frame's passes, added once and launched every frame.
# @license       MIT
# -------------------------------------------------------------

import ctypes
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field
from functools import cache
from math import inf
from typing import Any

import moderngl as mgl
import numpy as np
from OpenGL import GL, platform

from tlang.errors import SourceLocation, TlangBindingError, TlangError
from tlang.runtime.artifact import IMAGE_DEFAULTS, uniform_writes, values_equal
from tlang.runtime.binding_shadow import is_released
from tlang.runtime.double import Double
from tlang.runtime.kernel import Kernel, invalidate_bindings
from tlang.runtime.printf_log import BUFFER_HANDLE as PRINTF_BUFFER_HANDLE
from tlang.runtime.reflection import program_resources
from tlang.runtime.resource_kinds import (
    BUFFER, IMAGE, SAMPLER, TARGET, TEXTURE_TYPES, UNIFORM, fits_declared, mismatch_error,
    read_and_written,
)

END_BARRIER_BITS = int(GL.GL_ALL_BARRIER_BITS)  # after a launch, and around a call
# what a kernel's dispatch takes by name and a graph's doesn't
KERNEL_OPTIONS = {'barrier', 'allow_unbound'}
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
    # PyOpenGL's wrapper costs more than most of these calls
    address = platform.PLATFORM.getExtensionProcedure(name.encode())
    return ctypes.CFUNCTYPE(None, *_SIGNATURES[name])(address)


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
    value = _I()
    if GL.glIsTexture(texture): GL.glGetTextureParameteriv(texture, what, value)
    return value.value


def _resource(value: Any) -> Resource:
    if isinstance(value, TEXTURE_TYPES): return 'texture', _shown(value.glo)
    if isinstance(value, mgl.Renderbuffer): return 'renderbuffer', value.glo
    if isinstance(value, mgl.Framebuffer): return 'framebuffer', value.glo
    return 'buffer', value.glo


def _resources_of(value: Any) -> list[Resource]:
    # a framebuffer is what it draws into
    if isinstance(value, mgl.Framebuffer):
        drawn = [*(value.color_attachments or ()), value.depth_attachment]
        return [_resource(r) for r in drawn if r is not None] or [_resource(value)]
    is_buffer = hasattr(value, 'bind_to_storage_buffer')
    if is_buffer or isinstance(value, (*TEXTURE_TYPES, mgl.Renderbuffer)): return [_resource(value)]
    raise TlangError(f'graph.call() uses textures, buffers and framebuffers, not {value!r}')


def _is_set(held: Any, value: Any) -> bool:
    # a list that changed in place is still equal to itself
    fixed = all(isinstance(v, (int, float)) for v in (value if type(value) is tuple else (value,)))
    return fixed and values_equal(held, value)


def _kept(value: Any) -> Any:
    # the caller can change a list later, or swap a Double
    return copy(value) if isinstance(value, (list, np.ndarray, Double)) else value


def _parts(value: Any) -> list[Any]:
    # a Double may hold tuples of textures
    if not isinstance(value, (tuple, list)): return [value]
    return [part for v in value for part in _parts(v)]


def _swapped_in(value: Any, swapped: Mapping[int, Any]) -> Any:
    # what is in the place of `value`, or of what is in it
    if isinstance(value, Double):
        value = copy(value)
        value.swap()
    if isinstance(value, (tuple, list)):
        parts = [_swapped_in(part, swapped) for part in value]
        return parts if isinstance(value, list) else tuple(parts)
    return swapped.get(id(value), value)


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray): return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, Double): return isinstance(b, Double) and a.now is b.now and a.last is b.last
    return a is b or (type(a) is type(b) and values_equal(a, b))


@dataclass(frozen=True)
class _Access:
    resource: Resource
    lo: float  # bytes of a buffer, or levels of a texture
    hi: float
    write: bool
    bits: int  # the barrier it needs


@dataclass(eq=False)
class _Pass:
    name: str
    accesses: list[_Access] = field(default_factory=list)
    part: int = 0  # which disjoint() it's in
    epoch: int = 0  # no barriers within an epoch
    resources: list[Any] = field(default_factory=list)  # all it uses

    @property
    def width(self) -> tuple[int, float]:
        # issue order within an epoch
        return 0, 0.0


@dataclass(eq=False)
class _Call(_Pass):
    run: Callable[[], None] = lambda: None
    everything: bool = False  # it may touch anything


@dataclass(eq=False)
class _Dispatch(_Pass):
    kernel: Kernel = None  # type: ignore[assignment]
    groups: tuple[int, int, int] | None = None
    indirect: tuple[Any, int] | None = None
    bindings: dict[str, Any] = field(default_factory=dict)  # its own
    # everything its kernel uses
    buffers: dict[str, tuple[Any, int, int, int]] = field(default_factory=dict)
    textures: dict[int, Any] = field(default_factory=dict)  # per unit
    images: dict[str, tuple[Any, bool, bool, int, int]] = field(default_factory=dict)
    uniforms: dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> tuple[int, float]:
        # narrow passes first: a wide one fills the GPU and holds up the next
        if self.groups is None: return 1, 0
        threads = 1
        for count, size in zip(self.groups, self.kernel.local_size): threads *= count * size
        return 2, threads


class _Usage:
    """What a kernel reads and writes."""

    def __init__(self, kernel: Kernel) -> None:
        writes, images = kernel._scan_writes()
        self.images = {kernel._image_names.get(name, name) for name in images}
        # per block, the byte ranges used and whether each may be written
        self.blocks: dict[str, list[tuple[float, float, bool]]] = {}
        handles = {binding: handle for handle, binding in kernel.bindings.items()}

        blocks = {b.index: b for b in map(kernel.mglo.__getitem__, kernel.mglo)
                  if isinstance(b, mgl.StorageBlock)}
        # per block, each member's first byte and whether it is used
        members: dict[int, dict[str, list[int]]] = {index: {} for index in blocks}
        variables = program_resources(
            kernel.glo, GL.GL_BUFFER_VARIABLE, GL.GL_BLOCK_INDEX, GL.GL_OFFSET,
            GL.GL_REFERENCED_BY_COMPUTE_SHADER)
        for name, index, offset, used in variables:
            member = name.removeprefix(blocks[index].name + '.').split('.')[0].split('[')[0]
            held = members[index].setdefault(member, [offset, 0])
            held[0], held[1] = min(held[0], offset), held[1] | used
        for index, held in members.items():
            if (handle := handles.get(blocks[index].binding)) is None: continue
            starts = sorted(lo for lo, _ in held.values())
            self.blocks[handle] = [
                # a member the scan didn't find counts as written
                (lo, next((s for s in starts if s > lo), inf),
                 writes.get(blocks[index].name, {}).get(member, True))
                for member, (lo, used) in held.items() if used
            ]


def _usage(kernel: Kernel) -> _Usage:
    if kernel._usage is None: kernel._usage = _Usage(kernel)
    return kernel._usage


class Graph:
    """A frame's passes, added once and launched every frame.

    Example:
        graph = Graph(ctx)
        graph.bind(_scene=scene, _blurred=blurred)
        graph.dispatch_for(blur, w, h, _out=blurred)
        graph.dispatch_for(tonemap, w, h, _out=screen)

        graph.launch(exposure=e)  # every frame

    tlang places the barriers, and overlaps passes that don't depend on each other. Changing the
    graph makes the next launch slow, so pass per-frame uniforms to `launch()`.
    """

    def __init__(self, ctx: mgl.Context) -> None:
        self.ctx = ctx
        self.clear()

    def clear(self) -> None:
        """Removes all passes and bindings."""
        self._passes: list[_Pass] = []
        self._bindings: dict[str, Any] = {}
        self._part = self._parts = 0
        # each with its `now` and `last` when it was added
        self._doubles: list[tuple[Double, Any, Any]] = []
        self._swaps: list[tuple[Any, Any]] = []  # what they hold
        self._turned = False  # whether they are the other way round in this launch
        # the uniforms each launch argument sets
        self._uniforms: dict[str, list[tuple[Kernel, Any]]] = {}
        # uniforms that are the same every launch
        self._settled: list[tuple[Kernel, str, Any]] = []
        self._values: dict[str, Any] = {}
        self._names: frozenset[str] = frozenset()
        self._held: list[Any] = []  # every texture and buffer used
        self._sized: list[mgl.Buffer] = []
        self._sizes: list[int] = []
        self._changed()

    def _changed(self) -> None:
        # the next launch rebuilds
        self._epochs: list[list[_Pass]] = []
        self._plans: list[list[tuple[_Pass, list[Op]]]] = []
        self._ops: list[list[Op]] = []
        self._writes = -1

    def bind(self, **values: Any) -> None:
        """Sets resources and uniforms for every pass.

        A pass's own bindings override these.
        """
        held = self._bindings
        if all(n in held and _same(held[n], v) for n, v in values.items()): return
        self._bindings |= {n: _kept(v) for n, v in values.items()}
        self._changed()

    @property
    def bindings(self) -> dict[str, Any]:
        """Everything bound, for a pipeline drawn in `call()`."""
        bound = self._bindings
        if self._turned: bound = {n: _swapped_in(v, self._swapped()) for n, v in bound.items()}
        return bound | self._values

    def dispatch(self, kernel: Kernel, x: int = 1, y: int = 1, z: int = 1, /,
                 **bindings: Any) -> None:
        """Adds a `kernel.dispatch()`."""
        self._add(kernel, bindings, groups=(x, y, z))

    def dispatch_for(self, kernel: Kernel, x: int, y: int = 1, z: int = 1, /,
                     **bindings: Any) -> None:
        """Adds a `kernel.dispatch_for()`."""
        self._add(kernel, bindings, groups=kernel.groups_for(x, y, z))

    def dispatch_indirect(self, kernel: Kernel, buffer: mgl.Buffer, offset: int = 0, /,
                          **bindings: Any) -> None:
        """Adds a `kernel.dispatch_indirect()`."""
        self._add(kernel, bindings, indirect=(buffer, offset))

    def _add(self, kernel: Kernel, bindings: dict[str, Any], **size: Any) -> None:
        # else ignored, as a binding the kernel doesn't use
        options = KERNEL_OPTIONS & bindings.keys()
        if options := options - kernel.resource_declarations.keys():
            raise TlangError(
                f"a graph's dispatch of '{kernel.name}' takes no '{min(options)}='")
        kernel._check_names(bindings)
        if kernel.atomic_counters or kernel.uniform_blocks:
            raise TlangError(
                f"kernel '{kernel.name}' has an atomic counter or a uniform block, which graphs "
                f"don't support: dispatch it in graph.call()")
        bindings = {n: _kept(v) for n, v in bindings.items()}
        node = _Dispatch(kernel.name, part=self._part, kernel=kernel, bindings=bindings, **size)
        self._passes.append(node)
        self._changed()

    def swap(self, double: Double) -> None:
        """Swaps it before every launch, which then writes its `now` and may read its `last`."""
        if any(double is d for d, *_ in self._doubles): return
        self._doubles.append((double, double.now, double.last))
        self._swaps += zip(_parts(double.now), _parts(double.last), strict=True)
        self._changed()

    def _take_turns(self) -> None:
        # swaps the doubles for a launch
        turned = set()
        for double, now, last in self._doubles:
            if double.now is now and double.last is last: turned.add(True)
            elif double.now is last and double.last is now: turned.add(False)
            else: turned |= {True, False}
        if len(turned) > 1:
            raise TlangError("the graph's Doubles were swapped or filled since they were added: "
                             "let it swap them, or clear() it and lay it out again")
        for double, *_ in self._doubles: double.swap()
        self._turned = True in turned

    def _swapped(self) -> dict[int, Any]:
        return {id(x): y for a, b in self._swaps for x, y in ((a, b), (b, a))}

    @contextmanager
    def disjoint(self) -> Iterator[None]:
        """Lets the passes added inside overlap, though they use the same resources.

        No pass may read or write a part that another writes. tlang can't check that.
        """
        self._parts += 1
        self._part = self._parts
        try: yield
        finally: self._part = 0

    def call(self, run: Callable[[], None], *, reads: Iterable[Any] | None = None,
             writes: Iterable[Any] = ()) -> None:
        """Adds a function to run, such as a draw or a copy.

        `reads` and `writes` are the resources it uses. Without `reads`, nothing overlaps it.
        """
        name = getattr(run, '__name__', 'call')
        node = _Call(name, part=self._part, run=run, everything=reads is None)
        for values, write in ((reads or (), False), (writes, True)):
            for value in values:
                node.resources.append(value)
                node.accesses += [_Access(r, 0, inf, write, END_BARRIER_BITS)
                                  for r in _resources_of(value)]
        self._passes.append(node)
        self._changed()

    def _resolve(self, p: _Dispatch) -> None:
        # looks up everything the pass's kernel uses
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
            read, value = read_and_written(value)
            first, *rest = value if isinstance(value, tuple) else (value,)
            if hasattr(first, 'alive'):
                raise TlangBindingError(
                    f"kernel '{k.name}': a graph can't hold the temp buffer given as '{name}', "
                    f"which will be another's by the next launch", SourceLocation(module=k.name))
            if kind == BUFFER:
                offset, size = (*rest, *(0, -1)[len(rest):])
                p.buffers[name] = first, offset, size, k.bindings[name]
            elif kind == SAMPLER:
                units = k.texture_units[name]
                if isinstance(units, tuple): p.textures |= zip(units, value, strict=True)
                else: p.textures[units] = first
            elif kind in (IMAGE, TARGET):
                if kind == TARGET: p.textures[k.texture_units[name]] = read
                p.images[name] = (first, *rest, *IMAGE_DEFAULTS[len(rest):])
            else: p.uniforms[name] = value
        p.resources = [r for r, *_ in (*p.images.values(), *p.buffers.values())]
        p.resources += p.textures.values()
        if p.indirect is not None: p.resources.append(p.indirect[0])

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
            level += _first_level(tex)
            out.append(_Access(_resource(tex), level, level + 1, name in usage.images,
                               mgl.SHADER_IMAGE_ACCESS_BARRIER_BIT))
        if p.indirect is not None:
            buffer, offset = p.indirect
            out.append(_Access(_resource(buffer), offset, offset + INDIRECT_BYTES, False,
                               mgl.COMMAND_BARRIER_BIT))
        return out

    def _order(self) -> None:
        # a pass goes one epoch after the last it conflicts with
        _asked.cache_clear()
        for p in self._passes:
            if isinstance(p, _Dispatch):
                self._resolve(p)
                p.accesses = self._find_accesses(p)

        seen: dict[Resource, list[tuple[_Access, _Pass]]] = {}
        floor, last, merged = 0, -1, self._merged()
        for p in self._passes:
            p.epoch = floor
            for a in p.accesses:
                for b, q in seen.get(merged.get(a.resource, a.resource), ()):
                    if p.part and p.part == q.part: continue
                    if (a.write or b.write) and a.lo < b.hi and b.lo < a.hi:
                        p.epoch = max(p.epoch, q.epoch + 1)
            if isinstance(p, _Call) and p.everything:
                p.epoch = last + 1
                floor = p.epoch + 1
            last = max(last, p.epoch)
            for a in p.accesses:
                seen.setdefault(merged.get(a.resource, a.resource), []).append((a, p))
        self._epochs = [[] for _ in range(max(p.epoch for p in self._passes) + 1)]
        for p in self._passes: self._epochs[p.epoch].append(p)
        for passes in self._epochs: passes.sort(key=lambda p: p.width)

    def _merged(self) -> dict[Resource, Resource]:
        # swapping a texture and not its view, or not the framebuffer it is in, changes which passes
        # conflict. all that is swapped then counts as one resource
        swapped, place = self._swapped(), {}
        used = {id(r): r for p in self._passes for r in p.resources} if swapped else {}
        for value in used.values():
            other = swapped.get(id(value), value)
            for r, to in zip(_resources_of(value), _resources_of(other)):
                place.setdefault(r, set()).add(to)
        taken = [to for places in place.values() for to in places]
        if len(taken) == len(place) == len(set(taken)): return {}
        return {r: ('swapped', 0) for pair in self._swaps for v in pair for r in _resources_of(v)}

    def _build(self, names: frozenset[str]) -> None:
        self._plans = []  # one that fails is tried again
        self._order()
        self._names = names
        dispatches = [p for p in self._passes if isinstance(p, _Dispatch)]
        used = {id(p.kernel): p.kernel for p in dispatches}.values()
        for name in names:
            kinds = {k._plan[name][0] for k in used if name in k._plan}
            if not kinds:
                for k in used: k._check_names({name: None})
            if others := kinds - {UNIFORM}:
                raise TlangBindingError(
                    f"launch() takes uniforms, and '{name}' is a {others.pop()}: bind() another, "
                    f"or swap() it")
        self._uniforms = {
            name: [(k, k._plan[name][1]) for k in used if k._plan.get(name, ('',))[0] == UNIFORM]
            for name in names
        }

        for p in dispatches:
            for name, (kind, _) in p.kernel.resource_declarations.items():
                if kind != UNIFORM or name in names or name in p.uniforms: continue
                if not p.kernel._needs_value(name): continue
                raise TlangBindingError(
                    f"kernel '{p.kernel.name}' needs the uniform '{name}', which neither its "
                    f"dispatch in the graph, graph.bind() nor launch() gives",
                    SourceLocation(module=p.kernel.name))

        # a uniform one pass leaves out would keep another's value
        for k in used:
            given = [names | p.uniforms.keys() for p in dispatches if p.kernel is k]
            if partly := set.union(*map(set, given)) - set.intersection(*map(set, given)):
                raise TlangBindingError(
                    f"kernel '{k.name}' is in the graph {len(given)} times, and not each gives the "
                    f"uniform '{min(partly)}'", SourceLocation(module=k.name))

        # only uniforms that change within a launch are set in it
        order = [p for passes in self._epochs for p in passes if isinstance(p, _Dispatch)]
        last = {(id(p.kernel), name): value for p in order for name, value in p.uniforms.items()}
        changing = {(id(p.kernel), name) for p in order for name, value in p.uniforms.items()
                    if not values_equal(value, last[id(p.kernel), name])}
        kernel_of = {id(k): k for k in used}
        self._settled = [(kernel_of[k], name, value) for (k, name), value in last.items()
                         if name not in names]
        swaps = ({}, self._swapped()) if self._swaps else ({},)
        made = _Made()
        self._plans = [self._emit(swapped, changing, last, kernel_of, made) for swapped in swaps]
        self._ops = [[op for _, ops in plan for op in ops] for plan in self._plans]
        self._writes = -1

        held: dict[int, Any] = {id(r): r for pair in self._swaps for r in pair}
        for p in dispatches: held |= {id(r): r for r in p.resources}
        self._held = list(held.values())
        self._sized = [r for r in self._held if isinstance(r, mgl.Buffer)]
        self._sizes = [buffer.size for buffer in self._sized]

    def _emit(self, swapped: Mapping[int, Any], changing: set[tuple[int, str]],
              last: Mapping[tuple[int, str], Any], kernel_of: Mapping[int, Kernel],
              made: '_Made') -> list[tuple[_Pass, list[Op]]]:
        bound: dict[Any, Any] = {}  # what is bound so far
        values, cached = dict(last), dict(last)  # per uniform: in the program, in the kernel's cache
        plan: list[tuple[_Pass, list[Op]]] = []

        def put(slot: Any, value: Any, fn: str, *args: Any) -> None:
            if bound.get(slot) == value: return
            bound[slot] = value
            ops.append((_gl(fn), args))

        def behind() -> list[tuple[Kernel, str, Any]]:
            # what the kernels' caches have missed
            missed = [(kernel_of[k], n, values[k, n]) for k, n in changing
                      if not values_equal(values[k, n], cached[k, n])]
            cached.update(values)
            return missed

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
                    held = [(kernel_of[k], n, v) for (k, n), v in values.items()
                            if n not in self._names]
                    ops.append((self._run, (p.run, behind(), held)))
                    bound.clear()
                    continue

                k = p.kernel
                take = lambda value: swapped.get(id(value), value)
                units = {u: take(t).glo for u, t in p.textures.items()}
                known = {u: bound.get(('texture', u)) for u in range(max(units, default=-1) + 1)}
                for run in _runs(known | units, [u for u in units if known[u] != units[u]]):
                    if len(run) < 3:
                        for u, glo in run.items():
                            put(('texture', u), glo, 'glBindTextureUnit', u, glo)
                        continue
                    bound.update({('texture', u): glo for u, glo in run.items()})
                    textures = (_U * len(run))(*run.values())
                    ops.append((_gl('glBindTextures'), (min(run), len(run), textures)))
                for n, (tex, read, write, level, form) in p.images.items():
                    tex, unit = take(tex), k.image_units[n]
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
                    if values_equal(values[key], value): continue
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
        if missed := behind(): plan[-1][1].append((self._cache, (missed,)))
        return plan

    def _cache(self, uniforms: list[tuple[Kernel, str, Any]]) -> None:
        for k, name, value in uniforms: k._uniform_cache[name] = value

    def _run(self, run: Callable[[], None], missed: list[tuple[Kernel, str, Any]],
             held: list[tuple[Kernel, str, Any]]) -> None:
        # a call may use the graph's kernels, so each gets the state it expects
        self._cache(missed)
        self._done()
        writes = uniform_writes[0]
        run()

        if uniform_writes[0] == writes: return
        for k, name, value in held: k._set_uniform(name, value)
        self._set_launched()
        self._writes = uniform_writes[0]

    def _set_launched(self) -> None:
        for name, targets in self._uniforms.items():
            for k, _ in targets: k._set_uniform(name, self._values[name])

    def _ready(self, values: Mapping[str, Any]) -> int:
        # rebuilds if needed, sets the uniforms, returns the plan to run
        if not self._passes: raise TlangError('the graph has no passes')
        if not self._plans or self._names != values.keys(): self._build(frozenset(values))

        for held in self._held:
            if is_released(held):
                raise TlangBindingError(
                    f'{held!r} is in the graph and was released: clear() the graph and lay it out '
                    f'again, or bind() another')

        # orphan() can resize a buffer in place
        if [b.size for b in self._sized] != self._sizes: self._build(self._names)

        # something else set uniforms since the last launch
        if self._writes != uniform_writes[0]:
            for k, name, value in self._settled: k._set_uniform(name, value)
            self._values = dict(values)
            self._set_launched()
            uniform_writes[0] += 1
            self._writes = uniform_writes[0]
        for name, value in values.items():
            if _is_set(self._values.get(name), value): continue
            self._values[name] = value
            for k, uniform in self._uniforms[name]:
                k._uniform_cache[name] = value
                uniform.value = value

        self._take_turns()
        return int(self._turned)

    @contextmanager
    def _launching(self, values: Mapping[str, Any]) -> Iterator[int]:
        due = self._ready(values)
        try: yield due
        except BaseException:
            self._writes = -1  # the uniforms are midway
            raise
        finally: self._done()

    def _done(self) -> None:
        invalidate_bindings(self.ctx)

    def launch(self, **values: Any) -> None:
        """Runs the passes with these uniforms."""
        with self._launching(values) as due:
            for fn, args in self._ops[due]: fn(*args)

    def profile(self, **values: Any) -> list[tuple[str, float]]:
        """Launches one pass at a time, and returns each one's name and GPU ms.

        Waits for the GPU.
        """
        queries = []
        with self._launching(values) as due:
            for p, ops in self._plans[due]:
                query = self.ctx.query(time=True)
                with query:
                    for fn, args in ops: fn(*args)
                    self.ctx.memory_barrier()
                queries.append((p.name, query))
        return [(name, query.elapsed / 1e6) for name, query in queries]

    def __str__(self) -> str:
        if not self._epochs and self._passes: self._order()
        rows = ('  '.join(p.name for p in passes) for passes in self._epochs)
        return '\n'.join(f'{i:3d}  {row}' for i, row in enumerate(rows))


def _runs(units: Mapping[int, int | None], stale: Iterable[int]) -> list[dict[int, int]]:
    # the stale units in runs to bind at once. a run may take in other units, but not ones whose
    # texture isn't known
    runs: list[dict[int, int]] = []
    for u in sorted(stale):
        since = max(runs[-1]) + 1 if runs else 0
        between = {v: units[v] for v in range(since, u + 1)}
        if runs and None not in between.values(): runs[-1] |= between
        else: runs.append({u: units[u]})
    return runs


class _Packed:
    """Captures the bytes that setting a moderngl `Uniform` sends."""

    def __init__(self, uniform: Any) -> None:
        self.__dict__.update(uniform.__dict__)
        self.data = b''

    def write(self, data: bytes) -> None:
        self.data = data


class _Made:
    """Values both plans of a graph share."""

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
