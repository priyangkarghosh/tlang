# -------------------------------------------------------------
# @file          graph.py
# @description   Graph: a frame's passes, added once and launched every frame.
# @license       MIT
# -------------------------------------------------------------

import ctypes
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import copy
from math import inf
from typing import Any

from _moderngl import InvalidObject
import moderngl as mgl
import numpy as np
from OpenGL import GL

from tlang.errors import SourceLocation, TlangBindingError, TlangError
from tlang.runtime import gl_raw
from tlang.runtime.arena import own
from tlang.runtime.artifact import (
    _NOT_SET, _SCALARS, Artifact, image_record, uniform_writes, values_equal,
)
from tlang.runtime.binding_shadow import is_released
from tlang.runtime.buffer import Buffer
from tlang.runtime.double import Double
from tlang.runtime.draw_targets import (
    Colour, Rect, clear_target, framebuffers_without_fbo, target_of, targets_of,
)
from tlang.runtime.graph_ops import (
    Op, SharedOps, UniformWriter, gl_function, replayed, texture_runs, uniform_writer,
)
from tlang.runtime.graph_passes import (
    Access, Call, Dispatch, Draw, Pass, Resource, Shaded, VertexDraw, lists_of, resources_of,
)
from tlang.runtime.graph_times import PassTimes
from tlang.runtime.graph_transfers import TEXTURE_BITS, Clear, Copy, Transfer, Upload, clear_of
from tlang.runtime.kernel import IMAGE_WRITE_BARRIER_BITS, Kernel, invalidate_bindings
from tlang.runtime.list import _COMMANDS_COMPLETE, UPDATE_BARRIER, List, _SharedFence
from tlang.runtime.pinned_buffer import PinnedBuffer
from tlang.runtime.pipeline import Pipeline
from tlang.runtime.printf_log import BUFFER_HANDLE as PRINTF_BUFFER_HANDLE
from tlang.runtime.resource_kinds import (
    BUFFER, COUNTER, IMAGE, SAMPLER, TARGET, UNIFORM, UNIFORM_BLOCK, fits_declared, mismatch_error,
    only_element, read_and_written,
)
from tlang.runtime.texture import Texture
from tlang.runtime.texture_views import Level, forget_views

END_BARRIER_BITS = int(GL.GL_ALL_BARRIER_BITS)  # around an opaque call
_BUFFER_END_BITS = (
    int(mgl.SHADER_STORAGE_BARRIER_BIT)
    | UPDATE_BARRIER
    | int(mgl.COMMAND_BARRIER_BIT)
    | int(mgl.VERTEX_ATTRIB_ARRAY_BARRIER_BIT)
    | int(mgl.ELEMENT_ARRAY_BARRIER_BIT)
    | int(mgl.UNIFORM_BARRIER_BIT)
)
_PINNED_END_BIT = int(GL.GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT)
_IMAGE_END_BITS = int(IMAGE_WRITE_BARRIER_BITS)
_COUNTER_BIT = int(mgl.ATOMIC_COUNTER_BARRIER_BIT)
# what a dispatch or a draw takes by name and a graph's doesn't
RUN_OPTIONS = {'barrier', 'allow_unbound'}
_IMAGE_ACCESS = {
    (True, True): GL.GL_READ_WRITE, (True, False): GL.GL_READ_ONLY, (False, True): GL.GL_WRITE_ONLY,
}
_BARRIER_LABELS = (
    (int(mgl.SHADER_STORAGE_BARRIER_BIT), 'SSBO'),
    (int(mgl.SHADER_IMAGE_ACCESS_BARRIER_BIT), 'IMG'),
    (int(mgl.TEXTURE_FETCH_BARRIER_BIT), 'TEX'),
    (int(mgl.COMMAND_BARRIER_BIT), 'CMD'),
    (int(mgl.FRAMEBUFFER_BARRIER_BIT), 'FB'),
    (int(mgl.VERTEX_ATTRIB_ARRAY_BARRIER_BIT), 'VTX'),
    (int(mgl.ELEMENT_ARRAY_BARRIER_BIT), 'IDX'),
    (UPDATE_BARRIER, 'BUF_UPD'),
    (_COUNTER_BIT, 'CTR'),
    (int(mgl.UNIFORM_BARRIER_BIT), 'UBO'),
    (int(mgl.TEXTURE_UPDATE_BARRIER_BIT), 'TEX_UPD'),
)


def _barrier_names(bits: int) -> str:
    if bits == END_BARRIER_BITS: return 'ALL'
    labels = [label for bit, label in _BARRIER_LABELS if bits & bit]
    rest = bits
    for bit, _ in _BARRIER_LABELS: rest &= ~bit
    if rest: labels.append(hex(rest))
    return '|'.join(labels) or '0'


def _bits_after_read(bits: int) -> int:
    # commands are read before the shader runs, so a write needn't wait for them. an opaque call's
    # bits stay whole, as GL refuses every bit but one
    return bits if bits == END_BARRIER_BITS else bits & ~int(mgl.COMMAND_BARRIER_BIT)


def _range_label(lo: float, hi: float) -> str:
    if lo == 0 and hi == inf: return ''
    end = 'inf' if hi == inf else str(int(hi))
    return f'[{int(lo)}:{end}]'


def _is_set(held: Any, value: Any) -> bool:
    # a list that changed in place is still equal to itself
    if type(value) in _SCALARS: return type(held) in _SCALARS and held == value
    if type(value) is tuple:
        if held is None: return False
        try: hash(value)  # rejects nested lists or numpy arrays
        except TypeError: return False
        return held is value or values_equal(held, value)
    return isinstance(value, (int, float)) and values_equal(held, value)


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
        value.now, value.last = (_swapped_in(part, swapped) for part in value)
    if isinstance(value, (tuple, list)):
        parts = [_swapped_in(part, swapped) for part in value]
        if isinstance(value, Level): return Level(*parts)
        return parts if isinstance(value, list) else tuple(parts)
    return swapped.get(id(value), value)


def _drawable(pipeline: Any) -> Pipeline:
    if isinstance(pipeline, Pipeline): return pipeline
    raise TlangError(f'a graph rasterizes pipelines, not {pipeline!r}')


def _check_released(resources: Iterable[Any]) -> None:
    for resource in resources:
        if not is_released(resource): continue
        raise TlangBindingError(
            f'{resource!r} is in the graph and was released: clear() the graph and lay it out '
            f'again, or bind() another')


def _check_lists(p: Shaded) -> None:
    # a plain buffer would never grow
    for name in lists_of(p.artifact):
        value = p.buffers[name][0]
        if isinstance(value, List): continue
        k = p.artifact
        raise TlangBindingError(
            f"{k._KIND.lower()} '{k.name}' declares '{name}' a [list], so it takes a List, which "
            f"grows, not {value!r}", SourceLocation(module=k.name))


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray): return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, Double): return isinstance(b, Double) and a.now is b.now and a.last is b.last
    return a is b or (type(a) is type(b) and values_equal(a, b))


class Graph:
    """A frame's passes, added once and launched every frame.

    Example:
        graph = Graph()
        graph.bind(_scene=scene, _blurred=blurred)
        graph.dispatch_for(blur, w, h, _out=blurred)
        graph.dispatch_for(tonemap, w, h, _out=screen)

        graph.launch(exposure=e)  # every frame

    tlang places the barriers, and overlaps passes that don't depend on each other. Changing the
    graph makes the next launch slow, so pass per-frame uniforms to `launch()`.
    """

    def __init__(self, ctx: mgl.Context | None = None) -> None:
        self.ctx = ctx or mgl.get_context()
        self._times = PassTimes()
        own(self._times)
        self.clear()

    def clear(self) -> None:
        """Removes all passes and bindings."""
        self._passes: list[Pass] = []
        self._bindings: dict[str, Any] = {}
        self._part = self._parts = 0
        # each with its `now` and `last` when it was added
        self._doubles: list[tuple[Double, Any, Any]] = []
        self._swaps: list[tuple[Any, Any]] = []  # what they hold
        self._turned = False  # whether they are the other way round in this launch
        # the uniforms each launch argument sets
        self._uniforms: dict[str, list[tuple[Artifact, Any, UniformWriter | None]]] = {}
        # uniforms that are the same every launch
        self._settled: list[tuple[Artifact, str, Any]] = []
        self._values: dict[str, Any] = {}
        self._names: frozenset[str] = frozenset()
        self._held: list[Any] = []  # every texture and buffer used
        self._held_tlang: list[Buffer | Texture] = []
        self._held_mglo: list[Any] = []
        self._held_programs: list[tuple[Artifact, Any]] = []
        self._held_flag: list[Any] = []
        self._sized_tlang: list[tuple[Buffer, int, int]] = []
        self._sized_raw: list[tuple[mgl.Buffer, int, int]] = []
        self._lists: list[List] = []
        self._counted: list[List] = []  # the lists its passes write
        self._end_barrier_bits = 0
        self._poll_id = 0
        self._draw_saved: tuple[Any, Any] | None = None
        self._draw_scissor: Any = None
        self._draw_whole: tuple[Any, Rect] | None = None  # what has a viewport, and its own
        self._draw_flags = 0
        self._times.release()
        self._flush: Callable[[], None] = gl_function('glFlush')
        self._barrier: Callable[[int], None] = gl_function('glMemoryBarrier')
        self._fence_fn: Callable[[int, int], Any] = gl_function('glFenceSync')
        self._changed()

    def _changed(self) -> None:
        # the next launch rebuilds
        self._epochs: list[list[Pass]] = []
        self._merged_map: dict[Resource, Resource] = {}
        self._plans: list[list[tuple[Pass, list[Op]]]] = []
        self._ops: list[list[Op]] = []
        self._writes = -1

    def bind(self, **values: Any) -> None:
        """Sets resources and uniforms for every pass.

        A pass's own bindings override these.
        """
        held = self._bindings
        for n, v in values.items():
            prev = held.get(n, _NOT_SET)
            if prev is v or (prev is not _NOT_SET and _same(prev, v)): continue
            break
        else: return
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
        self._add(kernel, bindings, threads=(x, y, z))

    def dispatch_indirect(self, kernel: Kernel, buffer: Any, offset: int = 0, /,
                          **bindings: Any) -> None:
        """Adds a `kernel.dispatch_indirect()`."""
        self._add(kernel, bindings, indirect=(buffer, offset))

    def _add(self, kernel: Kernel, bindings: dict[str, Any], **size: Any) -> None:
        if not isinstance(kernel, Kernel):
            raise TlangError(f'a graph dispatches kernels, not {kernel!r}')
        if threads := size.pop('threads', None): size['groups'] = kernel.groups_for(*threads)
        if (groups := size.get('groups')) is not None: kernel._check_groups(*groups)
        self._add_shaded(Dispatch(kernel.name, artifact=kernel, bindings=bindings, **size))

    def rasterize(
        self, pipeline: Pipeline, vertices: int, /, *, to: Any, instances: int = 1,
        clear: bool | Colour = False, viewport: Rect | None = None, scissor: Rect | None = None,
        area: Rect | None = None, **bindings: Any,
    ) -> None:
        """Adds a `pipeline.rasterize()`."""
        viewport, scissor = _drawable(pipeline)._rects(bindings, viewport, scissor, area)
        self._add_shaded(Draw(
            pipeline.name, artifact=pipeline, bindings=bindings, size=(vertices,), to=to,
            options=dict(instances=instances, clear=clear, viewport=viewport, scissor=scissor)))

    def rasterize_indirect(
        self, pipeline: Pipeline, buffer: Any, offset: int = 0, /, *, to: Any,
        clear: bool | Colour = False, viewport: Rect | None = None, scissor: Rect | None = None,
        area: Rect | None = None, **bindings: Any,
    ) -> None:
        """Adds a `pipeline.rasterize_indirect()`."""
        viewport, scissor = _drawable(pipeline)._rects(bindings, viewport, scissor, area)
        self._add_shaded(Draw(
            pipeline.name, artifact=pipeline, bindings=bindings, indirect=(buffer, offset), to=to,
            options=dict(clear=clear, viewport=viewport, scissor=scissor)))

    def render(
        self, pipeline: Pipeline, vao: mgl.VertexArray, mode: int | None = None,
        vertices: int = -1, first: int = 0, instances: int = -1, *, to: Any,
        clear: bool | Colour = False, viewport: Rect | None = None, scissor: Rect | None = None,
        **bindings: Any,
    ) -> None:
        """Adds a `pipeline.render()` with a target."""
        self._add_vertices(pipeline, vao, mode, bindings, viewport, scissor, to=to, clear=clear,
                           size=(vertices, first, instances))

    def render_indirect(
        self, pipeline: Pipeline, vao: mgl.VertexArray, buffer: Any, mode: int | None = None,
        count: int = -1, first: int = 0, *, to: Any, clear: bool | Colour = False,
        viewport: Rect | None = None, scissor: Rect | None = None, **bindings: Any,
    ) -> None:
        """Adds a `pipeline.render_indirect()` with a target."""
        _drawable(pipeline)._check_commands(buffer, count, first)
        self._add_vertices(pipeline, vao, mode, bindings, viewport, scissor, to=to, clear=clear,
                           size=(count, first), commands=buffer)

    def _add_vertices(
        self, pipeline: Pipeline, vao: mgl.VertexArray, mode: int | None, bindings: dict[str, Any],
        viewport: Rect | None, scissor: Rect | None, *, clear: bool | Colour, **draw: Any,
    ) -> None:
        _drawable(pipeline)._check_vertex_array(vao)
        viewport, scissor = pipeline._rects(bindings, viewport, scissor)
        self._add_shaded(VertexDraw(
            pipeline.name, artifact=pipeline, bindings=bindings, vao=vao, mode=pipeline._mode(mode),
            options=dict(clear=clear, viewport=viewport, scissor=scissor), **draw))

    def _add_shaded(self, p: Shaded) -> None:
        # else ignored, as a binding it doesn't use
        if options := RUN_OPTIONS & p.bindings.keys() - p.artifact.resource_declarations.keys():
            what = 'dispatch' if isinstance(p, Dispatch) else 'draw'
            raise TlangError(f"a graph's {what} of '{p.name}' takes no '{min(options)}='")
        p.artifact._check_names(p.bindings)
        p.bindings, p.part = {n: _kept(v) for n, v in p.bindings.items()}, self._part
        if isinstance(p, Draw) and isinstance(p.to, (Double, list)): p.to = _kept(p.to)
        self._passes.append(p)
        self._changed()

    def swap(self, double: Double) -> None:
        """Swaps it before every launch, which then writes its `now` and may read its `last`."""
        if not isinstance(double, Double): raise TlangError(f'a graph swaps Doubles, not {double!r}')
        if any(double is d for d, *_ in self._doubles): return
        self._doubles.append((double, double.now, double.last))
        self._swaps += zip(_parts(double.now), _parts(double.last), strict=True)
        self._changed()

    def _take_turns(self) -> None:
        # swaps the doubles for a launch
        normal = swapped = False
        for double, now, last in self._doubles:
            if double.now is now and double.last is last: normal = True
            elif double.now is last and double.last is now: swapped = True
            else: normal = swapped = True
        if normal and swapped:
            raise TlangError("the graph's Doubles were swapped or filled since they were added: "
                             "let it swap them, or clear() it and lay it out again")
        for double, *_ in self._doubles: double.swap()
        self._turned = normal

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
        if not callable(run): raise TlangError(f'a graph calls functions, not {run!r}')
        for values in (reads or (), writes):
            if not isinstance(values, Iterable):
                raise TlangError(f'reads= and writes= are lists, not {values!r}')
        reads_list = () if reads is None else tuple(reads)
        writes_list = tuple(writes)
        if not reads_list and (cleared := clear_of(run, writes_list)) is not None:
            return self.clear_resource(cleared)
        name = getattr(run, '__name__', 'call')
        node = Call(name, part=self._part, run=run, everything=reads is None)
        for values, write in ((reads_list, False), (writes_list, True)):
            for value in values:
                node.resources.append(value)
                node.accesses += [
                    Access(r, 0, inf, write, END_BARRIER_BITS) for r in resources_of(value)]
        self._passes.append(node)
        self._changed()

    def clear_resource(self, resource: Any, value: float | Sequence[float] = 0) -> None:
        """Adds a `clear()` of a texture or buffer. Of a `Double` it clears `now`."""
        self._add_transfer(Clear('clear', target=resource, value=value))

    def copy(self, source: Any, to: Any, /, **where: Any) -> None:
        """Adds a copy of a texture or buffer to another, whole or in part.

        `where` is that of `Texture.copy_to()`, or for buffers `offset`, `to_offset` and `size`.
        """
        self._add_transfer(Copy('copy', target=to, source=source, where=where))

    def upload(self, resource: Any, data: Any, /, **where: Any) -> None:
        """Adds an upload of `data`, or of what it returns if it's a function, in each launch.

        `where` is that of `Texture.upload()`, or `offset` for a buffer.
        """
        self._add_transfer(Upload('upload', target=resource, data=data, where=where))

    def _add_transfer(self, p: Transfer) -> None:
        p.part = self._part
        self._passes.append(p)
        self._changed()

    def _resolve(self, p: Shaded) -> None:
        # looks up everything the pass uses
        k, source = p.artifact, p.artifact.buffer_source or {}
        p.buffers, p.textures, p.images, p.uniforms = {}, {}, {}, {}
        p.blocks, p.counters = {}, {}
        for name, declared in k.resource_declarations.items():
            kind = declared[0]
            if name in p.bindings: value = p.bindings[name]
            elif name in self._bindings: value = self._bindings[name]
            elif name == PRINTF_BUFFER_HANDLE: value = k._ssbo_bindings[name][0]
            elif kind == BUFFER and name in source: value = source[name]
            elif kind == UNIFORM: continue
            else:
                raise TlangBindingError(
                    f"{k._KIND.lower()} '{k.name}' needs the {kind} '{name}', which neither its pass "
                    f"in the graph nor graph.bind() gives", SourceLocation(module=k.name))

            if not fits_declared(declared, value):
                raise mismatch_error(k._KIND, k.name, name, declared, value)
            read, value = read_and_written(value)
            first, *rest = value if isinstance(value, tuple) else (value,)
            if kind == BUFFER:
                offset, size = (*rest, *(0, -1)[len(rest):])
                if offset or size != -1: k._check_range(name, first, offset, size)
                p.buffers[name] = first, offset, size, k.bindings[name]
            elif kind == UNIFORM_BLOCK:
                offset, size = (*rest, *(0, -1)[len(rest):])
                block = k._mglo[name]
                k._check_block_range(name, first, offset, size, block.size)
                p.blocks[name] = first, offset, size, block.binding
            elif kind == COUNTER: self._resolve_counter(p, name, first, *rest)
            elif kind == SAMPLER:
                units = k.texture_units[name]
                if isinstance(units, tuple): p.textures |= zip(units, value, strict=True)
                else: p.textures[units] = only_element(value)
            elif kind in (IMAGE, TARGET):
                if kind == TARGET: p.textures[k.texture_units[name]] = read
                unit = k.image_units[name]
                if isinstance(unit, tuple):
                    p.images |= {(name, u): image_record(v) for u, v in zip(unit, value, strict=True)}
                else: p.images[name, unit] = image_record(value)
            else: p.uniforms[name] = value
        held = p.images, p.buffers, p.blocks, p.counters
        p.resources = [r for records in held for r, *_ in records.values()]
        p.resources += p.textures.values()
        if p.indirect is not None:
            k._check_counts(*p.indirect, 4 if isinstance(p, Draw) else 3)
            p.resources.append(p.indirect[0])
        if isinstance(p, Draw):
            if isinstance(p.to, Double): p.to = p.to.now
            p.resources += targets_of(p.to)
        if isinstance(p, VertexDraw):
            _check_released((p.vao,))
            if p.commands is not None: p.resources.append(p.commands)
        _check_released(p.resources)

    def _resolve_counter(self, p: Shaded, name: str, buffer: Any, offset: int = 0) -> None:
        k = p.artifact
        binding = k.atomic_counters[name][0]
        size = k._counter_bytes[binding]
        if offset < 0 or offset % 4 or offset + size > buffer.size:
            raise k._error(f"can't bind {size} bytes at {offset} of a buffer of {buffer.size} as "
                           f"'{name}': counters start within it, at a multiple of 4")
        given = p.counters.setdefault(binding, (buffer, offset, size))
        if given[0] is buffer and given[1] == offset: return
        raise k._error(f"has several atomic counters at binding {binding}, and '{name}' was given "
                       f"another buffer or offset than the rest: give each the same")

    def _order(self) -> None:
        # a pass goes one epoch after the last it conflicts with
        gl_raw.clear_stale_errors('graph')
        forget_views()
        for p in self._passes:
            if isinstance(p, Shaded):
                self._resolve(p)
                p.accesses = p.find_accesses()
                _check_lists(p)
            elif isinstance(p, Transfer):
                _check_released(p.resources)
                p.accesses = p.find_accesses()

        seen: dict[Resource, list[tuple[Access, Pass]]] = {}
        floor, last, merged = 0, -1, self._merged()
        self._merged_map = merged
        for p in self._passes:
            p.epoch = floor
            for a in p.accesses:
                for b, q in seen.get(merged.get(a.resource, a.resource), ()):
                    if p.part and p.part == q.part: continue
                    if (a.write or b.write) and a.lo < b.hi and b.lo < a.hi:
                        p.epoch = max(p.epoch, q.epoch + 1)
            if isinstance(p, Call) and p.everything:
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
            for r, to in zip(resources_of(value), resources_of(other)):
                place.setdefault(r, set()).add(to)
        for p in self._passes if swapped else ():
            if not isinstance(p, VertexDraw): continue
            for r, _ in p.fixed: place.setdefault(r, set()).add(r)
        taken = [to for places in place.values() for to in places]
        if len(taken) == len(place) == len(set(taken)): return {}
        return {r: ('swapped', 0) for pair in self._swaps for v in pair for r in resources_of(v)}

    def _build(self, names: frozenset[str]) -> None:
        self._plans = []  # one that fails is tried again
        self._order()
        self._names = names
        shaded = [p for p in self._passes if isinstance(p, Shaded)]
        used = {id(p.artifact): p.artifact for p in shaded}.values()
        for name in names:
            kinds = {p.artifact._plan[name][0] for p in shaded if name in p.artifact._plan}
            if not kinds:
                for p in shaded: p.artifact._check_names({name: None})
            if others := kinds - {UNIFORM}:
                raise TlangBindingError(
                    f"launch() takes uniforms, and '{name}' is a {others.pop()}: bind() another, "
                    f"or swap() it")
        self._uniforms = {
            name: [
                (k, u := k._plan[name][1], uniform_writer(k.glo, u))
                for k in used if k._plan.get(name, ('',))[0] == UNIFORM
            ]
            for name in names
        }

        for p in shaded:
            k = p.artifact
            for name, (kind, _) in k.resource_declarations.items():
                if kind != UNIFORM or name in names or name in p.uniforms: continue
                if not k._needs_value(name): continue
                raise TlangBindingError(
                    f"{k._KIND.lower()} '{k.name}' needs the uniform '{name}', which neither its "
                    f"pass in the graph, graph.bind() nor launch() gives",
                    SourceLocation(module=k.name))

        # a uniform one pass leaves out would keep another's value
        for k in used:
            given = [names | p.uniforms.keys() for p in shaded if p.artifact is k]
            if partly := set.union(*map(set, given)) - set.intersection(*map(set, given)):
                raise TlangBindingError(
                    f"{k._KIND.lower()} '{k.name}' is in the graph {len(given)} times, and not "
                    f"each gives the uniform '{min(partly)}'", SourceLocation(module=k.name))

        # only uniforms that change within a launch are set in it
        order = [p for passes in self._epochs for p in passes if isinstance(p, Shaded)]
        last = {(id(p.artifact), name): value for p in order for name, value in p.uniforms.items()}
        changing = {(id(p.artifact), name) for p in order for name, value in p.uniforms.items()
                    if not values_equal(value, last[id(p.artifact), name])}
        artifact_of = {id(k): k for k in used}
        self._settled = [(artifact_of[k], name, value) for (k, name), value in last.items()
                         if name not in names]
        held: dict[int, Any] = {id(r): r for pair in self._swaps for r in pair}
        for p in self._passes:
            if isinstance(p, (Shaded, Transfer)): held |= {id(r): r for r in p.resources}
        held |= {id(p.vao): p.vao for p in shaded if isinstance(p, VertexDraw)}
        self._held = list(held.values())
        self._held_tlang = [r for r in self._held if isinstance(r, (Buffer, Texture))]
        self._held_mglo = [
            r for r in self._held if not isinstance(r, (Buffer, Texture)) and hasattr(r, 'mglo')
        ]
        self._held_flag = [
            r for r in self._held if not isinstance(r, (Buffer, Texture)) and not hasattr(r, 'mglo')
        ]
        self._held_programs = [(k, k._mglo) for k in used]
        self._sized_tlang = [(b, b._gl.glo, b._gl.size) for b in self._held if isinstance(b, Buffer)]
        self._sized_raw = [(b, b.glo, b.size) for b in self._held if isinstance(b, mgl.Buffer)]
        # a list that only graph.call() uses grows too
        called = [r for p in self._passes if isinstance(p, Call) for r in p.resources]
        lists = {id(r): r for r in (*self._held, *called) if isinstance(r, List)}
        self._lists = list(lists.values())
        # a launch that writes one of a swapped pair may write either
        written = {a.resource for p in self._passes for a in p.accesses if a.write}
        partner = self._swapped()
        counted = [r for r in self._lists if resources_of(r)[0] in written]
        counted += [partner[id(r)] for r in counted if id(r) in partner]
        self._counted = list({id(r): r for r in counted}.values())
        has_pinned_write = any(
            isinstance(r, PinnedBuffer) and resources_of(r)[0] in written for r in self._held
        )

        epoch_bits, self._end_barrier_bits = self._epoch_barriers(has_pinned_write=has_pinned_write)
        swaps = ({}, self._swapped()) if self._swaps else ({},)
        made = SharedOps()
        self._plans = [
            self._emit(swapped, changing, last, artifact_of, made, epoch_bits,
                       self._end_barrier_bits)
            for swapped in swaps
        ]
        self._ops = [[replayed(op) for _, ops in plan for op in ops] for plan in self._plans]
        self._writes = -1

    def _epoch_barriers(self, *, has_pinned_write: bool = False) -> tuple[list[int], int]:
        # minimal barrier bits before each epoch, and the trailing barrier for external readers
        merged = self._merged_map
        # per resource: [lo, hi, write, bits, synced_bits] from earlier epochs
        prior: dict[Resource, list[list[Any]]] = {}
        all_dirty = False
        img_bit = int(mgl.SHADER_IMAGE_ACCESS_BARRIER_BIT)
        fb_bit = int(mgl.FRAMEBUFFER_BARRIER_BIT)
        buf_end = _BUFFER_END_BITS | (_PINNED_END_BIT if has_pinned_write else 0)
        out: list[int] = []
        for epoch, passes in enumerate(self._epochs):
            bits = 0
            if epoch:
                for p in passes:
                    if isinstance(p, Call) and p.everything:
                        bits = END_BARRIER_BITS
                        break
                    for a in p.accesses:
                        if all_dirty:
                            bits |= a.bits
                            continue
                        res = merged.get(a.resource, a.resource)
                        for entry in prior.get(res, ()):
                            if (a.write or entry[2]) and a.lo < entry[1] and entry[0] < a.hi:
                                need = a.bits
                                if a.write and not entry[2]: need |= _bits_after_read(entry[3])
                                if (entry[4] & need) != need: bits |= need
                if bits:
                    if bits == END_BARRIER_BITS:
                        prior.clear()
                        all_dirty = False
                    else:
                        for entries in prior.values():
                            for entry in entries: entry[4] |= bits
            out.append(bits)
            for p in passes:
                if isinstance(p, Call) and p.everything: all_dirty = True
                for a in p.accesses:
                    res = merged.get(a.resource, a.resource)
                    prior.setdefault(res, []).append([a.lo, a.hi, a.write, a.bits, 0])

        if all_dirty: return out, END_BARRIER_BITS
        end_bits = 0
        for entries in prior.values():
            for _, _, write, access_bits, synced_bits in entries:
                if not write: continue
                if access_bits == END_BARRIER_BITS: return out, END_BARRIER_BITS
                if access_bits in (fb_bit, TEXTURE_BITS): continue
                need = _IMAGE_END_BITS if access_bits & img_bit else buf_end
                if access_bits & _COUNTER_BIT: need |= _COUNTER_BIT
                end_bits |= need & ~synced_bits
        return out, end_bits

    def _emit(self, swapped: Mapping[int, Any], changing: set[tuple[int, str]],
              last: Mapping[tuple[int, str], Any], artifact_of: Mapping[int, Artifact],
              made: 'SharedOps', epoch_bits: list[int], end_bits: int) -> list[tuple[Pass, list[Op]]]:
        bound: dict[Any, Any] = {}  # what is bound so far
        values, cached = dict(last), dict(last)  # per uniform: in the program, in the artifact's cache
        plan: list[tuple[Pass, list[Op]]] = []

        def take(value: Any) -> Any: return swapped.get(id(value), value)

        def put(slot: Any, value: Any, fn: str, *args: Any) -> None:
            if bound.get(slot) == value: return
            bound[slot] = value
            ops.append((gl_function(fn), args))

        def behind() -> list[tuple[Artifact, str, Any]]:
            # what the artifacts' caches have missed
            missed = [(artifact_of[k], n, values[k, n]) for k, n in changing
                      if not values_equal(values[k, n], cached[k, n])]
            cached.update(values)
            return missed

        in_draw = False
        cur_fb: Any = None
        cur_blend: Any = None
        cur_depth: Any = None
        cur_srgb = False
        cur_viewport: Any = None
        cur_scissor: Any = None

        for passes, bits in zip(self._epochs, epoch_bits, strict=True):
            for p in passes:
                ops: list[Op] = []
                if bits: ops.append((gl_function('glMemoryBarrier'), (bits,)))
                bits = 0
                plan.append((p, ops))
                if in_draw and (isinstance(p, Call) or isinstance(p, Transfer) and p.draws):
                    ops.append((self._end_draws, ()))
                    in_draw = False
                    cur_fb = cur_blend = cur_depth = cur_viewport = cur_scissor = None
                    cur_srgb = False
                if isinstance(p, Transfer):
                    ops.append(p.op(take))
                    continue
                if isinstance(p, Call):
                    held = [(artifact_of[k], n, v) for (k, n), v in values.items()
                            if n not in self._names]
                    ops.append((self._run, (p.run, behind(), held)))
                    bound.clear()
                    continue

                k = p.artifact
                units = {u: take(t).glo for u, t in p.textures.items()}
                known = {u: bound.get(('texture', u)) for u in range(max(units, default=-1) + 1)}
                for run in texture_runs(known | units, [u for u in units if known[u] != units[u]]):
                    if len(run) < 3:
                        for u, glo in run.items():
                            put(('texture', u), glo, 'glBindTextureUnit', u, glo)
                        continue
                    bound.update({('texture', u): glo for u, glo in run.items()})
                    textures = (ctypes.c_uint * len(run))(*run.values())
                    ops.append((gl_function('glBindTextures'), (min(run), len(run), textures)))
                for (_, unit), (tex, read, write, level, form) in p.images.items():
                    tex = take(tex)
                    form = form or made.image_format(tex, level)
                    args = (tex.glo, level, 1, 0, _IMAGE_ACCESS[read, write], form)
                    put(('image', unit), args, 'glBindImageTexture', unit, *args)
                for buffer, offset, size, index in p.buffers.values():
                    buffer = take(buffer)
                    args = (buffer.glo, offset, size if size >= 0 else buffer.size - offset)
                    target = GL.GL_SHADER_STORAGE_BUFFER
                    put(('buffer', index), args, 'glBindBufferRange', target, index, *args)
                for buffer, offset, size, index in p.blocks.values():
                    buffer = take(buffer)
                    args = (buffer.glo, offset, size if size >= 0 else buffer.size - offset)
                    target = GL.GL_UNIFORM_BUFFER
                    put(('block', index), args, 'glBindBufferRange', target, index, *args)
                for index, (buffer, *place) in p.counters.items():
                    args = (take(buffer).glo, *place)
                    target = GL.GL_ATOMIC_COUNTER_BUFFER
                    put(('counter', index), args, 'glBindBufferRange', target, index, *args)
                for n, value in p.uniforms.items():
                    key = id(k), n
                    if key not in changing or n in self._names: continue
                    if values_equal(values[key], value): continue
                    values[key] = value
                    ops.append(made.uniform_op(p, n, value))
                put('program', k.glo, 'glUseProgram', k.glo)
                if isinstance(p, Dispatch):
                    if p.groups is not None: ops.append((gl_function('glDispatchCompute'), p.groups))
                    else:
                        buffer, offset = take(p.indirect[0]), p.indirect[1]
                        target = GL.GL_DISPATCH_INDIRECT_BUFFER
                        put('indirect', buffer.glo, 'glBindBuffer', target, buffer.glo)
                        ops.append((gl_function('glDispatchComputeIndirect'), (offset,)))
                elif isinstance(p, Draw):
                    pipe: Pipeline = k  # type: ignore[assignment]
                    resolved = pipe._draw_state()
                    to = _swapped_in(p.to, swapped) if swapped else p.to
                    target = target_of(to, self.ctx, resolved, p.name)
                    fb, srgb = target.fb, target.srgb
                    clear = p.options['clear']
                    viewport, scissor = p.options['viewport'], p.options['scissor']
                    if not in_draw:
                        ops.append((self._begin_draws, ()))
                        in_draw = True
                    if fb is not cur_fb:
                        if cur_viewport is not None:
                            ops.append((self._set_viewport, (cur_fb.mglo, None)))
                        if cur_scissor is not None:
                            ops.append((self._set_scissor, (cur_fb.mglo, None)))
                        ops.append((self._use_fb, (fb, fb.mglo)))
                        cur_fb, cur_viewport, cur_scissor = fb, None, None
                    elif cur_scissor is not None and clear is not False:
                        ops.append((self._set_scissor, (fb.mglo, None)))
                        cur_scissor = None
                    if clear is not False:
                        ops.append((clear_target, (target, clear, resolved.farthest)))
                    if viewport != cur_viewport:
                        ops.append((self._set_viewport, (fb.mglo, viewport)))
                        cur_viewport = viewport
                    if scissor != cur_scissor:
                        ops.append((self._set_scissor, (fb.mglo, scissor)))
                        cur_scissor = scissor
                    if resolved.blend != cur_blend:
                        ops.append((self._set_blend, (resolved.blend,)))
                        cur_blend = resolved.blend
                    if resolved.depth != cur_depth:
                        ops.append((self._set_depth, (resolved.depth,)))
                        cur_depth = resolved.depth
                    if srgb != cur_srgb:
                        ops.append((self._set_srgb, (srgb,)))
                        cur_srgb = srgb
                    if isinstance(p, VertexDraw):
                        # moderngl's own, which binds these
                        for slot in ('program', 'vao', 'draw_indirect'): bound.pop(slot, None)
                        vao = p.vao.mglo
                        if p.commands is None: ops.append((vao.render, (p.mode, *p.size)))
                        else:
                            commands = take(p.commands).mglo
                            ops.append((vao.render_indirect, (commands, p.mode, *p.size)))
                        continue
                    put('vao', pipe._empty.glo, 'glBindVertexArray', pipe._empty.glo)
                    if p.indirect is None:
                        ops.append((
                            gl_function('glDrawArraysInstanced'),
                            (resolved.mode, 0, p.size[0], p.options['instances']),
                        ))
                    else:
                        buffer, offset = take(p.indirect[0]), p.indirect[1]
                        target = GL.GL_DRAW_INDIRECT_BUFFER
                        put('draw_indirect', buffer.glo, 'glBindBuffer', target, buffer.glo)
                        ops.append((gl_function('glDrawArraysIndirect'), (resolved.mode, offset)))
        if in_draw: plan[-1][1].append((self._end_draws, ()))
        if end_bits: plan[-1][1].append((gl_function('glMemoryBarrier'), (end_bits,)))
        if missed := behind(): plan[-1][1].append((self._cache, (missed,)))
        return plan

    def _begin_draws(self) -> None:
        ctx = self.ctx
        before = ctx.fbo
        is_gone = before is None or before.mglo.__class__ is InvalidObject
        self._draw_saved = framebuffers_without_fbo(ctx) if is_gone else (before, ctx.mglo.fbo)
        self._draw_scissor = self._draw_whole = None
        self._draw_flags = 0
        ctx.disable(mgl.BLEND | mgl.DEPTH_TEST)

    def _use_fb(self, fb: mgl.Framebuffer, fb_mglo: Any) -> None:
        self.ctx.fbo = fb
        fb_mglo.use()
        if fb_mglo.scissor is not None: fb_mglo.scissor = None

    def _set_viewport(self, fb_mglo: Any, viewport: Rect | None) -> None:
        if self._draw_whole is None: self._draw_whole = fb_mglo, fb_mglo.viewport
        if viewport is not None:
            fb_mglo.viewport = viewport
            return
        _, fb_mglo.viewport = self._draw_whole
        self._draw_whole = None

    def _set_scissor(self, fb_mglo: Any, scissor: Rect | None) -> None:
        fb_mglo.scissor = scissor
        self._draw_scissor = None if scissor is None else fb_mglo

    def _set_blend(self, blend: tuple[int, int] | None) -> None:
        ctx = self.ctx
        if blend is None:
            ctx.disable(mgl.BLEND)
            ctx.blend_func = mgl.DEFAULT_BLENDING
            self._draw_flags &= ~1
        else:
            ctx.enable(mgl.BLEND)
            ctx.blend_func, ctx.blend_equation = blend, mgl.FUNC_ADD
            self._draw_flags |= 1

    def _set_depth(self, depth: str | None) -> None:
        ctx = self.ctx
        if depth is None:
            ctx.disable(mgl.DEPTH_TEST)
            ctx.depth_func = '<'
            self._draw_flags &= ~2
        else:
            ctx.enable(mgl.DEPTH_TEST)
            ctx.depth_func = depth
            self._draw_flags |= 2

    def _set_srgb(self, on: bool) -> None:
        if on:
            self.ctx.enable_direct(GL.GL_FRAMEBUFFER_SRGB)
            self._draw_flags |= 4
        else:
            self.ctx.disable_direct(GL.GL_FRAMEBUFFER_SRGB)
            self._draw_flags &= ~4

    def _end_draws(self) -> None:
        if self._draw_saved is None: return
        ctx = self.ctx
        before, used = self._draw_saved
        self._draw_saved = None
        flags = self._draw_flags
        self._draw_flags = 0
        if flags & 3: ctx.disable(mgl.BLEND | mgl.DEPTH_TEST)
        if flags & 1: ctx.blend_func = mgl.DEFAULT_BLENDING
        if flags & 2: ctx.depth_func = '<'
        if flags & 4: ctx.disable_direct(GL.GL_FRAMEBUFFER_SRGB)
        if self._draw_scissor is not None:
            self._draw_scissor.scissor = None
            self._draw_scissor = None
        if self._draw_whole is not None: self._set_viewport(self._draw_whole[0], None)
        ctx.fbo = before
        used.use()

    def _cache(self, uniforms: list[tuple[Artifact, str, Any]]) -> None:
        for k, name, value in uniforms: k._record_uniform(name, value)

    def _run(self, run: Callable[[], None], missed: list[tuple[Artifact, str, Any]],
             held: list[tuple[Artifact, str, Any]]) -> None:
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
            value = self._values[name]
            for k, _, _ in targets: k._set_uniform(name, value)

    def _ready(self, values: Mapping[str, Any]) -> int:
        # rebuilds if needed, sets the uniforms, returns the plan to run
        if not self._passes: raise TlangError('the graph has no passes')
        if not self._plans or self._names != values.keys(): self._build(frozenset(values))
        for r in self._held_tlang:
            if r._gl.mglo.__class__ is InvalidObject: _check_released((r,))
        for r in self._held_mglo:
            if r.mglo.__class__ is InvalidObject: _check_released((r,))
        for r in self._held_flag:
            if getattr(r, '_released', False): _check_released((r,))
        for k, program in self._held_programs:
            if program.mglo.__class__ is not InvalidObject: continue
            raise k._error(
                'is in the graph and was released: clear() the graph and lay it out again')
        if self._lists:
            self._poll_id += 1
            poll_id = self._poll_id
            for held in self._lists: held._grow(poll_id)

        # orphan(), fit() and grow() resize a buffer in place
        resized = False
        for b, glo, size in self._sized_tlang:
            raw = b._gl
            if raw.glo != glo or raw.size != size:
                resized = True
                break
        if not resized:
            for b, glo, size in self._sized_raw:
                if b.glo != glo or b.size != size:
                    resized = True
                    break
        if resized: self._build(self._names)

        # something else set uniforms since the last launch
        if self._writes != uniform_writes[0]:
            for k, name, value in self._settled: k._set_uniform(name, value)
            self._values = dict(values)
            self._set_launched()
            uniform_writes[0] += 1
            self._writes = uniform_writes[0]
        elif values:
            held_values = self._values
            uniforms = self._uniforms
            for name, value in values.items():
                if _is_set(held_values.get(name), value): continue
                for k, uniform, fast in uniforms[name]:
                    if fast is None or not fast(value): k._send(name, uniform, value)
                    k._record_uniform(name, value)
                held_values[name] = value

        if self._doubles: self._take_turns()
        return int(self._turned)

    @contextmanager
    def _launching(self, values: Mapping[str, Any]) -> Iterator[int]:
        due = self._ready(values)
        try: yield due
        except BaseException:
            self._writes = -1  # the uniforms are midway
            raise
        else: self._count_lists()
        finally: self._done()

    def _count_lists(self) -> None:
        # copies what this launch counted, with one fence for all of them
        if not self._counted: return
        if not (self._end_barrier_bits & UPDATE_BARRIER): self._barrier(UPDATE_BARRIER)
        copied = []
        for held in self._counted:
            if (slot := held._counts.copy_only(held._gl.glo)) is not None:
                copied.append((held._counts, slot))
        if not copied: return
        fence = _SharedFence(self._fence_fn(_COMMANDS_COMPLETE, 0), len(copied))
        for counts, slot in copied: counts.attach(slot, fence)

    def _done(self) -> None:
        self._end_draws()
        invalidate_bindings(self.ctx)

    def launch(self, **values: Any) -> None:
        """Runs the passes with these uniforms."""
        due = self._ready(values)
        try:
            for fn, args in self._ops[due]: fn(*args)
        except BaseException:
            self._writes = -1  # the uniforms are midway
            raise
        else: self._count_lists()
        finally: self._done()
        # submit even small graphs without querying driver errors
        self._flush()

    def launch_timed(self, **values: Any) -> None:
        """A `launch()` that measures the GPU time of each pass, for `times`. Doesn't wait."""
        with self._launching(values) as due:
            plan = self._plans[due]
            with self._times.timing([p.name for p, _ in plan]) as stamp:
                for _, ops in plan:
                    for fn, args in ops: fn(*args)
                    stamp()
        self._flush()

    @property
    def times(self) -> list[tuple[str, float]]:
        """Each pass's name and GPU ms in the newest `launch_timed()` that the GPU has finished.

        That is some frames ago, and [] before the first. Of passes that overlap, each has the time
        from when the one before it was done, so they add up to the whole launch.
        """
        self._times.collect()
        return list(self._times.newest)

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

    def _resource_names(self) -> dict[Resource, str]:
        # readable names for resources in `explain()`, preferring bound shader names
        names: dict[Resource, str] = {}
        for name, value in self._bindings.items():
            for part in _parts(value):
                try:
                    for res in resources_of(part): names.setdefault(res, name)
                except TlangError: pass
        for p in self._passes:
            if not isinstance(p, Shaded): continue
            for name, (buf, *_) in (*p.buffers.items(), *p.blocks.items()):
                for res in resources_of(buf): names.setdefault(res, name)
            for (name, _), (tex, *_) in p.images.items():
                for res in resources_of(tex): names.setdefault(res, name)
            for name, units in p.artifact.texture_units.items():
                for unit in (units if isinstance(units, tuple) else (units,)):
                    if (tex := p.textures.get(unit)) is not None:
                        for res in resources_of(tex): names.setdefault(res, name)
        return names

    def _blocking_reasons(
        self, p: Pass, prev: list[Pass], merged: Mapping[Resource, Resource],
        names: Mapping[Resource, str],
    ) -> list[str]:
        if isinstance(p, Call) and p.everything: return ['opaque call']
        if any(isinstance(q, Call) and q.everything for q in prev): return ['opaque call']
        by_prev: dict[str, set[str]] = {}
        for a in p.accesses:
            ra = merged.get(a.resource, a.resource)
            for q in prev:
                if p.part and p.part == q.part: continue
                for b in q.accesses:
                    rb = merged.get(b.resource, b.resource)
                    if ra != rb or not (a.write or b.write): continue
                    if not (a.lo < b.hi and b.lo < a.hi): continue
                    kind = 'WAW' if (a.write and b.write) else ('RAW' if b.write else 'WAR')
                    rname = names.get(ra, f'{ra[0]}#{ra[1]}')
                    span = _range_label(max(a.lo, b.lo), min(a.hi, b.hi))
                    by_prev.setdefault(q.name, set()).add(f'{rname}{span} ({kind})')
        return [f'{q}: {", ".join(sorted(items))}' for q, items in sorted(by_prev.items())]

    def explain(self) -> str:
        """The epochs, their barrier bits, and the hazards that kept each pass from moving earlier."""
        if not self._passes: return ''
        if not self._epochs: self._order()
        written = {a.resource for p in self._passes for a in p.accesses if a.write}
        has_pinned = any(
            isinstance(r, PinnedBuffer) and resources_of(r)[0] in written
            for p in self._passes for r in p.resources
        )
        barriers, end_bits = self._epoch_barriers(has_pinned_write=has_pinned)
        names = self._resource_names()
        merged = self._merged_map
        lines: list[str] = []
        for epoch, passes in enumerate(self._epochs):
            tag = f' [{_barrier_names(barriers[epoch])}]' if barriers[epoch] else ''
            lines.append(f'{epoch:3d}{tag}  {"  ".join(p.name for p in passes)}')
            if not epoch: continue
            prev = self._epochs[epoch - 1]
            for p in passes:
                reasons = self._blocking_reasons(p, prev, merged, names)
                if reasons: lines.append(f'       {p.name} <- {"; ".join(reasons)}')
        if end_bits: lines.append(f'end [{_barrier_names(end_bits)}]')
        return '\n'.join(lines)

    def __str__(self) -> str:
        if not self._epochs and self._passes: self._order()
        rows = ('  '.join(p.name for p in passes) for passes in self._epochs)
        return '\n'.join(f'{i:3d}  {row}' for i, row in enumerate(rows))
