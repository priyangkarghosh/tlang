# -------------------------------------------------------------
# @file          prepared_draw.py
# @description   A pipeline's draw whose resources are looked up once, for many draws a frame.
# @license       MIT
# -------------------------------------------------------------

import ctypes
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from OpenGL import GL

from tlang.runtime.artifact import values_equal
from tlang.runtime.binding_shadow import (
    BUFFERS, COUNTERS, IMAGES, NAMES, TEXTURES, UNIFORM_BLOCKS, is_released,
)
from tlang.runtime.draw_targets import Colour, Rect, checked_rect, drawing, screen, targets_of
from tlang.runtime.graph_ops import (
    IMAGE_ACCESS, Op, SharedOps, gl_function, replayed, texture_runs,
)

if TYPE_CHECKING: from tlang.runtime.pipeline import Pipeline


class PreparedDraw:
    """A pipeline's draw with a target, resources and uniforms of its own.

    Get one from `pipeline.prepare()`.
    """
    __slots__ = (
        '_pipeline', '_to', '_buffers', '_textures', '_images', '_blocks', '_counters',
        '_uniforms', '_ignored', '_target', '_state', '_ops', '_tables', '_draw', '_held',
        '_names', '_has_raw',
    )

    def __init__(self, pipeline: 'Pipeline', to: Any) -> None:
        if pipeline._doubles:
            double = min(pipeline._doubles)
            raise pipeline._error(f"can't prepare a draw with the Double '{double}': "
                                  f"prepare one for each of its two")
        self._pipeline = pipeline
        self._to = tuple(to) if isinstance(to, list) else to

        # what the pipeline has bound, which it may replace later
        self._buffers = tuple(pipeline._ssbo_bindings.values())
        self._blocks = tuple(pipeline._ubo_bindings.values())
        self._counters = {pipeline._atomic_counters[name][0]: held
                          for name, held in pipeline._counter_bindings.items()}
        self._textures = dict(_by_unit(pipeline._texture_units, pipeline._texture_bindings))
        self._images = dict(_by_unit(pipeline._image_units, pipeline._image_bindings))
        self._uniforms = pipeline._uniform_values()
        self._ignored: set[str] = set()  # names that only other shaders use
        self._look_up()

    def bind(self, **uniforms: Any) -> None:
        """Sets uniforms for its next draws. Those that only other shaders use are ignored."""
        held = self._uniforms
        for name in uniforms.keys() - held.keys() - self._ignored: self._check_ignored(name)
        for name, value in uniforms.items():
            if name in held: held[name] = value
        self._set_uniforms()

    def rasterize(
        self, vertices: int, /, *, instances: int = 1, first_instance: int = 0,
        clear: bool | Colour = False, viewport: Rect | None = None, scissor: Rect | None = None,
        barrier: bool | int = True, **uniforms: Any,
    ) -> None:
        """Like `pipeline.rasterize()`, with `first_instance` as the shader's `gl_BaseInstance`."""
        if self._names != NAMES.generation or self._has_raw: self._check()
        if uniforms: self.bind(**uniforms)
        elif self._pipeline._uniforms_of is not self: self._set_uniforms()
        if viewport is not None: viewport = checked_rect('viewport', viewport)
        if scissor is not None: scissor = checked_rect('scissor', scissor)

        with drawing(self._pipeline.ctx) as state:
            state.set(self._target, self._state, clear, viewport, scissor)
            for table in self._tables: table.generation += 1
            for fn, args in self._ops: fn(*args)
            self._draw(self._state.mode, 0, vertices, instances, first_instance)
        if barrier: self._pipeline._end(barrier)

    def _check_ignored(self, name: str) -> None:
        pipeline = self._pipeline
        if name in pipeline.resource_declarations:
            raise pipeline._error(f"takes '{name}' when a draw is prepared, not after")
        pipeline._check_names({name: None})
        self._ignored.add(name)

    def _set_uniforms(self) -> None:
        # they are the program's, so another draw of it may have set its own
        pipeline, held = self._pipeline, self._uniforms
        in_use = pipeline._immutable_uniforms
        for name, value in held.items():
            used = in_use.get(name, self)
            if used is value: continue
            if values_equal(used, value): held[name] = used  # it is the same object next time
            else: pipeline._write_uniform(name, pipeline._plan[name][1], value)
        pipeline._uniforms_of = self

    def _check(self) -> None:
        # resizing a buffer gives it another name
        self._pipeline.glo  # raises if it was released
        for resource, glo, size in self._held:
            if is_released(resource):
                raise self._pipeline._error(f'has a prepared draw with a resource that was '
                                            f'released, {resource!r:.60}: prepare another')
            if resource.glo != glo or resource.size != size: return self._look_up()
        self._names = NAMES.generation

    def _look_up(self) -> None:
        """Finds its target and the GL calls that bind its resources."""
        pipeline = self._pipeline
        self._state = pipeline._draw_state()
        self._target = pipeline._target_of(self._to)
        ops: list[Op] = []
        shared = SharedOps()
        names = {unit: texture.glo for unit, texture in self._textures.items()}
        units = range(max(names, default=-1) + 1)
        for run in texture_runs({unit: names.get(unit) for unit in units}, names):
            textures = (ctypes.c_uint * len(run))(*run.values())
            ops.append((gl_function('glBindTextures'), (min(run), len(run), textures)))
        for unit, (image, read, write, level, form) in self._images.items():
            form = form or shared.image_format(image, level)
            access = IMAGE_ACCESS[read, write]
            ops.append((gl_function('glBindImageTexture'),
                        (unit, image.glo, level, 1, 0, access, form)))

        def bind_buffer(target: int, index: int, buffer: Any, offset: int, size: int) -> None:
            taken = size if size >= 0 else buffer.size - offset
            ops.append((gl_function('glBindBufferRange'),
                        (target, index, buffer.glo, offset, taken)))

        for buffer, offset, size, index in self._buffers:
            bind_buffer(GL.GL_SHADER_STORAGE_BUFFER, index, buffer, offset, size)
        for buffer, offset, size, index in self._blocks:
            bind_buffer(GL.GL_UNIFORM_BUFFER, index, buffer, offset, size)
        for index, (buffer, offset) in self._counters.items():
            size = pipeline._counter_bytes[index]
            bind_buffer(GL.GL_ATOMIC_COUNTER_BUFFER, index, buffer, offset, size)

        ops.append((gl_function('glUseProgram'), (pipeline.glo,)))
        ops.append((gl_function('glBindVertexArray'), (pipeline._empty.glo,)))
        self._ops = [replayed(op) for op in ops]
        self._draw = gl_function('glDrawArraysInstancedBaseInstance')
        self._tables = [table for table, used in (
            (TEXTURES, self._textures), (IMAGES, self._images), (BUFFERS, self._buffers),
            (UNIFORM_BLOCKS, self._blocks), (COUNTERS, self._counters),
        ) if used]

        held = list(self._resources())
        self._held = [(r, r.glo, r.size) for r in held]
        self._names = NAMES.generation
        # tlang isn't told when one of moderngl's own is resized or released
        self._has_raw = any(type(r).__module__.startswith('moderngl') for r in held)

    def _resources(self) -> Iterator[Any]:
        yield from self._textures.values()
        for held in (self._images.values(), self._buffers, self._blocks, self._counters.values()):
            for resource, *_ in held: yield resource
        yield from (target for target in targets_of(self._to) if target is not screen)


def _by_unit(units: Any, bound: Any) -> Iterator[tuple[int, Any]]:
    """What is bound to each unit, also those of an array."""
    for name, held in bound.items():
        unit = units[name]
        if isinstance(unit, tuple): yield from zip(unit, held, strict=True)
        else: yield unit, held


__all__ = ['PreparedDraw']
