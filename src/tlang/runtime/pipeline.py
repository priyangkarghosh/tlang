# -------------------------------------------------------------
# @file          pipeline.py
# @author        Priyangkar Ghosh
# @created       2026-09-07
# @description   Pipeline: the linked stages of a [program(...)].
# @license       MIT
# -------------------------------------------------------------

from collections.abc import Sequence

from moderngl import Buffer, Texture, VertexArray

from tlang.runtime.artifact import Artifact
from tlang.runtime.binding_shadow import BUFFERS, COUNTERS, IMAGES, TEXTURES
from tlang.runtime.resource_kinds import use_texture


class Pipeline(Artifact):
    """The linked stages of a `[program(...)]`. Get one with `shader.get_pipeline(name)`.

    Example:
        vao = ctx.vertex_array(pipeline.mglo, [])
        pipeline.bind(_image=texture, exposure=1.5)
        pipeline.render(vao, vertices=3)

    Draw with `render()`, as `vao.render()` draws with whatever other programs have bound.
    """
    __slots__ = ()

    _KIND = 'Pipeline'
    _RAN = 'rendered'
    _RUNNING = 'rendering'

    # a caller may draw with vao.render(), which tlang doesn't see
    _IMMEDIATE = True

    # each writes only its own binding, so the rest are current only if they were before it

    def bind_ssbo(self, buffer_name: str, buffer: Buffer, offset: int = 0, size: int = -1) -> None:
        current = self._bound_generation == BUFFERS.generation
        super().bind_ssbo(buffer_name, buffer, offset, size)
        self._write_ssbos((self._ssbo_bindings[buffer_name],))
        self._bound_generation = BUFFERS.generation if current else -1

    def bind_texture(self, name: str, texture: Texture | Sequence[Texture]) -> None:
        current = self._bound_texture_generation == TEXTURES.generation
        super().bind_texture(name, texture)
        if self._bound_texture_generation == TEXTURES.generation: return

        generation = TEXTURES.bump()
        use_texture(texture, self._texture_units[name])
        self._bound_texture_generation = generation if current else -1

    def bind_image(
        self, name: str, image: Texture, read: bool = True, write: bool = True, level: int = 0,
        format: int = 0,
    ) -> None:
        current = self._bound_image_generation == IMAGES.generation
        super().bind_image(name, image, read, write, level, format)
        if self._bound_image_generation == IMAGES.generation: return

        self._write_image(name)
        generation = IMAGES.bump()
        self._bound_image_generation = generation if current else -1

    def bind_counter(self, name: str, buffer: Buffer, offset: int = 0) -> None:
        current = self._bound_counter_generation == COUNTERS.generation
        super().bind_counter(name, buffer, offset)
        if self._bound_counter_generation == COUNTERS.generation: return

        self._write_counter(self._atomic_counters[name][0], buffer, offset)
        generation = COUNTERS.bump()
        self._bound_counter_generation = generation if current else -1

    def render(
        self, vao: VertexArray, mode: int | None = None, vertices: int = -1, first: int = 0,
        instances: int = -1,
    ) -> None:
        """`vao.render()` with this pipeline's resources bound."""
        self._assert_bindings()
        vao.render(mode, vertices, first, instances)

    def render_indirect(
        self, vao: VertexArray, buffer: Buffer, mode: int | None = None, count: int = -1,
        first: int = 0,
    ) -> None:
        """`vao.render_indirect()` with this pipeline's resources bound."""
        self._assert_bindings()
        vao.render_indirect(buffer, mode, count, first)

    def transform(
        self, vao: VertexArray, buffer: Buffer, mode: int | None = None, vertices: int = -1,
        first: int = 0, instances: int = -1, buffer_offset: int = 0,
    ) -> None:
        """`vao.transform()` with this pipeline's resources bound."""
        self._assert_bindings()
        vao.transform(buffer, mode, vertices, first, instances, buffer_offset)
