# -------------------------------------------------------------
# @file          pipeline.py
# @author        Priyangkar Ghosh
# @created       2026-09-07
# @description   Pipeline: the linked stages of a [program(...)].
# @license       MIT
# -------------------------------------------------------------

from typing import Any

from moderngl import Buffer, VertexArray

from tlang.runtime.artifact import Artifact


class Pipeline(Artifact):
    """The linked stages of a `[program(...)]`. Get one from the `ShaderManager`, by name.

    Example:
        screen = shaders.screen
        vao = ctx.vertex_array(screen.mglo, [])
        screen.render(vao, vertices=3, _image=texture, exposure=1.5)

    Draw with `render()`, as `vao.render()` draws with whatever is bound.
    """
    __slots__ = ()

    _KIND = 'Pipeline'
    _RAN = 'rendered'
    _RUNNING = 'rendering'

    def render(
        self, vao: VertexArray, mode: int | None = None, vertices: int = -1, first: int = 0,
        instances: int = -1, **bindings: Any,
    ) -> None:
        """Binds `bindings`, then runs `vao.render()`."""
        self._prepare(bindings)
        vao.render(mode, vertices, first, instances)

    def render_indirect(
        self, vao: VertexArray, buffer: Buffer, mode: int | None = None, count: int = -1,
        first: int = 0, **bindings: Any,
    ) -> None:
        """Binds `bindings`, then runs `vao.render_indirect()`."""
        self._prepare(bindings)
        vao.render_indirect(buffer, mode, count, first)

    def transform(
        self, vao: VertexArray, buffer: Buffer, mode: int | None = None, vertices: int = -1,
        first: int = 0, instances: int = -1, buffer_offset: int = 0, **bindings: Any,
    ) -> None:
        """Binds `bindings`, then runs `vao.transform()`."""
        self._prepare(bindings)
        vao.transform(buffer, mode, vertices, first, instances, buffer_offset)
