# -------------------------------------------------------------
# @file          compile_ahead.py
# @author        Priyangkar Ghosh
# @created       2026-12-11
# @description   Compiles programs side by side, on the driver's own threads.
# @license       MIT
# -------------------------------------------------------------

import logging
from contextlib import contextmanager
from typing import Iterable, Iterator

from moderngl import Context
from OpenGL import GL
from OpenGL.GL.ARB.parallel_shader_compile import glMaxShaderCompilerThreadsARB
from OpenGL.GL.KHR.parallel_shader_compile import glMaxShaderCompilerThreadsKHR

from tlang.compiler.plan import ArtifactPlan
from tlang.runtime.gl_raw import call, clear_stale_errors
from tlang.shader_stages import ShaderStage

logger = logging.getLogger(__name__)

_ALL_THREADS = 0xFFFFFFFF
_SET_THREADS = {
    'GL_KHR_parallel_shader_compile': glMaxShaderCompilerThreadsKHR,
    'GL_ARB_parallel_shader_compile': glMaxShaderCompilerThreadsARB,
}
_STAGES = {
    ShaderStage.VERT: GL.GL_VERTEX_SHADER, ShaderStage.FRAG: GL.GL_FRAGMENT_SHADER,
    ShaderStage.GEOM: GL.GL_GEOMETRY_SHADER, ShaderStage.TESC: GL.GL_TESS_CONTROL_SHADER,
    ShaderStage.TESE: GL.GL_TESS_EVALUATION_SHADER, ShaderStage.COMP: GL.GL_COMPUTE_SHADER,
}


@contextmanager
def compiled_ahead(ctx: Context, artifacts: Iterable[ArtifactPlan]) -> Iterator[None]:
    """Within this, moderngl finds the programs in the driver's cache.

    moderngl compiles one at a time, waiting for each. Any error is left for it to find.
    """
    programs: list[int] = []
    try:
        _start(ctx, list(artifacts), programs)
        for program in programs: GL.glGetProgramiv(program, GL.GL_LINK_STATUS)  # waits
    except Exception as e:
        logger.info("Compiling one at a time: %s", e)
    try: yield
    finally:
        for program in programs: call(GL.glDeleteProgram, program)


def _start(ctx: Context, artifacts: list[ArtifactPlan], programs: list[int]) -> None:
    set_threads = next((fn for name, fn in _SET_THREADS.items() if name in ctx.extensions), None)
    if set_threads is None or len(artifacts) < 2: return

    clear_stale_errors('parallel compile')
    set_threads(_ALL_THREADS)
    for artifact in artifacts:
        programs.append(program := GL.glCreateProgram())
        for stage, source in artifact.sources.items():
            shader = GL.glCreateShader(_STAGES[stage])
            GL.glShaderSource(shader, source)
            GL.glCompileShader(shader)
            GL.glAttachShader(program, shader)
            GL.glDeleteShader(shader)  # once its program is
        GL.glLinkProgram(program)
