# -------------------------------------------------------------
# @file          compile_ahead.py
# @author        Priyangkar Ghosh
# @created       2026-12-11
# @description   Compiles programs side by side, on the driver's own threads, or takes them from a
#                store.
# @license       MIT
# -------------------------------------------------------------

import logging
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

from moderngl import ComputeShader, Context, Program
from OpenGL import GL
from OpenGL.GL.ARB.parallel_shader_compile import glMaxShaderCompilerThreadsARB
from OpenGL.GL.KHR.parallel_shader_compile import glMaxShaderCompilerThreadsKHR

from tlang.compiler.entry_store import BinaryStore, hashed
from tlang.compiler.plan import ArtifactPlan
from tlang.compiler.program_binary import ProgramBinary, load_program, read_binary, takes_binaries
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


def _loadable(plan: ArtifactPlan) -> bool:
    """Whether `load_program` can make it. moderngl keeps more about a program with other stages."""
    stages = {ShaderStage.COMP} if plan.is_kernel else {ShaderStage.VERT, ShaderStage.FRAG}
    if plan.sources.keys() != stages: return False
    return not any('subroutine' in src for src in plan.sources.values())


class Compiled:
    """The programs of a build that are compiled already, by their sources."""

    def __init__(self, ctx: Context, store: BinaryStore | None) -> None:
        self._ctx, self._store = ctx, store
        info = ctx.info
        self._driver = [str(info.get(name)) for name in ('GL_VENDOR', 'GL_RENDERER', 'GL_VERSION')]
        self.binaries: dict[str, ProgramBinary] = {}

    def key(self, artifact: ArtifactPlan) -> str:
        """A hash of the driver and what it compiles."""
        return hashed(*self._driver, artifact.code)

    def program(self, artifact: ArtifactPlan) -> Program | ComputeShader | None:
        """A program of its own for `artifact`, or None if it's still to compile."""
        if not self.binaries: return None
        if (binary := self.binaries.get(key := self.key(artifact))) is None: return None
        program = load_program(self._ctx, binary, artifact.is_kernel)
        if program is None and self._store is not None: self._store.forget(key)
        return program


@contextmanager
def compiled_ahead(
    ctx: Context, artifacts: Iterable[ArtifactPlan], store: BinaryStore | None = None,
) -> Iterator[Compiled]:
    """Gives the programs that `store` has or that compile. Any error is left for moderngl to find.

    moderngl compiles one at a time, waiting for each. Within this, it finds those that it still
    has to compile in the driver's cache.
    """
    compiled, programs = Compiled(ctx, store), {}
    try:
        _compile(ctx, {compiled.key(a): a for a in artifacts}, store, compiled.binaries, programs)
    except Exception as e:
        logger.info("Compiling one at a time: %s", e)
    try: yield compiled
    finally:
        for program in programs.values(): call(GL.glDeleteProgram, program)


def _compile(
    ctx: Context, artifacts: dict[str, ArtifactPlan], store: BinaryStore | None,
    binaries: dict[str, ProgramBinary], programs: dict[str, int],
) -> None:
    ready: set[str] = set()
    if takes_binaries(): ready = {key for key, plan in artifacts.items() if _loadable(plan)}
    if store is not None: binaries.update(store.get(ready))

    missing = {key: artifact for key, artifact in artifacts.items() if key not in binaries}
    _start(ctx, missing, ready, programs)
    made: dict[str, ProgramBinary] = {}
    for key, program in programs.items():
        linked = GL.glGetProgramiv(program, GL.GL_LINK_STATUS)  # waits
        if not linked or key not in ready: continue
        if (binary := read_binary(program)) is not None: made[key] = binary
    binaries.update(made)
    if store is not None: store.put(made)


def _start(
    ctx: Context, artifacts: dict[str, ArtifactPlan], ready: set[str], programs: dict[str, int],
) -> None:
    set_threads = next((fn for name, fn in _SET_THREADS.items() if name in ctx.extensions), None)
    # what can't be loaded is compiled twice, which only pays off side by side
    if set_threads is None or len(artifacts) < 2:
        artifacts = {key: plan for key, plan in artifacts.items() if key in ready}
    if not artifacts: return

    clear_stale_errors('parallel compile')
    if set_threads is not None: set_threads(_ALL_THREADS)
    for key, artifact in artifacts.items():
        programs[key] = program = GL.glCreateProgram()
        if key in ready:
            GL.glProgramParameteri(program, GL.GL_PROGRAM_BINARY_RETRIEVABLE_HINT, GL.GL_TRUE)
        for stage, source in artifact.sources.items():
            shader = GL.glCreateShader(_STAGES[stage])
            GL.glShaderSource(shader, source)
            GL.glCompileShader(shader)
            GL.glAttachShader(program, shader)
            GL.glDeleteShader(shader)  # once its program is
        GL.glLinkProgram(program)
