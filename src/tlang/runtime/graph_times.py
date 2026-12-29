# -------------------------------------------------------------
# @file          graph_times.py
# @description   GPU times of a graph's passes, read once the GPU has them.
# @license       MIT
# -------------------------------------------------------------

import ctypes
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from OpenGL import GL

from tlang.runtime.graph_ops import gl_function

LAUNCHES = 4  # that may wait for their times. a launch past them isn't timed


class PassTimes:
    """The times of a graph's launches. Nothing here waits for the GPU."""

    def __init__(self) -> None:
        self.newest: list[tuple[str, float]] = []
        # the passes of each launch, and the query of when each began and the last ended
        self._waiting: deque[tuple[list[str], list[int]]] = deque()
        self._free: list[int] = []

    @contextmanager
    def timing(self, names: list[str]) -> Iterator[Callable[[], None]]:
        """Gives what to call after each pass, which does nothing if too many launches wait."""
        self.collect()
        queries = self._take(len(names) + 1) if len(self._waiting) < LAUNCHES else []
        left = iter(queries)

        def stamp() -> None:
            # GL writes the time once it's done with all before this
            for query in left: return gl_function('glQueryCounter')(query, GL.GL_TIMESTAMP)

        try:
            stamp()
            yield stamp
        except BaseException:
            self._free += queries
            raise
        if queries: self._waiting.append((names, queries))

    def _take(self, count: int) -> list[int]:
        if (missing := count - len(self._free)) > 0:
            made = (ctypes.c_uint * missing)()
            GL.glGenQueries(missing, made)
            self._free += made
        queries, self._free = self._free[:count], self._free[count:]
        return queries

    def collect(self) -> None:
        """Reads the launches that the GPU has finished."""
        done, value = ctypes.c_int(), ctypes.c_uint64()
        while self._waiting:
            names, queries = self._waiting[0]
            gl_function('glGetQueryObjectiv')(
                queries[-1], GL.GL_QUERY_RESULT_AVAILABLE, ctypes.byref(done))
            if not done.value: return
            self._waiting.popleft()

            stamps = []
            for query in queries:
                gl_function('glGetQueryObjectui64v')(query, GL.GL_QUERY_RESULT, ctypes.byref(value))
                stamps.append(value.value)
            self.newest = [(name, (end - start) / 1e6)
                           for name, start, end in zip(names, stamps, stamps[1:])]
            self._free += queries

    def release(self) -> None:
        queries = self._free + [query for _, held in self._waiting for query in held]
        self._waiting.clear()
        self._free, self.newest = [], []
        if queries: GL.glDeleteQueries(len(queries), queries)
