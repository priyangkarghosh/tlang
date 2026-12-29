# -------------------------------------------------------------
# @file          buffer_layout.py
# @description   BufferLayout: where the members of a buffer are in its memory.
# @license       MIT
# -------------------------------------------------------------

import difflib
import re
from collections.abc import Iterable
from typing import NamedTuple

import numpy as np
from moderngl import StorageBlock
from OpenGL import GL

from tlang.errors import TlangError
from tlang.runtime import gl_raw
from tlang.runtime.reflection import block_variables, program_resources
from tlang.runtime.resource_kinds import type_name
from tlang.shader_utils import LIST_COUNT, list_count

_PART = re.compile(r'[A-Za-z_]\w*|(?<=\[)\d+')
_TYPE = re.compile(r'([a-z]*?)(vec|mat)(\d)(?:x(\d))?$')
_SCALARS = {'float': 'f4', 'double': 'f8', 'int': 'i4', 'uint': 'u4', 'bool': 'u4'}
_VECTORS = {'': 'f4', 'd': 'f8', 'i': 'i4', 'u': 'u4', 'b': 'u4'}  # by what comes before 'vec'

_VARIABLE = (GL.GL_TYPE, GL.GL_OFFSET, GL.GL_ARRAY_SIZE, GL.GL_ARRAY_STRIDE, GL.GL_MATRIX_STRIDE,
             GL.GL_IS_ROW_MAJOR)
_TOP_LEVEL = (GL.GL_TOP_LEVEL_ARRAY_SIZE, GL.GL_TOP_LEVEL_ARRAY_STRIDE)

Path = tuple[str | int, ...]  # 'looks[0].end' as ('looks', 0, 'end')


class _Variable(NamedTuple):
    path: Path
    gl_type: int
    offset: int
    count: int  # an array's. 0 if it has no size, and -1 for an item of it
    stride: int  # an array's, else 0
    matrix_stride: int
    row_major: int
    top_count: int = 1  # of the array of structs it is in
    top_stride: int = 0


class BufferLayout:
    """Where the members of a buffer are in its memory. Get one from `shaders.layout(name)`.

    Example:
        layout = shaders.layout('Particles')
        buffer = ctx.buffer(reserve=layout.size(count))

        particles = np.zeros(count, layout.dtype)
        particles['position'] = positions
        buffer.write(particles)
    """

    def __init__(self, name: str, size: int, variables: Iterable[_Variable]) -> None:
        self._name = name
        self._size = size
        self._variables = sorted(variables, key=lambda v: v.offset)
        self._dtype: np.dtype | None = None

        # the array without a size that it may end in
        last = next((v.path[0] for v in self._variables if _is_unsized(v)), None)
        self._items = [v for v in self._variables if v.path[0] == last] if last is not None else []

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BufferLayout): return NotImplemented
        return (self._size, self._variables) == (other._size, other._variables)

    __hash__ = None  # type: ignore[assignment]

    @property
    def name(self) -> str: return self._name

    @property
    def dtype(self) -> np.dtype:
        """Its members' numpy dtype, or that of an item if it ends in an array without a size."""
        if self._dtype is None:
            if not self._items: self._dtype = _dtype(self._variables, 0, self._size)
            else: self._dtype = _dtype([_item_of(v) for v in self._items],
                                       self._items[0].offset, self._stride)
        return self._dtype

    def size(self, count: int | None = None) -> int:
        """How many bytes it takes, with `count` items if it ends in an array without a size."""
        if self._items:
            if count is None: raise TypeError(f"'{self._name}' needs how many items it has")
            return self._items[0].offset + count * self._stride
        if count is not None: raise TypeError(f"'{self._name}' ends in no array without a size")
        return self._size

    def offset(self, member: str) -> int:
        """The byte where a member starts, such as 'counts' or 'light.colour'."""
        wanted = member.split('.')
        paths = [([p for p in v.path if isinstance(p, str)], v.offset) for v in self._variables]
        for path, offset in paths:
            if path[:len(wanted)] == wanted: return offset
        near = difflib.get_close_matches(member, ['.'.join(path) for path, _ in paths], n=1)
        raise KeyError(f"'{self._name}' has no '{member}'"
                       + (f". Did you mean '{near[0]}'?" if near else ''))

    @property
    def _stride(self) -> int:
        return self._items[0].top_stride or self._items[0].stride

    def __repr__(self) -> str:
        size = f'{self.size(0)} + {self._stride} an item' if self._items else self._size
        return f"BufferLayout('{self._name}', {size} bytes)"


def layout_of(artifact, name: str) -> BufferLayout:
    """The layout of a buffer that a kernel or pipeline uses."""
    gl_raw.clear_stale_errors('layout')
    glo, storage = artifact.glo, name in artifact.bindings
    if storage: interface, members = GL.GL_SHADER_STORAGE_BLOCK, GL.GL_BUFFER_VARIABLE
    else: interface, members = GL.GL_UNIFORM_BLOCK, GL.GL_UNIFORM

    blocks = (artifact.mglo[n] for n in artifact.mglo)
    index = next(b.index for b in blocks if isinstance(b, StorageBlock)
                 and b.binding == artifact.bindings[name]) if storage else artifact.mglo[name].index
    (block, size), = program_resources(glo, interface, GL.GL_BUFFER_DATA_SIZE, indices=[index])

    found = program_resources(glo, members, *_VARIABLE, *(_TOP_LEVEL if storage else ()),
                              indices=block_variables(glo, interface, index))
    variables = []
    for full, *props in found:
        path = tuple(int(p) if p.isdigit() else p
                     for p in _PART.findall(full.removeprefix(block + '.')))
        stride = props[3]
        if stride: path = path[:-1]  # it ends in the array's own [0]
        variables.append(_Variable(path, *props))

    # a [list]'s count is `count` in Python, as in its shaders
    count = list_count(name)
    variables = [v._replace(path=(LIST_COUNT, *v.path[1:])) if v.path[0] == count else v for v in variables]

    # `[buffer] S name;` has the members of S
    if len({v.path[0] for v in variables}) == 1 and variables[0].path[0] == name \
            and len(variables[0].path) > 1 and isinstance(variables[0].path[1], str):
        variables = [v._replace(path=v.path[1:]) for v in variables]
    return BufferLayout(name, size, variables)


def _in_structs(v: _Variable) -> bool:
    # in an array of structs, of which the driver lists only the first
    return v.top_stride > 0 and len(v.path) > 1 and v.path[1] == 0


def _is_unsized(v: _Variable) -> bool:
    return v.top_count == 0 if _in_structs(v) else v.stride > 0 and v.count == 0


def _item_of(v: _Variable) -> _Variable:
    # its place in an item of the array that the buffer ends in
    if _in_structs(v): return v._replace(path=v.path[2:], top_count=1, top_stride=0)
    return v._replace(path=(), count=-1)


def _dtype(variables: list[_Variable], start: int, size: int = 0) -> np.dtype:
    # what is at `start` and takes `size` bytes, which may have padding at its end
    if not variables[0].path: return _variable_dtype(variables[0])

    groups: dict[str | int, list[_Variable]] = {}
    for v in variables: groups.setdefault(v.path[0], []).append(v._replace(path=v.path[1:]))
    starts = [group[0].offset for group in groups.values()]

    elements = [key for key in groups if isinstance(key, int)]
    if elements and elements != list(range(len(groups))):
        raise TlangError(
            f"the driver lists only elements {elements} of an array of structs, so the dtype can't "
            f"be read. Mark the struct [extern], and get it from shaders.struct('Name')")
    if 0 in groups:  # an array of structs, or of arrays
        first = groups[0]
        count, stride = len(groups), starts[1] - starts[0] if len(groups) > 1 else 0
        if first[0].top_stride: count, stride = first[0].top_count, first[0].top_stride
        first = [v._replace(top_count=1, top_stride=0) for v in first]
        return np.dtype((_dtype(first, starts[0], stride), (count,)))

    formats = [_dtype(group, at) for group, at in zip(groups.values(), starts)]
    offsets = [at - start for at in starts]
    ends = [at + f.itemsize for at, f in zip(offsets, formats)]
    return np.dtype({'names': list(groups), 'formats': formats, 'offsets': offsets,
                     'itemsize': max(size, *ends)})


def _variable_dtype(v: _Variable) -> np.dtype:
    glsl = type_name(v.gl_type)
    matrix = _TYPE.match(glsl)
    if matrix is None and glsl not in _SCALARS:
        raise TlangError(f"numpy has no type for a '{glsl}'")

    if matrix is None: base, shape = _SCALARS[glsl], ()
    else:
        prefix, kind, n, m = matrix.groups()
        base, shape = _VECTORS[prefix], (int(n),)
        if kind == 'mat':
            columns, rows = int(n), int(m or n)
            # each column is padded as it is in memory, and each item of an array
            lanes = v.matrix_stride // np.dtype(base).itemsize
            shape = (rows if v.row_major else columns, lanes)

    if v.stride:
        if len(shape) < 2:
            lanes = v.stride // np.dtype(base).itemsize
            shape = (lanes,) if shape or lanes > 1 else ()
        if v.count > 0: shape = (v.count, *shape)
    return np.dtype((base, shape)) if shape else np.dtype(base)


__all__ = ['BufferLayout', 'layout_of']
