# -------------------------------------------------------------
# @file          std430.py
# @description   A struct's numpy dtype as std430 lays out an item of a buffer, written as
#                `BufferLayout.dtype` reads one from the driver, and where each of its scalars
#                starts.
# @license       MIT
# -------------------------------------------------------------

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import regex as re

# a dtype, its alignment and the bytes it takes
Layout = tuple[np.dtype, int, int]
# where a scalar starts, and its dtype
Slot = tuple[int, np.dtype]

_SCALARS = {'float': 'f4', 'double': 'f8', 'int': 'i4', 'uint': 'u4', 'bool': 'u4'}
_COMPONENTS = {'': 'f4', 'd': 'f8', 'i': 'i4', 'u': 'u4', 'b': 'u4'}  # by what comes before 'vec'
_VECTOR = re.compile(r'([dibu]?)vec([234])')
_MATRIX = re.compile(r'(d?)mat([234])(?:x([234]))?')


@dataclass(frozen=True)
class StructMember:
    type_name: str  # a GLSL type, or a struct's name
    name: str
    shape: tuple[int, ...] = ()  # its array's sizes, the outermost first


@dataclass(frozen=True)
class Scalars:
    """A value in an item that holds no struct: a scalar, vector, matrix or array of them."""
    path: tuple[str | int, ...]  # the names of members and the indexes of items, from the item
    type_name: str
    shape: tuple[int, ...]
    slots: tuple[Slot, ...]  # in order, a matrix's column by column


def has_dtype(type_name: str) -> bool:
    """Whether numpy has a type for a scalar, vector or matrix of GLSL's."""
    if type_name in _SCALARS: return True
    return bool(_VECTOR.fullmatch(type_name) or _MATRIX.fullmatch(type_name))


def _round_up(size: int, alignment: int) -> int:
    return -(-size // alignment) * alignment


def _vector_alignment(component: np.dtype, count: int) -> int:
    # a vec3 aligns as a vec4
    return component.itemsize * (2 if count == 2 else 4)


def _grid(type_name: str) -> tuple[np.dtype, int, int]:
    """A scalar's, vector's or matrix's component, columns and rows. A vector is one column."""
    if type_name in _SCALARS: return np.dtype(_SCALARS[type_name]), 1, 1
    if vector := _VECTOR.fullmatch(type_name):
        return np.dtype(_COMPONENTS[vector.group(1)]), 1, int(vector.group(2))
    matrix = _MATRIX.fullmatch(type_name)
    columns = int(matrix.group(2))
    return np.dtype(_COMPONENTS[matrix.group(1)]), columns, int(matrix.group(3) or columns)


def _basic(type_name: str) -> Layout:
    component, columns, rows = _grid(type_name)
    if rows == 1: return component, component.itemsize, component.itemsize
    if columns == 1:
        dtype = np.dtype((component, (rows,)))
        return dtype, _vector_alignment(component, rows), component.itemsize * rows

    # each column is a vector of its rows, padded as an item of an array
    stride = _vector_alignment(component, rows)
    dtype = np.dtype((component, (columns, stride // component.itemsize)))
    return dtype, stride, columns * stride


def _padded(dtype: np.dtype, itemsize: int) -> np.dtype:
    """A struct's dtype, with the padding at its end that an array of them has."""
    fields = [dtype.fields[name] for name in dtype.names]
    return np.dtype({'names': list(dtype.names), 'formats': [f[0] for f in fields],
                     'offsets': [f[1] for f in fields], 'itemsize': itemsize})


def _in_array(dtype: np.dtype, stride: int) -> np.dtype:
    """A scalar's or a vector's dtype as an item of an array, which has all of its stride."""
    if len(dtype.shape) == 2: return dtype  # a matrix, whose columns are padded already
    lanes = stride // dtype.base.itemsize
    return np.dtype((dtype.base, (lanes,))) if dtype.shape or lanes > 1 else dtype.base


def _member(
    type_name: str, shape: Sequence[int], structs: Mapping[str, Sequence[StructMember]],
) -> Layout:
    if not shape: return _struct(type_name, structs) if type_name in structs else _basic(type_name)

    item, alignment, size = _member(type_name, shape[1:], structs)
    stride, count = _round_up(size, alignment), shape[0]
    taken = count * stride
    if len(shape) > 1: return np.dtype((item, (count,))), alignment, taken
    if type_name not in structs:
        item = _in_array(item, stride)
        return np.dtype((item.base, (count, *item.shape))), alignment, taken
    # `layout()` tells this stride by where the second item starts, so pads no array of one
    if count > 1: item = _padded(item, stride)
    return np.dtype((item, (count,))), alignment, taken


def _struct(name: str, structs: Mapping[str, Sequence[StructMember]]) -> Layout:
    """Its dtype without the padding at its end, as a member that isn't in an array has."""
    names, formats, offsets = [], [], []
    offset, alignment = 0, 1
    for member in structs[name]:
        dtype, member_alignment, size = _member(member.type_name, member.shape, structs)
        offset = _round_up(offset, member_alignment)
        names.append(member.name)
        formats.append(dtype)
        offsets.append(offset)
        offset += size
        alignment = max(alignment, member_alignment)

    end = max(at + dtype.itemsize for at, dtype in zip(offsets, formats))
    dtype = np.dtype({'names': names, 'formats': formats, 'offsets': offsets, 'itemsize': end})
    return dtype, alignment, _round_up(offset, alignment)


def _stride(
    type_name: str, shape: Sequence[int], structs: Mapping[str, Sequence[StructMember]],
) -> int:
    """How far apart the items of an array of these are."""
    _, alignment, size = _member(type_name, shape, structs)
    return _round_up(size, alignment)


def _slots(type_name: str, shape: Sequence[int]) -> list[Slot]:
    """Where each scalar of a scalar, vector, matrix or array of them starts, from where it does."""
    if shape:
        item, stride = _slots(type_name, shape[1:]), _stride(type_name, shape[1:], {})
        return [(i * stride + at, scalar) for i in range(shape[0]) for at, scalar in item]

    component, columns, rows = _grid(type_name)
    stride = _vector_alignment(component, rows)
    return [(column * stride + row * component.itemsize, component)
            for column in range(columns) for row in range(rows)]


def _values(
    type_name: str, shape: tuple[int, ...], structs: Mapping[str, Sequence[StructMember]],
    path: tuple[str | int, ...], start: int,
) -> list[Scalars]:
    if type_name not in structs:
        slots = tuple((start + at, scalar) for at, scalar in _slots(type_name, shape))
        return [Scalars(path, type_name, shape, slots)]
    if shape:
        stride = _stride(type_name, shape[1:], structs)
        return [value for i in range(shape[0])
                for value in _values(type_name, shape[1:], structs, (*path, i), start + i * stride)]

    fields = _struct(type_name, structs)[0].fields
    return [value for member in structs[type_name]
            for value in _values(member.type_name, member.shape, structs, (*path, member.name),
                                 start + fields[member.name][1])]


def struct_dtype(name: str, structs: Mapping[str, Sequence[StructMember]]) -> np.dtype:
    """The dtype of an item of a buffer's array of `name`. `structs` has it and those it holds."""
    dtype, _, size = _struct(name, structs)
    return _padded(dtype, size)


def struct_scalars(name: str, structs: Mapping[str, Sequence[StructMember]]) -> list[Scalars]:
    """The values of an item of `name` that hold no struct, in order, laid out as `struct_dtype`."""
    return _values(name, (), structs, (), 0)


__all__ = ['Scalars', 'StructMember', 'has_dtype', 'struct_dtype', 'struct_scalars']
