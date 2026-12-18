# -------------------------------------------------------------
# @file          std430.py
# @description   A struct's numpy dtype as std430 lays out an item of a buffer, written as
#                `BufferLayout.dtype` reads one from the driver.
# @license       MIT
# -------------------------------------------------------------

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import regex as re

# a dtype, its alignment and the bytes it takes
Layout = tuple[np.dtype, int, int]

_SCALARS = {'float': 'f4', 'double': 'f8', 'int': 'i4', 'uint': 'u4', 'bool': 'u4'}
_COMPONENTS = {'': 'f4', 'd': 'f8', 'i': 'i4', 'u': 'u4', 'b': 'u4'}  # by what comes before 'vec'
_VECTOR = re.compile(r'([dibu]?)vec([234])')
_MATRIX = re.compile(r'(d?)mat([234])(?:x([234]))?')


@dataclass(frozen=True)
class StructMember:
    type_name: str  # a GLSL type, or a struct's name
    name: str
    shape: tuple[int, ...] = ()  # its array's sizes, the outermost first


def has_dtype(type_name: str) -> bool:
    """Whether numpy has a type for a scalar, vector or matrix of GLSL's."""
    if type_name in _SCALARS: return True
    return bool(_VECTOR.fullmatch(type_name) or _MATRIX.fullmatch(type_name))


def _round_up(size: int, alignment: int) -> int:
    return -(-size // alignment) * alignment


def _vector_alignment(component: np.dtype, count: int) -> int:
    # a vec3 aligns as a vec4
    return component.itemsize * (2 if count == 2 else 4)


def _basic(type_name: str) -> Layout:
    if type_name in _SCALARS:
        scalar = np.dtype(_SCALARS[type_name])
        return scalar, scalar.itemsize, scalar.itemsize
    if vector := _VECTOR.fullmatch(type_name):
        component, count = np.dtype(_COMPONENTS[vector.group(1)]), int(vector.group(2))
        dtype = np.dtype((component, (count,)))
        return dtype, _vector_alignment(component, count), component.itemsize * count

    matrix = _MATRIX.fullmatch(type_name)
    component = np.dtype(_COMPONENTS[matrix.group(1)])
    columns, rows = int(matrix.group(2)), int(matrix.group(3) or matrix.group(2))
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


def struct_dtype(name: str, structs: Mapping[str, Sequence[StructMember]]) -> np.dtype:
    """The dtype of an item of a buffer's array of `name`. `structs` has it and those it holds."""
    dtype, _, size = _struct(name, structs)
    return _padded(dtype, size)


__all__ = ['StructMember', 'has_dtype', 'struct_dtype']
