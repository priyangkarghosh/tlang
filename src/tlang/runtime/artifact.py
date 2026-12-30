# -------------------------------------------------------------
# @file          artifact.py
# @description   Artifact: a linked program and what is bound to it by name. Kernel and Pipeline
#                are the two kinds.
# @license       MIT
# -------------------------------------------------------------

import ctypes
import difflib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, NamedTuple

import numpy as np
from moderngl import (
    Buffer, ComputeShader, Context, Program, Texture, Uniform, UniformBlock,
)
from _moderngl import InvalidObject
from OpenGL.GL import (
    GL_ATOMIC_COUNTER_BUFFER, GL_ATOMIC_COUNTER_BUFFER_BINDING, glBindBufferRange, glGetIntegeri_v,
)

from tlang.errors import SourceLocation, TlangBindingError, TlangError
from tlang.runtime import gl_raw
from tlang.runtime.binding_shadow import (
    BUFFERS, COUNTERS, IMAGES, NAMES, TEXTURES, UNIFORM_BLOCKS, Released, is_released,
    shadow_for,
)
from tlang.runtime.double import Double
from tlang.runtime.graph_ops import UniformWriter, uniform_writer
from tlang.runtime.resource_kinds import (
    BUFFER, COUNTER, IMAGE, SAMPLER, TARGET, UNIFORM, UNIFORM_BLOCK, Declaration,
    declarations, fits_declared, glsl_type, mismatch_error, only_element, read_and_written,
    use_texture,
)
from tlang.runtime.tree_names import TreeNames

IMAGE_DEFAULTS = (True, True, 0, 0)  # read, write, level, format
NOTHING: frozenset[str] = frozenset()
_NOT_SET = object()
_SCALARS = frozenset({int, float, bool})

# moves when a kernel sets a uniform, so a Graph checks its own
uniform_writes = [0]


SsboRecord = tuple[Buffer, int, int, int]  # its offset, size and index
ImageRecord = tuple[Texture, bool, bool, int, int]  # whether it's read and written, level, format


class BoundBuffer(NamedTuple):
    buffer: Any
    offset: int
    size: int  # -1 for the rest of it


class BoundImage(NamedTuple):
    texture: Any
    read: bool
    write: bool
    level: int
    format: int


class BoundCounter(NamedTuple):
    buffer: Any
    offset: int


@dataclass(slots=True, frozen=True)
class Bound:
    """What is bound to a kernel or pipeline, by name."""
    buffers: dict[str, BoundBuffer]
    textures: dict[str, Texture | Sequence[Texture]]
    images: dict[str, BoundImage | tuple[BoundImage, ...]]  # an array has several
    counters: dict[str, BoundCounter]
    uniform_blocks: dict[str, BoundBuffer]
    uniforms: dict[str, Any]


def values_equal(a: Any, b: Any) -> bool:
    # comparing numpy arrays gives an array, which has no truth value
    try: return bool(a == b)
    except (ValueError, TypeError): return False


def image_record(value: Any) -> ImageRecord:
    """An image as it was given: a texture, or a tuple of one and some of what follows it."""
    image, *given = value if isinstance(value, tuple) else (value,)
    return image, *given, *IMAGE_DEFAULTS[len(given):]


@cache
def _storage_step() -> int:
    return gl_raw.get_integer('GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT') or 1


@cache
def _block_step() -> int:
    return gl_raw.get_integer('GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT') or 1


def _is_immutable(value: Any) -> bool:
    # numpy's scalars round what they are compared with
    if type(value) is not tuple: return type(value) in _SCALARS
    try: hash(value)  # fails if it holds a list
    except TypeError: return False
    return True


class Artifact:
    """A linked program and what is bound to it by name."""
    __slots__ = (
        '_ctx', '_name', '_mglo', '_buffer_source', '_bindings', '_texture_units', '_image_units',
        '_atomic_counters', '_uniform_cache', '_immutable_uniforms', '_names', '_ssbo_bindings',
        '_texture_bindings', '_image_bindings', '_counter_bindings', '_ubo_bindings',
        '_bound_generation', '_bound_texture_generation', '_bound_image_generation',
        '_bound_counter_generation', '_bound_ubo_generation', '_shadow',
        '_sourced', '_declarations', '_plan', '_uniform_writers',
        '_defaults', '_complete', '_doubles', '_image_names',
        '_written_blocks', '_written_images', '_usage', '_counter_bytes', '_uniforms_of',
    )

    # for error messages
    _KIND = 'Artifact'
    _RAN = 'run'
    _RUNNING = 'running'
    _OPT_OUT = ''

    def __init__(
        self, ctx: Context, name: str, program: ComputeShader | Program,
        bindings: Mapping[str, int] | None = None,
        texture_units: Mapping[str, int | tuple[int, ...]] | None = None,
        image_units: Mapping[str, int | tuple[int, ...]] | None = None,
        atomic_counters: Mapping[str, tuple[int, int]] | None = None,
    ) -> None:
        self._ctx = ctx
        self._name = name
        self._mglo = program
        self._buffer_source: Mapping[str, Buffer] | None = None
        self._sourced: set[str] = set()  # the buffers bound from it
        self._names: TreeNames | None = None

        # what the program uses, and where tlang put it
        self._bindings = dict(bindings or {})
        self._texture_units = dict(texture_units or {})
        self._image_units = dict(image_units or {})
        self._atomic_counters = dict(atomic_counters or {})

        # what is bound. `bound` is the public view of it
        self._ssbo_bindings: dict[str, SsboRecord] = {}
        self._texture_bindings: dict[str, Texture | Sequence[Texture]] = {}
        self._image_bindings: dict[str, ImageRecord | tuple[ImageRecord, ...]] = {}
        self._counter_bindings: dict[str, tuple[Buffer, int]] = {}
        self._ubo_bindings: dict[str, tuple[Buffer, int, int, int]] = {}  # ends with its index
        self._uniform_cache: dict[str, Any] = {}
        self._immutable_uniforms: dict[str, Any] = {}
        self._uniforms_of: Any = None  # the prepared draw whose uniforms are all set

        # each table's generation when this last bound its resources there
        self._bound_generation = -1
        self._bound_texture_generation = -1
        self._bound_image_generation = -1
        self._bound_counter_generation = -1
        self._bound_ubo_generation = -1
        self._shadow = shadow_for(ctx)

        self._doubles: dict[str, Double] = {}  # those bound
        self._image_names: Mapping[str, str] = {}  # an image's name in the GLSL -> in Python
        self._counter_bytes: Mapping[int, int] = {}  # that it needs of each counter binding
        self._defaults: frozenset[str] = frozenset()  # the uniforms that need no value
        self._complete = False  # whether everything it uses was bound

        # what its GLSL may write: each block's members, and images
        self._written_blocks: Mapping[str, Mapping[str, bool]] = {}
        self._written_images: frozenset[str] = frozenset()
        self._usage: Any = None  # what it reads and writes, found on first use

        # found on first use
        self._declarations: dict[str, Declaration] | None = None
        self._plan: dict[str, tuple[str, Uniform | None]] = {}  # each name's kind and uniform
        self._uniform_writers: dict[str, UniformWriter | None] = {}

    @property
    def ctx(self) -> Context: return self._ctx

    @property
    def name(self) -> str: return self._name

    @property
    def mglo(self) -> ComputeShader | Program:
        """The moderngl object."""
        return self._mglo

    @property
    def glo(self) -> int: return self._mglo.glo

    @property
    def bindings(self) -> Mapping[str, int]:
        """The binding index of each buffer block it uses."""
        return self._bindings

    @property
    def texture_units(self) -> Mapping[str, int | tuple[int, ...]]:
        """The unit of each sampler, or the units of a sampler array."""
        return self._texture_units

    @property
    def image_units(self) -> Mapping[str, int | tuple[int, ...]]:
        """The unit of each image, or the units of an image array."""
        return self._image_units

    @property
    def atomic_counters(self) -> Mapping[str, tuple[int, int]]:
        """The (binding, offset) of each atomic counter it uses."""
        return self._atomic_counters

    @property
    def uniform_blocks(self) -> Mapping[str, int]:
        """The binding index of each uniform block."""
        return {n: b.binding for n in self._mglo if isinstance(b := self._mglo[n], UniformBlock)}

    @property
    def resource_declarations(self) -> Mapping[str, Declaration]:
        """The kind and GLSL type of each name that `bind()` takes."""
        if self._declarations is None:
            declared = self._declarations = declarations(
                self._mglo, self._bindings, self._texture_units, self._image_units,
                self._atomic_counters, self._image_names,
            )
            self._plan = {name: (kind, self._mglo[name] if kind == UNIFORM else None)
                          for name, (kind, _) in declared.items()}
            glo = self._mglo.glo
            self._uniform_writers = {
                name: uniform_writer(glo, u) for name, (kind, u) in self._plan.items()
                if kind == UNIFORM and u is not None
            }
        return self._declarations

    @property
    def bound(self) -> Bound:
        """A copy of what is bound to it."""
        return Bound(
            {name: BoundBuffer(*r[:3]) for name, r in self._ssbo_bindings.items()},
            dict(self._texture_bindings),
            {name: tuple(BoundImage(*r) for r in held) if isinstance(self._image_units[name], tuple)
             else BoundImage(*held) for name, held in self._image_bindings.items()},
            {name: BoundCounter(*r) for name, r in self._counter_bindings.items()},
            {name: BoundBuffer(*r[:3]) for name, r in self._ubo_bindings.items()},
            dict(self._uniform_cache),
        )

    @property
    def buffer_source(self) -> Mapping[str, Buffer] | None:
        """Where it finds the buffers it isn't given."""
        return self._buffer_source

    @buffer_source.setter
    def buffer_source(self, value: Mapping[str, Buffer] | None) -> None:
        self._buffer_source = value

    def bind(self, **resources: Any) -> None:
        """Binds buffers, textures, images, counters and uniforms by name.

        They stay bound until replaced. Those that only other shaders use are ignored.
        """
        self._bind(resources)

    def _bind(self, given: Mapping[str, Any]) -> None:
        # bind() without copying a dict that many kernels share
        declared = self._declarations
        if declared is None: declared = self.resource_declarations
        plan = self._plan
        names = self._names
        if self._buffer_source is not None: given = self._with_sourced(given)

        changed: list[tuple[str, str, Uniform | None, Any]] = []
        imm = self._immutable_uniforms
        ssbos = self._ssbo_bindings
        textures = self._texture_bindings
        images = self._image_bindings
        for name, value in given.items():
            entry = plan.get(name)
            if entry is None:
                # those it uses need no check of their names
                if names is not None: names.check(given, self)
                names = None
                continue
            kind, uniform = entry
            if kind == UNIFORM:
                held = imm.get(name, _NOT_SET)
                if held is value: continue  # most were given as the same object before
                t = type(value)
                if t in _SCALARS:
                    if held != value: changed.append((name, kind, uniform, value))
                    continue
                if values_equal(held, value): continue
                if t is tuple and _SCALARS.issuperset(map(type, value)):
                    changed.append((name, kind, uniform, value))  # numbers need no check of kind
                    continue
                same = False
            elif kind == BUFFER:
                held = ssbos.get(name)
                same = held is not None and held[0] is value and held[1] == 0 and held[2] == -1
            elif kind == SAMPLER:
                texture = textures.get(name)
                same = texture is value or type(value) is tuple and texture == value
            elif kind == IMAGE:
                image = images.get(name)
                same = (image is not None and image[0] is value and image[1] is True
                        and image[2] is True and image[3] == 0 and image[4] == 0)
            else: same = False
            if same: continue
            if not fits_declared(declared[name], value):
                raise mismatch_error(self._KIND, self._name, name, declared[name], value)
            changed.append((name, kind, uniform, value))

        # each is of the right kind, so only a number that doesn't fit its uniform raises here
        for name, kind, uniform, value in changed:
            if uniform is not None: self._write_uniform(name, uniform, value)
            else: self._hold(name, kind, value)

    def _with_sourced(self, given: Mapping[str, Any]) -> Mapping[str, Any]:
        source, sourced = self._buffer_source, self._sourced
        if given: sourced.difference_update(given)
        ssbos = self._ssbo_bindings
        for n in self._bindings:
            if n not in given and n not in ssbos and n in source: sourced.add(n)
        if not sourced: return given
        extra: dict[str, Any] | None = None
        for n in sourced:
            if n not in source: continue
            buf = source[n]
            held = ssbos.get(n)
            if held is not None and held[0] is buf and held[1] == 0 and held[2] == -1: continue
            if extra is None: extra = {}
            extra[n] = buf
        return given if extra is None else extra | given

    def _check_names(self, given: Mapping[str, Any]) -> None:
        # one that no shader mentions is misspelt
        if self._names is not None: self._names.check(given, self)

    def _hold(self, name: str, kind: str, value: Any) -> None:
        if isinstance(value, Double): self._doubles[name] = value
        else: self._doubles.pop(name, None)

        read, value = read_and_written(value)
        if kind == SAMPLER:
            # an array of one has one unit, as a plain sampler has
            self._hold_texture(name, only_element(value))
            return
        if kind == TARGET: self._hold_texture(name, read)
        if kind == BUFFER:
            if isinstance(value, tuple): self._hold_buffer(name, *value)
            else: self._hold_buffer(name, value)
        elif kind == IMAGE and isinstance(self._image_units[name], tuple):
            self._hold_records(name, tuple(map(image_record, value)))
        elif kind == IMAGE or kind == TARGET:
            if isinstance(value, tuple): self._hold_image(name, *value)
            else: self._hold_image(name, value)
        elif kind == COUNTER:
            if isinstance(value, tuple): self._hold_counter(name, *value)
            else: self._hold_counter(name, value)
        else:
            if isinstance(value, tuple): self._hold_uniform_block(name, *value)
            else: self._hold_uniform_block(name, value)

    def _set_uniform(self, name: str, value: Any) -> None:
        if self._is_set(name, value): return
        uniform = self._plan[name][1]
        self._write_uniform(name, uniform, value)

    def _is_set(self, name: str, value: Any) -> bool:
        # a list changed in place would equal itself and never be sent again
        return values_equal(self._immutable_uniforms.get(name, _NOT_SET), value)

    def _record_uniform(self, name: str, value: Any) -> None:
        self._uniform_cache[name], self._uniforms_of = value, None
        if _is_immutable(value): self._immutable_uniforms[name] = value
        else: self._immutable_uniforms.pop(name, None)

    def _uniform_values(self) -> dict[str, Any]:
        """What each uniform is, which asks GL about those never set."""
        held = self._uniform_cache
        return {name: held[name] if name in held else uniform.value
                for name, (kind, uniform) in self._plan.items() if kind == UNIFORM}

    def _write_uniform(self, name: str, uniform: Uniform, value: Any) -> None:
        fast = self._uniform_writers.get(name)
        if fast is None or not fast(value):
            self._send(name, uniform, value)  # goes first, as it raises on a value that doesn't fit
        self._record_uniform(name, value)
        uniform_writes[0] += 1

    def _send(self, name: str, uniform: Any, value: Any) -> None:
        # moderngl takes the only element of an array of one
        if self.resource_declarations[name][1].endswith('[1]'): value = only_element(value)
        try: Uniform.value.fset(uniform, value)
        except Exception as e:
            glsl = glsl_type(uniform)
            hint = f': a matrix is {uniform.dimension} numbers in a row' if 'mat' in glsl else ''
            raise self._error(f"can't set the {glsl} '{name}' to {value!r:.60}{hint}") from e

    def _hold_buffer(self, name: str, buffer: Buffer, offset: int = 0, size: int = -1) -> None:
        # a size of -1 means the rest of it
        prev = self._ssbo_bindings.get(name)
        if prev is not None and prev[0] is buffer and prev[1] == offset and prev[2] == size: return

        if offset or size != -1: self._check_range(name, buffer, offset, size)
        self._ssbo_bindings[name] = buffer, offset, size, self._bindings[name]
        self._bound_generation = -1

    def _check_range(self, name: str, buffer: Any, offset: int, size: int) -> None:
        # GL would leave what was there before
        step = _storage_step()
        taken = size if size >= 0 else buffer.size - offset
        if offset >= 0 and offset % step == 0 and taken > 0: return
        raise self._error(f"can't bind {taken} bytes at {offset} of a buffer of {buffer.size} as "
                          f"'{name}': it must start within it, at a multiple of {step}")

    def _check_block_range(
        self, name: str, buffer: Any, offset: int, size: int, needed: int,
    ) -> None:
        # GL would leave what was there before, or read past the end
        step, held = _block_step(), buffer.size - offset
        taken = held if size < 0 else min(size, held)
        if offset < 0 or offset % step:
            raise self._error(f"can't bind '{name}' at {offset} of a buffer: a uniform block "
                              f"starts at a multiple of {step}")
        if taken >= needed: return
        raise self._error(f"can't bind {max(taken, 0)} bytes as '{name}': the block has {needed}")

    def _hold_texture(self, name: str, texture: Texture | Sequence[Texture]) -> None:
        if self._texture_bindings.get(name) is texture: return

        # the caller can change a list later
        self._texture_bindings[name] = tuple(texture) if isinstance(texture, list) else texture
        self._bound_texture_generation = -1

    def _hold_image(
        self, name: str, image: Texture, read: bool = True, write: bool = True, level: int = 0,
        format: int = 0,
    ) -> None:
        self._hold_records(name, (image, read, write, level, format))

    def _hold_records(self, name: str, held: ImageRecord | tuple[ImageRecord, ...]) -> None:
        if self._image_bindings.get(name) == held: return

        self._image_bindings[name] = held
        self._bound_image_generation = -1

    def _hold_counter(self, name: str, buffer: Buffer, offset: int = 0) -> None:
        # `offset` is where the counter's binding starts, which other counters may share
        prev = self._counter_bindings.get(name)
        if prev is not None and prev[0] is buffer and prev[1] == offset: return

        self._counter_bindings[name] = buffer, offset
        self._bound_counter_generation = -1

    def _hold_uniform_block(
        self, name: str, buffer: Buffer, offset: int = 0, size: int = -1,
    ) -> None:
        prev = self._ubo_bindings.get(name)
        block = self._mglo[name]
        index = prev[3] if prev is not None else block.binding
        self._check_block_range(name, buffer, offset, size, block.size)

        current = self._bound_ubo_generation in (-1, UNIFORM_BLOCKS.generation)
        buffer.bind_to_uniform_block(index, offset=offset, size=size)
        self._ubo_bindings[name] = buffer, offset, size, index
        generation = UNIFORM_BLOCKS.bump()
        if current: self._bound_ubo_generation = generation

    def _forget_program(self) -> None:
        # what runs or binds next asks for its declarations, which raises
        self._mglo = Released(f"{self._KIND.lower()} '{self._name}'")
        self._declarations, self._complete = None, False
        NAMES.bump()

    def _error(self, message: str) -> TlangBindingError:
        location = SourceLocation(module=self._name)
        return TlangBindingError(f"{self._KIND} '{self._name}' {message}", location)

    def _prepare(
        self, bindings: Mapping[str, Any], allow_unbound: frozenset[str] | set[str] = NOTHING,
    ) -> None:
        # what comes before it runs
        if self._doubles: bindings = {**self._doubles, **bindings}  # they may have swapped
        if bindings or self._buffer_source is not None: self._bind(bindings)
        try: self._assert_bindings(allow_unbound)
        except (AttributeError, TlangError):
            self._check_released()
            raise

    def _assert_bindings(self, allow_unbound: frozenset[str] | set[str] = NOTHING) -> None:
        # checks that everything it uses is bound, and binds again what others replaced
        if not self._complete: self._check_complete(allow_unbound)
        if self._ssbo_bindings: self._assert_ssbo_bindings()
        if self._texture_bindings: self._assert_texture_bindings()
        if self._image_bindings: self._assert_image_bindings()
        if self._atomic_counters: self._assert_counter_bindings(allow_unbound)
        if self._ubo_bindings: self._assert_ubo_bindings()

    def _assert_ssbo_bindings(self) -> None:
        if self._bound_generation != BUFFERS.generation:
            self._write_ssbos(self._ssbo_bindings.values())
            self._bound_generation = BUFFERS.generation

    def _write_ssbos(self, records: Iterable[SsboRecord]) -> None:
        shadow, slots, wrote = self._shadow, self._shadow.slots, False
        if shadow.gen != BUFFERS.generation: slots.clear()
        try:
            for buffer, offset, size, index in records:
                extent = size if size >= 0 else buffer.size - offset
                held = slots.get(index)
                if held is not None and held[0] is buffer and held[1] == offset \
                        and held[2] == extent and not is_released(buffer): continue
                wrote = True
                # moderngl 5.8 takes these two by keyword only
                buffer.bind_to_storage_buffer(index, offset=offset, size=size)
                slots[index] = buffer, offset, extent
        finally:
            if wrote: shadow.gen = BUFFERS.bump()

    def _assert_texture_bindings(self) -> None:
        if self._bound_texture_generation != TEXTURES.generation:
            shadow, slots, wrote = self._shadow, self._shadow.textures, False
            if shadow.tex_gen != TEXTURES.generation: slots.clear()
            units = self._texture_units
            try:
                for name, texture in self._texture_bindings.items():
                    u = units[name]
                    if isinstance(u, tuple):
                        for tex, unit in zip(texture, u, strict=True):
                            if slots.get(unit) is tex and tex.mglo.__class__ is not InvalidObject:
                                continue
                            wrote = True
                            tex.use(unit)
                            slots[unit] = tex
                    else:
                        if slots.get(u) is texture \
                                and texture.mglo.__class__ is not InvalidObject: continue
                        wrote = True
                        texture.use(u)
                        slots[u] = texture
            finally:
                if wrote: shadow.tex_gen = TEXTURES.bump()
            self._bound_texture_generation = TEXTURES.generation

    def _assert_image_bindings(self) -> None:
        if self._bound_image_generation != IMAGES.generation:
            shadow, slots, wrote = self._shadow, self._shadow.images, False
            if shadow.img_gen != IMAGES.generation: slots.clear()
            units = self._image_units
            try:
                for name, records in self._image_bindings.items():
                    of_name = units[name]
                    if not isinstance(of_name, tuple): of_name, records = (of_name,), (records,)
                    for unit, rec in zip(of_name, records):
                        held = slots.get(unit)
                        if held is not None and held[0] is rec[0] and held[1:] == rec[1:] \
                                and not is_released(rec[0]): continue
                        wrote = True
                        image, read, write, level, fmt = rec
                        image.bind_to_image(unit, read=read, write=write, level=level, format=fmt)
                        slots[unit] = rec
            finally:
                if wrote: shadow.img_gen = IMAGES.bump()
            self._bound_image_generation = IMAGES.generation

    def _write_image(self, name: str) -> None:
        image, read, write, level, format = self._image_bindings[name]
        unit = self._image_units[name]
        image.bind_to_image(unit, read=read, write=write, level=level, format=format)

    def _assert_counter_bindings(self, allow_unbound: frozenset[str] | set[str] = NOTHING) -> None:
        if len(self._counter_bindings) < len(self._atomic_counters):
            self._check_counters(allow_unbound)
        if self._bound_counter_generation == COUNTERS.generation: return

        writes: dict[int, tuple[Buffer, int]] = {}
        for name, (buffer, offset) in self._counter_bindings.items():
            binding = self._atomic_counters[name][0]
            held = writes.setdefault(binding, (buffer, offset))
            if held[0] is not buffer or held[1] != offset:
                raise self._error(
                    f'has atomic counters sharing binding {binding} that were bound to different '
                    f'buffers/offsets -- bind every counter that shares one binding to the same '
                    f'buffer and the same range offset')
        if writes: COUNTERS.bump()
        for binding, place in writes.items(): self._write_counter(binding, *place)
        self._bound_counter_generation = COUNTERS.generation

    def _check_counters(self, allow_unbound: frozenset[str] | set[str]) -> None:
        # a counter may be bound just once, outside tlang, so this asks GL
        bound = (ctypes.c_int * 1)()
        given = {self._atomic_counters[name][0] for name in self._counter_bindings}
        for name in sorted(self._atomic_counters.keys() - self._counter_bindings.keys()):
            binding = self._atomic_counters[name][0]
            if name in allow_unbound or binding in given: continue
            gl_raw.call(glGetIntegeri_v, GL_ATOMIC_COUNTER_BUFFER_BINDING, binding, bound)
            if bound[0]: continue
            raise self._error(
                f"{self._RAN} with atomic counter '{name}' unbound: nothing is bound at "
                f"atomic-counter binding {binding} (bind it with bind({name}=...)"
                f"{self._OPT_OUT})")

    def _write_counter(self, binding: int, buffer: Buffer, offset: int) -> None:
        gl_raw.call(glBindBufferRange, GL_ATOMIC_COUNTER_BUFFER, binding, buffer.glo, offset,
                    self._counter_bytes[binding])

    def _assert_ubo_bindings(self) -> None:
        if self._bound_ubo_generation == UNIFORM_BLOCKS.generation: return

        generation = UNIFORM_BLOCKS.bump()
        for buffer, offset, size, index in self._ubo_bindings.values():
            buffer.bind_to_uniform_block(index, offset=offset, size=size)
        self._bound_ubo_generation = generation

    def _needs_value(self, uniform: str) -> bool:
        # not `light` in `uniform Light light = ...`, whose members are `light.colour` and so on
        return re.split(r'[.[]', uniform)[0] not in self._defaults

    def _check_complete(self, allow_unbound: frozenset[str] | set[str]) -> None:
        # counters are left to `_check_counters`
        missing = []
        for name, (kind, _) in self.resource_declarations.items():
            if kind == COUNTER or (kind == UNIFORM and not self._needs_value(name)): continue
            bound = {BUFFER: self._ssbo_bindings, SAMPLER: self._texture_bindings,
                     TARGET: self._texture_bindings, IMAGE: self._image_bindings,
                     UNIFORM_BLOCK: self._ubo_bindings, UNIFORM: self._uniform_cache}[kind]
            if name not in bound: missing.append(name)
        self._complete = not missing

        missing = sorted(n for n in missing if n not in allow_unbound)
        if not missing: return
        near = difflib.get_close_matches(missing[0], self._buffer_source or (), n=1)
        hint = f". Its buffer source has '{near[0]}'" if near else ''
        raise self._error(f"{self._RAN} with nothing bound for: {', '.join(missing)} "
                          f"(bind them first{self._OPT_OUT}){hint}")

    def _check_counts(self, buffer: Any, offset: int, count: int) -> None:
        # GL would ignore counts that aren't there
        if not fits_declared((BUFFER, ''), buffer):
            raise self._error(f"takes a buffer of counts, not {buffer!r:.60}")
        if offset % 4 == 0 and 0 <= offset <= buffer.size - 4 * count: return
        raise self._error(f"takes {count} counts at a multiple of 4 bytes, and a buffer of "
                          f"{buffer.size} has none at {offset}")

    def _check_released(self) -> None:
        for name, value in (self._ssbo_bindings | self._texture_bindings | self._image_bindings
                            | self._counter_bindings | self._ubo_bindings).items():
            parts = value if isinstance(value, tuple) else (value,)
            if not any(is_released(p[0] if isinstance(p, tuple) else p) for p in parts): continue
            raise self._error(f"{self._RAN} with '{name}', which was released: bind another")
