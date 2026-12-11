# -------------------------------------------------------------
# @file          artifact.py
# @description   Artifact: a linked program and what is bound to it by name. Kernel and Pipeline
#                are the two kinds.
# @license       MIT
# -------------------------------------------------------------

import ctypes
import difflib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from moderngl import (
    Buffer, ComputeShader, Context, Program, StorageBlock, Texture, Uniform, UniformBlock,
)
from OpenGL.GL import (
    GL_ATOMIC_COUNTER_BUFFER, GL_ATOMIC_COUNTER_BUFFER_BINDING, glBindBufferRange, glGetIntegeri_v,
)

from tlang.errors import SourceLocation, TlangBindingError
from tlang.runtime import gl_raw
from tlang.runtime.binding_shadow import (
    BUFFERS, COUNTERS, IMAGES, TEXTURES, UNIFORM_BLOCKS, death_epoch, is_released, shadow_for,
)
from tlang.runtime.buffer_pool import TempHandle
from tlang.runtime.printf_log import BUFFER_HANDLE as PRINTF_BUFFER_HANDLE
from tlang.runtime.resource_kinds import (
    BUFFER, IMAGE, SAMPLER, UNIFORM, Declaration, declarations, fits, fits_declared,
    mismatch_error, route, use_texture,
)

IMAGE_DEFAULTS = (True, True, 0, 0)  # read, write, level, format
COUNTER_BYTES = 4
NOTHING: frozenset[str] = frozenset()
_NOT_SET = object()
_SCALARS = frozenset({int, float, bool})

# moves when a kernel sets a uniform, so a Graph checks its own
uniform_writes = [0]


SsboRecord = tuple[Buffer, int, int, int, Buffer]  # ends with its index, and GL's own buffer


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
    images: dict[str, BoundImage]
    counters: dict[str, BoundCounter]
    uniform_blocks: dict[str, BoundBuffer]
    uniforms: dict[str, Any]


def values_equal(a: Any, b: Any) -> bool:
    # comparing numpy arrays gives an array, which has no truth value
    try: return bool(a == b)
    except (ValueError, TypeError): return False


def _is_immutable(value: Any) -> bool:
    if type(value) is not tuple:
        return type(value) in _SCALARS or isinstance(value, np.generic)
    try: hash(value)  # fails if it holds a list
    except TypeError: return False
    return True


class Artifact:
    """A linked program and what is bound to it by name."""
    __slots__ = (
        '_ctx', '_name', '_mglo', '_buffer_source', '_bindings', '_texture_units', '_image_units',
        '_atomic_counters', '_uniform_cache', '_binding_cache', '_ssbo_bindings',
        '_texture_bindings', '_image_bindings', '_counter_bindings', '_ubo_bindings',
        '_bound_generation', '_bound_texture_generation', '_bound_image_generation',
        '_bound_counter_generation', '_bound_ubo_generation', '_shadow', '_ssbo_recorded',
        '_mortal', '_death_seen', '_mortal_opaque', '_declarations', '_routed', '_plan',
    )

    # for error messages
    _KIND = 'Artifact'
    _RAN = 'run'
    _RUNNING = 'running'
    _OPT_OUT = ''

    # whether binding writes to GL at once
    _IMMEDIATE = False

    def __init__(
        self, ctx: Context, name: str, program: ComputeShader | Program,
        bindings: Mapping[str, int] | None = None,
        texture_units: Mapping[str, int | tuple[int, ...]] | None = None,
        image_units: Mapping[str, int] | None = None,
        atomic_counters: Mapping[str, tuple[int, int]] | None = None,
    ) -> None:
        self._ctx = ctx
        self._name = name
        self._mglo = program
        self._buffer_source: Mapping[str, Buffer] | None = None

        # what the program uses, and where tlang put it
        self._bindings = dict(bindings or {})
        self._texture_units = dict(texture_units or {})
        self._image_units = dict(image_units or {})
        self._atomic_counters = dict(atomic_counters or {})

        # what is bound. `bound` is the public view of it
        self._ssbo_bindings: dict[str, SsboRecord] = {}
        self._texture_bindings: dict[str, Texture | Sequence[Texture]] = {}
        self._image_bindings: dict[str, tuple[Texture, bool, bool, int, int]] = {}
        self._counter_bindings: dict[str, tuple[Buffer, int]] = {}
        self._ubo_bindings: dict[str, tuple[Buffer, int, int, int]] = {}  # ends with its index
        self._uniform_cache: dict[str, Any] = {}
        self._ssbo_recorded = 0  # how many of `_bindings` are in `_ssbo_bindings`

        # each table's generation when this last bound its resources there
        self._bound_generation = -1
        self._bound_texture_generation = -1
        self._bound_image_generation = -1
        self._bound_counter_generation = -1
        self._bound_ubo_generation = -1
        self._shadow = shadow_for(ctx)

        # bound resources that can be freed under it: temp buffers, and others by (table, name)
        self._mortal: dict[str, TempHandle] = {}
        self._mortal_opaque: dict[tuple[str, str], Any] = {}
        self._death_seen = -1

        # found on first use
        self._binding_cache: dict[str, int] = {}
        self._declarations: dict[str, Declaration] | None = None
        self._routed: frozenset[str] = NOTHING  # every declared name but the buffers'
        self._plan: dict[str, tuple[str, Uniform | None]] = {}  # each one's kind and uniform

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
    def image_units(self) -> Mapping[str, int]: return self._image_units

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
                self._atomic_counters,
            )
            self._routed = frozenset(declared.keys() - self._bindings.keys())
            self._plan = {
                name: (kind, self._mglo[name] if kind == UNIFORM else None)
                for name in self._routed for kind in (declared[name][0],)
            }
        return self._declarations

    @property
    def bound(self) -> Bound:
        """A copy of what is bound to it."""
        return Bound(
            {name: BoundBuffer(*r[:3]) for name, r in self._ssbo_bindings.items()},
            dict(self._texture_bindings),
            {name: BoundImage(*r) for name, r in self._image_bindings.items()},
            {name: BoundCounter(*r) for name, r in self._counter_bindings.items()},
            {name: BoundBuffer(*r[:3]) for name, r in self._ubo_bindings.items()},
            dict(self._uniform_cache),
        )

    @property
    def buffer_source(self) -> Mapping[str, Buffer] | None:
        """Where `bind()` looks for buffers it wasn't given, such as a `BufferPool`."""
        return self._buffer_source

    @buffer_source.setter
    def buffer_source(self, value: Mapping[str, Buffer] | None) -> None:
        self._buffer_source = value

    def __getitem__(self, uniform: str) -> Any: return self._mglo[uniform]

    def __setitem__(self, uniform: str, value: Any) -> None: self.set_uniform(uniform, value)

    def __contains__(self, value: str) -> bool: return value in self._mglo

    def bind(self, **explicit: Any) -> None:
        """Binds buffers, textures, images, counters and uniforms by name.

        Names it doesn't use are ignored. A buffer that isn't given comes from `buffer_source`, or
        else stays as it was.
        """
        self._bind(explicit)

    def _bind(self, given: Mapping[str, Any]) -> None:
        # bind() without copying a dict that many kernels share
        decls, ssbos, source = self.resource_declarations, self._ssbo_bindings, self._buffer_source
        deferred = not self._IMMEDIATE

        buffers: list[tuple[str, Any]] = []
        for name in self._bindings:
            origin = ''
            if name in given: value = given[name]
            elif name == PRINTF_BUFFER_HANDLE: continue  # bound when it was built
            elif source is not None and name in source:
                value, origin = source[name], ' from the bound buffer source'
            elif name in ssbos: continue
            else: raise self._no_buffer(name)

            prev = ssbos.get(name)
            if deferred and prev is not None and prev[0] is value and prev[1] == 0 \
                    and prev[2] == -1: continue
            if not fits(BUFFER, value):
                raise mismatch_error(self._KIND, self._name, name, decls[name], value, origin)
            buffers.append((name, value))

        # walks the shorter of the two
        routed = self._routed
        if len(given) <= len(routed): names = routed.intersection(given)
        else: names = [name for name in routed if name in given]

        changed: list[tuple[str, str, Uniform | None, Any]] = []
        for name in names:
            value = given[name]
            kind, uniform = self._plan[name]
            if kind == UNIFORM:
                if type(value) in _SCALARS: same = self._uniform_cache.get(name, _NOT_SET) == value
                else: same = self._is_set(name, value)
            elif kind == SAMPLER: same = deferred and self._texture_bindings.get(name) is value
            elif kind == IMAGE:
                image = self._image_bindings.get(name)
                same = (deferred and image is not None and image[0] is value
                        and image[1:] == IMAGE_DEFAULTS)
            else: same = False
            if same: continue
            if not fits_declared(decls[name], value):
                raise mismatch_error(self._KIND, self._name, name, decls[name], value)
            changed.append((name, kind, uniform, value))

        # every value fits, so none is left half bound
        for name, value in buffers:
            if isinstance(value, tuple): self.bind_ssbo(name, *value)
            else: self.bind_ssbo(name, value)
        for name, kind, uniform, value in changed:
            if uniform is not None: self._write_uniform(name, uniform, value)
            else: route(self, name, kind, value)

    def _no_buffer(self, name: str) -> TlangBindingError:
        needs = f"requires buffer '{name}' but it was not"
        if self._buffer_source is None: return self._error(f'{needs} in the provided buffers')
        near = difflib.get_close_matches(name, sorted(self._buffer_source), n=1)
        hint = f" Did you mean '{near[0]}'?" if near else ''
        return self._error(f'{needs} found in the bound buffer source.{hint}')

    def set_uniform(self, uniform: str, value: Any) -> None:
        if self._is_set(uniform, value): return
        member = self._mglo.get(uniform, None)
        if not isinstance(member, Uniform): raise self._unknown(uniform, 'a uniform')
        self._write_uniform(uniform, member, value)

    def set_uniforms(self, **uniforms: Any) -> None:
        for name, value in uniforms.items(): self.set_uniform(name, value)

    def _is_set(self, name: str, value: Any) -> bool:
        # a list changed in place would equal itself and never be sent again
        prev = self._uniform_cache.get(name, _NOT_SET)
        return prev is not _NOT_SET and _is_immutable(value) and values_equal(prev, value)

    def _write_uniform(self, name: str, uniform: Uniform, value: Any) -> None:
        uniform.value = value  # goes first, as it raises on a value that doesn't fit
        self._uniform_cache[name] = value
        uniform_writes[0] += 1

    def bind_ssbo(self, buffer_name: str, buffer: Buffer, offset: int = 0, size: int = -1) -> None:
        """Binds a buffer. A `size` of -1 means the rest of it."""
        index = self._resolve_ssbo_binding(buffer_name)
        prev = self._ssbo_bindings.get(buffer_name)
        if prev is not None and prev[0] is buffer and prev[1] == offset and prev[2] == size: return

        raw = buffer
        if type(buffer) is TempHandle:
            raw = buffer._buffer
            self._mortal[buffer_name] = buffer
            self._death_seen = -1
        else: self._mortal.pop(buffer_name, None)

        if prev is None and buffer_name in self._bindings: self._ssbo_recorded += 1
        self._ssbo_bindings[buffer_name] = buffer, offset, size, index, raw
        self._bound_generation = -1

    def bind_ssbos(self, **buffers: Buffer | tuple[Buffer, int, int]) -> None:
        for name, value in buffers.items():
            if isinstance(value, tuple): self.bind_ssbo(name, *value)
            else: self.bind_ssbo(name, value)

    def bind_texture(self, name: str, texture: Texture | Sequence[Texture]) -> None:
        """Binds a texture to a sampler, or a sequence of them to a sampler array."""
        self._resolve_texture_unit(name)
        if self._texture_bindings.get(name) is texture: return

        # the caller can change a list later
        self._texture_bindings[name] = tuple(texture) if isinstance(texture, list) else texture
        self._note_mortal('texture', name, texture)
        self._bound_texture_generation = -1

    def bind_textures(self, **textures: Texture | Sequence[Texture]) -> None:
        for name, texture in textures.items(): self.bind_texture(name, texture)

    def bind_image(
        self, name: str, image: Texture, read: bool = True, write: bool = True, level: int = 0,
        format: int = 0,
    ) -> None:
        """Binds one level of a texture to an image uniform."""
        self._resolve_image_unit(name)
        record = image, read, write, level, format
        prev = self._image_bindings.get(name)
        if prev is not None and prev[0] is image and prev[1:] == record[1:]: return

        self._image_bindings[name] = record
        self._note_mortal('image', name, image)
        self._bound_image_generation = -1

    def bind_images(self, **images: Texture | tuple[Texture, bool, bool, int, int]) -> None:
        for name, value in images.items():
            if isinstance(value, tuple): self.bind_image(name, *value)
            else: self.bind_image(name, value)

    def bind_counter(self, name: str, buffer: Buffer, offset: int = 0) -> None:
        """Binds a buffer to an atomic counter.

        `offset` is where the counter's binding starts. Counters that share a binding need the same
        buffer and offset.
        """
        self._resolve_counter_binding(name)
        prev = self._counter_bindings.get(name)
        if prev is not None and prev[0] is buffer and prev[1] == offset: return

        self._counter_bindings[name] = buffer, offset
        self._note_mortal('counter', name, buffer)
        self._bound_counter_generation = -1

    def bind_counters(self, **counters: Buffer | tuple[Buffer, int]) -> None:
        for name, value in counters.items():
            if isinstance(value, tuple): self.bind_counter(name, *value)
            else: self.bind_counter(name, value)

    def bind_ubo(self, block_name: str, buffer: Buffer, offset: int = 0, size: int = -1) -> None:
        """Binds a buffer to a uniform block."""
        prev = self._ubo_bindings.get(block_name)
        index = prev[3] if prev is not None else self._resolve_ubo_binding(block_name)

        current = self._bound_ubo_generation in (-1, UNIFORM_BLOCKS.generation)
        buffer.bind_to_uniform_block(index, offset=offset, size=size)
        self._ubo_bindings[block_name] = buffer, offset, size, index
        self._note_mortal('uniform block', block_name, buffer)
        generation = UNIFORM_BLOCKS.bump()
        if current: self._bound_ubo_generation = generation

    def bind_ubos(self, **buffers: Buffer | tuple[Buffer, int, int]) -> None:
        for name, value in buffers.items():
            if isinstance(value, tuple): self.bind_ubo(name, *value)
            else: self.bind_ubo(name, value)

    def _resolve_ssbo_binding(self, buffer_name: str) -> int:
        if (index := self._bindings.get(buffer_name)) is not None: return index
        if (index := self._binding_cache.get(buffer_name)) is not None: return index

        # a block that tlang didn't place
        block = self._mglo.get(buffer_name, None)
        if not isinstance(block, StorageBlock):
            raise self._unknown(buffer_name, 'a valid buffer block (Missing binding)')
        self._binding_cache[buffer_name] = block.binding
        return block.binding

    def _resolve_ubo_binding(self, block_name: str) -> int:
        block = self._mglo.get(block_name, None)
        if not isinstance(block, UniformBlock):
            raise self._unknown(block_name, 'a valid uniform block (Missing binding)')
        return block.binding

    def _resolve_texture_unit(self, name: str) -> int | tuple[int, ...]:
        if (unit := self._texture_units.get(name)) is not None: return unit
        raise self._unknown(name, 'a declared texture (sampler) uniform')

    def _resolve_image_unit(self, name: str) -> int:
        if (unit := self._image_units.get(name)) is not None: return unit
        raise self._unknown(name, 'a declared image uniform')

    def _resolve_counter_binding(self, name: str) -> tuple[int, int]:
        if (place := self._atomic_counters.get(name)) is not None: return place
        raise self._unknown(name, 'a declared atomic counter uniform')

    def _unknown(self, name: str, what: str) -> TlangBindingError:
        return TlangBindingError(f"'{name}' is not {what}", SourceLocation(module=self._name))

    def _error(self, message: str) -> TlangBindingError:
        location = SourceLocation(module=self._name)
        return TlangBindingError(f"{self._KIND} '{self._name}' {message}", location)

    def _assert_bindings(self, allow_unbound: frozenset[str] | set[str] = NOTHING) -> None:
        # checks that everything it uses is bound, and binds again what others replaced
        self._assert_ssbo_bindings(allow_unbound)
        if self._texture_units: self._assert_texture_bindings(allow_unbound)
        if self._image_units: self._assert_image_bindings(allow_unbound)
        if self._atomic_counters: self._assert_counter_bindings(allow_unbound)
        if self._ubo_bindings: self._assert_ubo_bindings()

    def _assert_ssbo_bindings(self, allow_unbound: frozenset[str] | set[str] = NOTHING) -> None:
        if self._ssbo_recorded < len(self._bindings):
            self._check_bound('buffer', self._bindings, self._ssbo_bindings, allow_unbound)

        if self._mortal and self._death_seen != death_epoch[0]:
            for name, handle in self._mortal.items():
                if not handle._alive: raise self._freed('buffer', name)
            self._death_seen = death_epoch[0]

        if self._bound_generation != BUFFERS.generation:
            self._write_ssbos(self._ssbo_bindings.values())
            self._bound_generation = BUFFERS.generation

    def _write_ssbos(self, records: Iterable[SsboRecord]) -> None:
        shadow, slots, wrote = self._shadow, self._shadow.slots, False
        if shadow.gen != BUFFERS.generation: slots.clear()
        try:
            for buffer, offset, size, index, raw in records:
                extent = size if size >= 0 else raw.size - offset
                held = slots.get(index)
                if held is not None and held[0] is raw and held[1] == offset \
                        and held[2] == extent and not is_released(raw): continue
                wrote = True
                # moderngl 5.8 takes these two by keyword only
                buffer.bind_to_storage_buffer(index, offset=offset, size=size)
                slots[index] = raw, offset, extent
        finally:
            if wrote: shadow.gen = BUFFERS.bump()

    def _assert_texture_bindings(self, allow_unbound: frozenset[str] | set[str] = NOTHING) -> None:
        if len(self._texture_bindings) < len(self._texture_units):
            self._check_bound('texture', self._texture_units, self._texture_bindings, allow_unbound)
        if self._mortal_opaque: self._check_alive('texture')

        if self._bound_texture_generation != TEXTURES.generation:
            # bumps first, in case binding fails halfway
            if self._texture_bindings: TEXTURES.bump()
            for name, texture in self._texture_bindings.items():
                use_texture(texture, self._texture_units[name])
            self._bound_texture_generation = TEXTURES.generation

    def _assert_image_bindings(self, allow_unbound: frozenset[str] | set[str] = NOTHING) -> None:
        if len(self._image_bindings) < len(self._image_units):
            self._check_bound('image', self._image_units, self._image_bindings, allow_unbound)
        if self._mortal_opaque: self._check_alive('image')

        if self._bound_image_generation != IMAGES.generation:
            if self._image_bindings: IMAGES.bump()
            for name in self._image_bindings: self._write_image(name)
            self._bound_image_generation = IMAGES.generation

    def _write_image(self, name: str) -> None:
        image, read, write, level, format = self._image_bindings[name]
        unit = self._image_units[name]
        image.bind_to_image(unit, read=read, write=write, level=level, format=format)

    def _assert_counter_bindings(self, allow_unbound: frozenset[str] | set[str] = NOTHING) -> None:
        if self._mortal_opaque: self._check_alive('counter')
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
        for name in sorted(self._atomic_counters.keys() - self._counter_bindings.keys()):
            if name in allow_unbound: continue
            binding = self._atomic_counters[name][0]
            gl_raw.call(glGetIntegeri_v, GL_ATOMIC_COUNTER_BUFFER_BINDING, binding, bound)
            if bound[0]: continue
            raise self._error(
                f"{self._RAN} with atomic counter '{name}' unbound: nothing is bound at "
                f"atomic-counter binding {binding} (bind it with bind_counter('{name}', ...)"
                f"{self._OPT_OUT})")

    def _write_counter(self, binding: int, buffer: Buffer, offset: int) -> None:
        # covers every counter that shares the binding
        ends = (o + COUNTER_BYTES for b, o in self._atomic_counters.values() if b == binding)
        gl_raw.call(glBindBufferRange, GL_ATOMIC_COUNTER_BUFFER, binding, buffer.glo, offset,
                    max(ends))

    def _assert_ubo_bindings(self) -> None:
        if self._mortal_opaque: self._check_alive('uniform block')
        if self._bound_ubo_generation == UNIFORM_BLOCKS.generation: return

        generation = UNIFORM_BLOCKS.bump()
        for buffer, offset, size, index in self._ubo_bindings.values():
            buffer.bind_to_uniform_block(index, offset=offset, size=size)
        self._bound_ubo_generation = generation

    def _check_bound(
        self, what: str, needed: Iterable[str], bound: Mapping[str, Any],
        allow_unbound: frozenset[str] | set[str],
    ) -> None:
        missing = sorted(n for n in needed if n not in bound and n not in allow_unbound)
        if missing:
            raise self._error(f"{self._RAN} with required {what}(s) never bound: "
                              f"{', '.join(missing)} (bind them first{self._OPT_OUT})")

    def _note_mortal(self, table: str, name: str, resource: Any) -> None:
        # a resource with an `alive` can be freed while it is bound
        if hasattr(resource, 'alive'): self._mortal_opaque[table, name] = resource
        else: self._mortal_opaque.pop((table, name), None)

    def _check_alive(self, table: str) -> None:
        for (its_table, name), resource in self._mortal_opaque.items():
            if its_table == table and not resource.alive: raise self._freed(table, name)

    def _freed(self, what: str, name: str) -> TlangBindingError:
        return TlangBindingError(
            f"{self._KIND} '{self._name}': {what} bound to '{name}' has been freed -- bind it "
            f"again before {self._RUNNING}", SourceLocation(module=self._name))
