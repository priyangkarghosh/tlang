# -------------------------------------------------------------
# @file          binding_registry.py
# @author        Priyangkar Ghosh
# @created       2025-07-13
# @description   Gives each block, sampler, image and atomic counter of an artifact its binding.
# @license       MIT
# -------------------------------------------------------------

import ctypes
import itertools
import logging
import weakref
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from typing import Any

import regex as re
from moderngl import ComputeShader, Context, Program, StorageBlock, Uniform, UniformBlock
from OpenGL.GL import (
    GL_ACTIVE_RESOURCES, GL_ATOMIC_COUNTER_BUFFER, GL_BUFFER_BINDING,
    glGetProgramInterfaceiv, glGetProgramResourceiv, glProgramUniform1iv,
)

from tlang.compiler.declarations import (
    ATOMIC_COUNTER_PATTERN, BINDING_PATTERN, BLOCK_PATTERN, OFFSET_PATTERN, OPAQUE_PATTERN,
    OPAQUE_PREFIX_PATTERN, normalize_declarations,
)
from tlang.compiler.glsl_scan import mask
from tlang.errors import SourceLocation, TlangBindingError
from tlang.runtime import gl_raw
from tlang.shader_stages import ShaderStage

logger = logging.getLogger(__name__)

type Sources = dict[ShaderStage, str]


@dataclass(frozen=True)
class Bindings:
    """The bindings and units of an artifact, by the names in its GLSL.

    An atomic counter has a binding and an offset.
    """
    buffers: dict[str, int]
    uniform_blocks: dict[str, int]
    textures: dict[str, int | tuple[int, ...]]
    images: dict[str, int]
    counters: dict[str, tuple[int, int]]


@dataclass(frozen=True, slots=True)
class _Kind:
    noun: str            # what errors call one
    pool: str            # the GL limit on the bindings there are
    per_stage: str = ''  # the one on how many a stage has, after GL_MAX_COMPUTE_ and the like
    slot: str = 'binding'
    ceiling: str = 'binding-index ceiling'


_KINDS = {
    'buffer': _Kind('SSBO', 'GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS', 'SHADER_STORAGE_BLOCKS'),
    'uniform': _Kind('uniform', 'GL_MAX_UNIFORM_BUFFER_BINDINGS', 'UNIFORM_BLOCKS'),
    'texture': _Kind('sampler', 'GL_MAX_TEXTURE_IMAGE_UNITS', slot='unit', ceiling='unit ceiling'),
    'image': _Kind('image', 'GL_MAX_IMAGE_UNITS', slot='unit', ceiling='unit ceiling'),
    'counter': _Kind(
        'atomic counter', 'GL_MAX_ATOMIC_COUNTER_BUFFER_BINDINGS', 'ATOMIC_COUNTER_BUFFERS'),
}

_GL_STAGE = {
    ShaderStage.COMP: 'COMPUTE', ShaderStage.VERT: 'VERTEX', ShaderStage.FRAG: 'FRAGMENT',
    ShaderStage.GEOM: 'GEOMETRY', ShaderStage.TESC: 'TESS_CONTROL',
    ShaderStage.TESE: 'TESS_EVALUATION',
}

# a limit that GL doesn't give
_FALLBACK = 8

# None where GL doesn't say
_limits: weakref.WeakKeyDictionary[Any, dict[str, int | None]] = weakref.WeakKeyDictionary()
_warned: weakref.WeakKeyDictionary[Any, set[str]] = weakref.WeakKeyDictionary()


def context_limit(ctx: Any, key: str) -> int | None:
    """A limit of the context, or None if neither moderngl nor GL says."""
    if (value := ctx.info.get(key)) is not None: return int(value)
    if not isinstance(ctx, Context): return None

    # ctx.info lacks some, such as GL_MAX_IMAGE_UNITS
    cache = _of_context(_limits, ctx, dict)
    if key not in cache: cache[key] = gl_raw.get_integer(key)
    return cache[key]


def _of_context(table: weakref.WeakKeyDictionary, ctx: Any, make: type) -> Any:
    try:
        return table.setdefault(ctx, make())
    except TypeError:  # no weakref
        return make()


def _limit(ctx: Context, key: str) -> tuple[int, str]:
    """A limit of the context, and what says so."""
    if (value := context_limit(ctx, key)) is not None: return value, key

    warned = _of_context(_warned, ctx, set)
    if key not in warned:
        warned.add(key)
        logger.warning(
            '%s not reported by this driver/context -- falling back to %d.', key, _FALLBACK)
    return _FALLBACK, f'{key} (not reported, using fallback)'


def _stage_key(stage: ShaderStage, kind: _Kind) -> str:
    return f'GL_MAX_{_GL_STAGE[stage]}_{kind.per_stage}'


def context_limits(ctx: Context) -> dict[str, Any]:
    """All of the context that a build reads, for the cache's key."""
    keys = {kind.pool for kind in _KINDS.values()}
    keys |= {_stage_key(s, kind) for s in _GL_STAGE for kind in _KINDS.values() if kind.per_stage}

    out = {key: ctx.info.get(key) for key in ('GL_VENDOR', 'GL_RENDERER', 'GL_VERSION')}
    out |= {key: context_limit(ctx, key) for key in keys}
    return dict(sorted(out.items()))


def rank_buffers(modules: Iterable[str]) -> dict[str, int]:
    """The buffers of some modules, from the one most of them declare to the one fewest do.

    All artifacts share it, so that a buffer has the same binding in each.
    """
    usage: Counter[str] = Counter()
    for text in modules:
        usage.update({name for name, _ in _declared('buffer', mask(normalize_declarations(text)))})
    ordered = sorted(usage, key=lambda name: (-usage[name], name))
    return {name: rank for rank, name in enumerate(ordered)}


def _declared(kind: str, masked: str) -> Iterator[tuple[str, str]]:
    """The name of each declaration of a kind, and the arguments of its layout."""
    if pattern := BLOCK_PATTERN.get(kind):
        for m in pattern.finditer(masked): yield m[3], m[1]
        return

    pattern, name = (ATOMIC_COUNTER_PATTERN, 1) if kind == 'counter' else (OPAQUE_PATTERN[kind], 2)
    for m in pattern.finditer(masked):
        prefix = OPAQUE_PREFIX_PATTERN.search(masked, 0, m.start())
        yield m[name], prefix[1] if prefix else ''


def _allocate(
    ctx: Context, artifact: str, kind: str, masked: Sources, ranks: dict[str, int],
) -> dict[str, Any]:
    """The binding of everything of one kind that an artifact declares."""
    spec, loc = _KINDS[kind], SourceLocation(artifact)
    noun = f'{spec.noun} block' if kind in BLOCK_PATTERN else spec.noun
    count, source = _limit(ctx, spec.pool)
    declared = {stage: list(_declared(kind, text)) for stage, text in masked.items()}

    # `binding = N` gives these theirs
    bound: dict[str, Any] = {}
    for name, layout in itertools.chain.from_iterable(declared.values()):
        if not (m := BINDING_PATTERN.search(layout)): continue
        slot = binding = int(m[1])
        if binding >= count:
            raise TlangBindingError(
                f"Artifact '{artifact}': binding {binding} on {noun} '{name}' exceeds the "
                f"driver's {spec.ceiling} ({count}, from {source})", loc,
            )
        if kind == 'counter':
            offset = OFFSET_PATTERN.search(layout)
            slot = (binding, int(offset[1]) if offset else 0)
        if (first := bound.setdefault(name, slot)) != slot:
            raise TlangBindingError(
                f"Artifact '{artifact}': {noun} '{name}' has conflicting explicit bindings "
                f"({first} vs {slot}) across its stages", loc,
            )

    # GL lets two share a binding, and reads the wrong one
    owners: dict[Any, str] = {}
    for name, slot in bound.items():
        if (owner := owners.setdefault(slot, name)) == name: continue
        place = f'binding={slot[0]}, offset={slot[1]}' if kind == 'counter' else \
            f'unit {slot}' if spec.slot == 'unit' else slot
        raise TlangBindingError(
            f"Artifact '{artifact}': {noun}s '{owner}' and '{name}' are both explicitly bound "
            f"to {place}", loc,
        )

    taken = {slot[0] if kind == 'counter' else slot for slot in bound.values()}
    names = {name for found in declared.values() for name, _ in found}
    rest = sorted(names - bound.keys(), key=lambda name: (ranks.get(name, len(ranks)), name))

    # one binding in every artifact, so that kernels rarely rebind; the rarest share the top
    if kind == 'buffer':
        for name in rest:
            if (rank := ranks.get(name)) is None: continue
            slot = rank if rank < count else count - 1 - (rank - count) % count
            if slot in taken: continue
            bound[name] = slot
            taken.add(slot)
        rest = [name for name in rest if name not in bound]

    free = (slot for slot in itertools.count() if slot not in taken)
    for i, name in enumerate(rest):
        # one binding holds many counters
        if kind == 'counter' and i:
            bound[name] = (bound[rest[0]][0], 4 * i)
            continue

        if (slot := next(free)) >= count:
            raise TlangBindingError(
                f"Artifact '{artifact}': out of {spec.noun} {spec.slot}s while assigning "
                f"'{name}' ({spec.ceiling} {count}, from {source})", loc,
            )
        bound[name] = (slot, 0) if kind == 'counter' else slot

    for stage, found in declared.items():
        if not found or not spec.per_stage: continue
        limit, source = _limit(ctx, _stage_key(stage, spec))
        used = sorted({bound[name][0] if kind == 'counter' else name for name, _ in found})
        if len(used) > limit:
            what = f'{noun} buffer binding(s)' if kind == 'counter' else f'{noun}s'
            raise TlangBindingError(
                f"Artifact '{artifact}': {stage.value} stage references {len(used)} {what} "
                f"{used} but the driver allows only {limit} ({source})", loc,
            )

    return bound


def _bind_blocks(src: str, kind: str, bound: dict[str, int]) -> str:
    """`src` with its blocks' bindings filled in."""
    def fill(m: re.Match) -> str:
        layout, qualifiers, name = m.groups()
        # it's in a comment
        if name not in bound or BINDING_PATTERN.search(layout): return m[0]
        layout = f'binding = {bound[name]}, {layout}'.strip().strip(',')
        newlines = '\n' * (m[0].count('\n') - qualifiers.count('\n'))
        return f'layout({layout}) {qualifiers}{kind} {name} {{{newlines}'

    return BLOCK_PATTERN[kind].sub(fill, src)


def _bind_counters(src: str, bound: dict[str, tuple[int, int]]) -> str:
    """`src` with its counters' bindings filled in, as the driver rejects one that has none."""
    out, cursor = [], 0
    for m in ATOMIC_COUNTER_PATTERN.finditer(src) if bound else ():
        if m[1] not in bound: continue  # it's in a comment
        prefix = OPAQUE_PREFIX_PATTERN.search(src, 0, m.start())
        if prefix and BINDING_PATTERN.search(prefix[1]): continue

        binding, offset = bound[m[1]]
        layout = f'binding = {binding}, offset = {offset}'
        if prefix:
            layout = f'{layout}, {prefix[1]}'.strip().strip(',')
            out += src[cursor:prefix.start()], f'layout({layout})'
            cursor = prefix.end()
        else:
            out += src[cursor:m.start()], f'layout({layout}) '
            cursor = m.start()

    out.append(src[cursor:])
    return ''.join(out)


def allocate(
    ctx: Context, artifact: str, stage_sources: Sources, ranks: dict[str, int],
) -> tuple[Sources, Bindings]:
    """Binds what an artifact declares, and fills the bindings in its sources.

    `stage_sources` is a kernel's one stage, or all of a program's as they share bindings.
    `ranks` is from `rank_buffers`.
    """
    masked = {stage: mask(src) for stage, src in stage_sources.items()}
    bindings = Bindings(
        buffers=_allocate(ctx, artifact, 'buffer', masked, ranks),
        uniform_blocks=_allocate(ctx, artifact, 'uniform', masked, ranks),
        textures=_allocate(ctx, artifact, 'texture', masked, {}),
        images=_allocate(ctx, artifact, 'image', masked, {}),
        counters=_allocate(ctx, artifact, 'counter', masked, {}),
    )

    patched = {}
    for stage, src in stage_sources.items():
        src = _bind_blocks(src, 'buffer', bindings.buffers)
        src = _bind_blocks(src, 'uniform', bindings.uniform_blocks)
        patched[stage] = _bind_counters(src, bindings.counters)
    return patched, bindings


def finish_link(linked: ComputeShader | Program, artifact: str, bindings: Bindings) -> Bindings:
    """Checks a linked program's bindings and sets its units. Returns the bindings it uses."""
    _verify(linked, artifact, bindings)
    active = _active_counter_bindings(linked)
    return replace(
        bindings,
        textures=_set_units(linked, artifact, bindings.textures, spread=True),
        images=_set_units(linked, artifact, bindings.images),
        counters={name: at for name, at in bindings.counters.items() if at[0] in active},
    )


def _verify(linked: ComputeShader | Program, artifact: str, bindings: Bindings) -> None:
    for name in linked:
        block = linked[name]
        if isinstance(block, StorageBlock): bound = bindings.buffers
        elif isinstance(block, UniformBlock): bound = bindings.uniform_blocks
        else: continue

        if name not in bound:
            raise TlangBindingError(
                f"Artifact '{artifact}': tlang didn't find block '{name}', so it has no binding. "
                f"A macro can't declare a block: write it out.",
                SourceLocation(artifact),
            )
        # moderngl gives every block of an array the same name, and the last one's binding
        if block.binding != bound[name]:
            raise TlangBindingError(
                f"Artifact '{artifact}': block '{name}' is at binding {block.binding}, where "
                f"tlang put it at {bound[name]}. If it is an array of blocks, declare each as a "
                f"block of its own.",
                SourceLocation(artifact),
            )


def _set_units(
    linked: ComputeShader | Program, artifact: str, bound: dict[str, Any], spread: bool = False,
) -> dict[str, Any]:
    """Sets the units of the samplers, or of the images, that the program uses.

    With `spread` an array has a unit per element, as only the program knows how many it has.
    """
    used = {name: u for name in bound if isinstance(u := linked.get(name, None), Uniform)}
    units = {name: bound[name] for name in used}

    taken = set(units.values())
    for name, uniform in used.items() if spread else ():
        length = getattr(uniform, 'array_length', 1)
        if length == 1: continue
        count, source = _limit(linked.ctx, _KINDS['texture'].pool)
        free = [unit for unit in range(count) if unit not in taken][:length - 1]
        if len(free) < length - 1:
            raise TlangBindingError(
                f"out of sampler units for the {length} elements of '{name}' "
                f"(unit ceiling {count}, from {source})",
                SourceLocation(artifact),
            )
        units[name] = (units[name], *free)
        taken.update(free)

    for name, held in units.items():
        # moderngl's `value` ignores integer images and image arrays, leaving them at unit 0
        held = held if isinstance(held, tuple) else (held,)
        values = (ctypes.c_int * len(held))(*held)
        location = used[name].location
        gl_raw.call(glProgramUniform1iv, linked.glo, location, len(held), values)
    return units


def _active_counter_bindings(linked: ComputeShader | Program) -> set[int]:
    """The bindings of the counter buffers the program uses, which moderngl doesn't reflect."""
    count = gl_raw.call(
        glGetProgramInterfaceiv, linked.glo, GL_ATOMIC_COUNTER_BUFFER, GL_ACTIVE_RESOURCES)
    props = (ctypes.c_uint * 1)(GL_BUFFER_BINDING)
    bindings: set[int] = set()
    for i in range(count):
        params = (ctypes.c_int * 1)()
        gl_raw.call(
            glGetProgramResourceiv, linked.glo, GL_ATOMIC_COUNTER_BUFFER, i, 1, props, 1, None,
            params,
        )
        bindings.add(int(params[0]))
    return bindings


class BindingRegistry:
    """The calls that shader.py and shader_manager.py make until they use the functions above."""

    @staticmethod
    def compute_usage(modules: dict[str, str]) -> dict[str, int]:
        usage: Counter[str] = Counter()
        for src in modules.values():
            usage.update({name for name, _ in _declared('buffer', mask(src))})
        return dict(usage)

    @staticmethod
    def preference_rank(usage: dict[str, int]) -> dict[str, int]:
        ordered = sorted(usage, key=lambda name: (-usage[name], name))
        return {name: rank for rank, name in enumerate(ordered)}

    @staticmethod
    def _of_kinds(ctx, artifact, stage_sources, ranks, *kinds: str) -> list[dict[str, Any]]:
        masked = {stage: mask(src) for stage, src in stage_sources.items()}
        return [_allocate(ctx, artifact, kind, masked, ranks) for kind in kinds]

    @staticmethod
    def allocate_artifact(ctx, artifact, stage_sources, pref_rank):
        buffers, uniforms = BindingRegistry._of_kinds(
            ctx, artifact, stage_sources, pref_rank, 'buffer', 'uniform')
        patched = {
            stage: _bind_blocks(_bind_blocks(src, 'buffer', buffers), 'uniform', uniforms)
            for stage, src in stage_sources.items()
        }
        return patched, buffers, uniforms

    @staticmethod
    def allocate_opaque_units(ctx, artifact, stage_sources):
        return tuple(BindingRegistry._of_kinds(
            ctx, artifact, stage_sources, {}, 'texture', 'image'))

    @staticmethod
    def allocate_atomic_counters(ctx, artifact, stage_sources):
        [counters] = BindingRegistry._of_kinds(ctx, artifact, stage_sources, {}, 'counter')
        patched = {stage: _bind_counters(src, counters) for stage, src in stage_sources.items()}
        return patched, counters

    @staticmethod
    def assign_opaque_units(linked, texture_canon, image_canon) -> None:
        for bound, spread in ((texture_canon, True), (image_canon, False)):
            units = _set_units(linked, '', bound, spread)
            bound.clear()
            bound.update(units)

    @staticmethod
    def active_atomic_counter_bindings(linked) -> set[int]:
        return _active_counter_bindings(linked)

    @staticmethod
    def verify_link(linked, canon, artifact, uniform_canon=None) -> None:
        _verify(linked, artifact, Bindings(canon, uniform_canon or {}, {}, {}, {}))
