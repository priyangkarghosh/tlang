# -------------------------------------------------------------
# @file          binding_registry.py
# @author        Priyangkar Ghosh
# @created       2025-07-13
# @description   Gives each block, sampler, image and atomic counter of an artifact its binding.
# @license       MIT
# -------------------------------------------------------------

import ctypes
import logging
import weakref
from collections import defaultdict
from typing import Any
from moderngl import ComputeShader, Context, Program, StorageBlock, Uniform, UniformBlock
from OpenGL.GL import (
    GL_ACTIVE_RESOURCES, GL_ATOMIC_COUNTER_BUFFER, GL_BUFFER_BINDING,
    glGetProgramInterfaceiv, glGetProgramResourceiv, glProgramUniform1iv,
)
import regex as re

from tlang.compiler.glsl_scan import mask
from tlang.errors import SourceLocation, TlangBindingError
from tlang.runtime import gl_raw
from tlang.shader_stages import ShaderStage

logger = logging.getLogger(__name__)

# how many blocks a stage may declare, which run out long before bindings do
STAGE_LIMIT_KEY: dict[ShaderStage, str] = {
    ShaderStage.COMP: 'GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS',
    ShaderStage.VERT: 'GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS',
    ShaderStage.FRAG: 'GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS',
    ShaderStage.GEOM: 'GL_MAX_GEOMETRY_SHADER_STORAGE_BLOCKS',
    ShaderStage.TESC: 'GL_MAX_TESS_CONTROL_SHADER_STORAGE_BLOCKS',
    ShaderStage.TESE: 'GL_MAX_TESS_EVALUATION_SHADER_STORAGE_BLOCKS',
}

UNIFORM_STAGE_LIMIT_KEY: dict[ShaderStage, str] = {
    ShaderStage.COMP: 'GL_MAX_COMPUTE_UNIFORM_BLOCKS',
    ShaderStage.VERT: 'GL_MAX_VERTEX_UNIFORM_BLOCKS',
    ShaderStage.FRAG: 'GL_MAX_FRAGMENT_UNIFORM_BLOCKS',
    ShaderStage.GEOM: 'GL_MAX_GEOMETRY_UNIFORM_BLOCKS',
    ShaderStage.TESC: 'GL_MAX_TESS_CONTROL_UNIFORM_BLOCKS',
    ShaderStage.TESE: 'GL_MAX_TESS_EVALUATION_UNIFORM_BLOCKS',
}

# counter buffers, each of which holds many counters
ATOMIC_COUNTER_STAGE_LIMIT_KEY: dict[ShaderStage, str] = {
    ShaderStage.COMP: 'GL_MAX_COMPUTE_ATOMIC_COUNTER_BUFFERS',
    ShaderStage.VERT: 'GL_MAX_VERTEX_ATOMIC_COUNTER_BUFFERS',
    ShaderStage.FRAG: 'GL_MAX_FRAGMENT_ATOMIC_COUNTER_BUFFERS',
    ShaderStage.GEOM: 'GL_MAX_GEOMETRY_ATOMIC_COUNTER_BUFFERS',
    ShaderStage.TESC: 'GL_MAX_TESS_CONTROL_ATOMIC_COUNTER_BUFFERS',
    ShaderStage.TESE: 'GL_MAX_TESS_EVALUATION_ATOMIC_COUNTER_BUFFERS',
}

STAGE_LIMIT_KEYS: dict[str, dict[ShaderStage, str]] = {
    'buffer': STAGE_LIMIT_KEY,
    'uniform': UNIFORM_STAGE_LIMIT_KEY,
    'counter': ATOMIC_COUNTER_STAGE_LIMIT_KEY,
}

# how many bindings there are of each kind
MAX_POOL_KEY: dict[str, str] = {
    'buffer': 'GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS',
    'uniform': 'GL_MAX_UNIFORM_BUFFER_BINDINGS',
    # ctx.info lacks the last two, so context_limit asks GL
    'texture': 'GL_MAX_TEXTURE_IMAGE_UNITS',
    'image': 'GL_MAX_IMAGE_UNITS',
    'counter': 'GL_MAX_ATOMIC_COUNTER_BUFFER_BINDINGS',
}

# what errors call each kind
BLOCK_NOUN: dict[str, str] = {
    'buffer': 'SSBO', 'uniform': 'uniform', 'texture': 'sampler', 'image': 'image',
    'counter': 'atomic counter',
}

# when the driver doesn't say
FALLBACK_STAGE_LIMIT = 8
FALLBACK_MAX_BINDINGS = 8

BUFFER_QUALIFIER = r"(?:readonly|writeonly|coherent|volatile|restrict)"


def _block_layout_pattern(keyword: str) -> re.Pattern:
    """A block up to its '{', with the layout's arguments, the qualifiers and the name."""
    return re.compile(
        rf"layout\s*\(\s*([^)]*?)\s*\)\s*((?:{BUFFER_QUALIFIER}\s+)*){keyword}\s+(\w+)\s*{{",
        re.MULTILINE,
    )

BLOCK_PATTERN: dict[str, re.Pattern] = {
    'buffer': _block_layout_pattern('buffer'),
    'uniform': _block_layout_pattern('uniform'),
}

BINDING_PATTERN = re.compile(r"\bbinding\s*=\s*(\d+)\b")

_OPAQUE_DIMS = ('1D', '2D', '3D', 'Cube', '1DArray', '2DArray', 'CubeArray', '2DMS', '2DMSArray', 'Buffer', '2DRect')

_SHADOW_DIMS = ('1D', '2D', 'Cube', '1DArray', '2DArray', 'CubeArray', '2DRect')


def _type_alternation(*names: str) -> str:
    return '|'.join(sorted(set(names), key=len, reverse=True))


SAMPLER_TYPE_ALT = _type_alternation(
    *(f'{prefix}sampler{dim}' for prefix in ('', 'i', 'u') for dim in _OPAQUE_DIMS),
    *(f'sampler{dim}Shadow' for dim in _SHADOW_DIMS),
)
IMAGE_TYPE_ALT = _type_alternation(
    *(f'{prefix}image{dim}' for prefix in ('', 'i', 'u') for dim in _OPAQUE_DIMS),
)

OPAQUE_TYPE_ALT: dict[str, str] = {'texture': SAMPLER_TYPE_ALT, 'image': IMAGE_TYPE_ALT}


def _opaque_uniform_pattern(type_alt: str) -> re.Pattern:
    """A declaration of one of the types, with its type and name."""
    return re.compile(
        rf"\buniform\s+(?:{BUFFER_QUALIFIER}\s+)*({type_alt})\s+(\w+)\s*(?:\[[^\]]*\])?\s*;",
        re.MULTILINE,
    )


# what may come before one. A pattern for both took 60 times as long
OPAQUE_PREFIX_PATTERN = re.compile(
    rf"layout\s*\(\s*([^)]*)\s*\)\s*(?:{BUFFER_QUALIFIER}\s+)*$"
)

OPAQUE_PATTERN: dict[str, re.Pattern] = {
    kind: _opaque_uniform_pattern(type_alt) for kind, type_alt in OPAQUE_TYPE_ALT.items()
}

# a counter has a binding and an offset, which go in the GLSL as moderngl doesn't reflect it
ATOMIC_COUNTER_PATTERN = re.compile(
    r"\buniform\s+atomic_uint\s+(\w+)\s*(?:\[[^\]]*\])?\s*;",
    re.MULTILINE,
)

OFFSET_PATTERN = re.compile(r"\boffset\s*=\s*(\d+)\b")


# None where GL doesn't say
_resolved_limits: 'weakref.WeakKeyDictionary[Any, dict[str, int | None]]' = weakref.WeakKeyDictionary()
_warned_fallbacks: 'weakref.WeakKeyDictionary[Any, set[str]]' = weakref.WeakKeyDictionary()


def context_limit(ctx: Any, key: str) -> int | None:
    """A limit of the context, or None if neither moderngl nor GL says."""
    if (value := ctx.info.get(key)) is not None: return int(value)
    if not isinstance(ctx, Context): return None
    try:
        cache = _resolved_limits.setdefault(ctx, {})
    except TypeError:  # no weakref
        cache = {}
    if key not in cache: cache[key] = gl_raw.get_integer(key)
    return cache[key]


def _warn_fallback_once(ctx: Any, key: str, message: str, *args: Any) -> None:
    try:
        warned = _warned_fallbacks.setdefault(ctx, set())
    except TypeError:  # pragma: no cover
        warned = set()
    if key in warned: return
    warned.add(key)
    logger.warning(message, *args)


def context_limits(ctx: Context) -> dict[str, Any]:
    """All of the context that a build reads, for the cache's key."""
    limit_keys = set(MAX_POOL_KEY.values())
    for per_stage in STAGE_LIMIT_KEYS.values(): limit_keys.update(per_stage.values())
    info = ctx.info
    out: dict[str, Any] = {key: info.get(key) for key in ('GL_VENDOR', 'GL_RENDERER', 'GL_VERSION')}
    out.update({key: context_limit(ctx, key) for key in limit_keys})
    return dict(sorted(out.items()))


class BindingRegistry():
    @staticmethod
    def compute_usage(modules: dict[str, str]) -> dict[str, int]:
        """How many modules declare each buffer."""
        usage: dict[str, int] = defaultdict(int)
        for name, src in modules.items():
            seen: set[str] = set()
            masked = mask(src)
            for _layout_args, _qualifiers, block in BLOCK_PATTERN['buffer'].findall(masked):
                if block not in seen:
                    usage[block] += 1
                    seen.add(block)
        return dict(usage)

    @staticmethod
    def preference_rank(usage: dict[str, int]) -> dict[str, int]:
        """The buffers from the most to the least used.

        All artifacts share it, so that a buffer has the same binding in each.
        """
        ordered = sorted(usage, key=lambda b: (-usage[b], b))
        return {b: i for i, b in enumerate(ordered)}

    @staticmethod
    def _stage_limit(ctx: Context, stage: ShaderStage, keyword: str = 'buffer') -> tuple[int, str]:
        """How many blocks a stage may declare, and what says so."""
        key = STAGE_LIMIT_KEYS[keyword][stage]
        if (val := context_limit(ctx, key)) is not None:
            return val, key
        _warn_fallback_once(
            ctx, key,
            "%s not reported by this driver/context -- falling back to %d for "
            "stage '%s'. This is a conservative guess, not a verified hardware "
            "limit; if builds mysteriously fail to link, check the real value.",
            key, FALLBACK_STAGE_LIMIT, stage.value,
        )
        return FALLBACK_STAGE_LIMIT, f"{key} (not reported, using fallback)"

    @staticmethod
    def _max_pool(ctx: Context, keyword: str) -> tuple[int, str]:
        """How many bindings there are, and what says so."""
        key = MAX_POOL_KEY[keyword]
        if (val := context_limit(ctx, key)) is not None:
            return val, key
        _warn_fallback_once(
            ctx, key,
            "%s not reported by this driver/context -- falling back to %d.",
            key, FALLBACK_MAX_BINDINGS,
        )
        return FALLBACK_MAX_BINDINGS, f"{key} (not reported, using fallback)"

    @staticmethod
    def _allocate_canon(
        ctx: Context, artifact: str, stage_sources: dict[ShaderStage, str],
        pref_rank: dict[str, int], keyword: str,
    ) -> dict[str, int]:
        """The binding of each block of one kind. Those that `binding = N` gives stay."""
        pattern = BLOCK_PATTERN[keyword]
        noun = BLOCK_NOUN[keyword]
        max_pool, pool_source = BindingRegistry._max_pool(ctx, keyword)

        per_stage_blocks: dict[ShaderStage, set[str]] = {}
        explicit: dict[str, int] = {}
        for stage, src in stage_sources.items():
            masked = mask(src)
            names: set[str] = set()
            for layout_args, _qualifiers, block in pattern.findall(masked):
                names.add(block)
                if not (m := BINDING_PATTERN.search(layout_args)): continue

                bind = int(m.group(1))
                if bind >= max_pool:
                    raise TlangBindingError(
                        f"Artifact '{artifact}': binding {bind} on {noun} block '{block}' exceeds "
                        f"the driver's binding-index ceiling ({max_pool}, from {pool_source})",
                        SourceLocation(artifact),
                    )

                prev = explicit.setdefault(block, bind)
                if prev != bind:
                    raise TlangBindingError(
                        f"Artifact '{artifact}': {noun} block '{block}' has conflicting explicit "
                        f"bindings ({prev} vs {bind}) across its stages",
                        SourceLocation(artifact),
                    )
            per_stage_blocks[stage] = names

        # GL lets two blocks share a binding, and reads the wrong one
        owner_of: dict[int, str] = {}
        for block, bind in explicit.items():
            if (owner := owner_of.get(bind)) is not None and owner != block:
                raise TlangBindingError(
                    f"Artifact '{artifact}': {noun} blocks '{owner}' and '{block}' are both "
                    f"explicitly bound to {bind}",
                    SourceLocation(artifact),
                )
            owner_of[bind] = block

        live = {b for names in per_stage_blocks.values() for b in names}
        canon: dict[str, int] = dict(explicit)
        reserved = set(explicit.values())
        remaining = sorted((b for b in live if b not in canon), key=lambda b: (pref_rank.get(b, len(pref_rank)), b))

        # one binding in every artifact, so that kernels rarely rebind; the rarest share the top
        if keyword == 'buffer':
            for block in remaining:
                rank = pref_rank.get(block)
                if rank is None: continue
                index = rank if rank < max_pool else max_pool - 1 - (rank - max_pool) % max_pool
                if index in reserved: continue
                canon[block] = index
                reserved.add(index)
            remaining = [b for b in remaining if b not in canon]

        slot = 0
        for block in remaining:
            while slot in reserved: slot += 1
            if slot >= max_pool:
                raise TlangBindingError(
                    f"Artifact '{artifact}': out of {noun} bindings while assigning '{block}' "
                    f"(binding-index ceiling {max_pool}, from {pool_source})",
                    SourceLocation(artifact),
                )
            canon[block] = slot
            reserved.add(slot)
            slot += 1

        for stage, names in per_stage_blocks.items():
            if not names: continue
            limit, limit_source = BindingRegistry._stage_limit(ctx, stage, keyword)
            if len(names) > limit:
                raise TlangBindingError(
                    f"Artifact '{artifact}': {stage.value} stage references {len(names)} {noun} "
                    f"blocks {sorted(names)} but the driver allows only {limit} ({limit_source})",
                    SourceLocation(artifact),
                )

        return canon

    @staticmethod
    def _allocate_opaque_canon(
        ctx: Context, artifact: str, stage_sources: dict[ShaderStage, str], kind: str,
    ) -> dict[str, int]:
        """The unit of each sampler, or of each image. Those that `binding = N` gives stay."""
        pattern = OPAQUE_PATTERN[kind]
        noun = BLOCK_NOUN[kind]
        max_pool, pool_source = BindingRegistry._max_pool(ctx, kind)

        live: set[str] = set()
        explicit: dict[str, int] = {}
        for src in stage_sources.values():
            masked = mask(src)
            for match in pattern.finditer(masked):
                name = match.group(2)
                live.add(name)
                prefix = OPAQUE_PREFIX_PATTERN.search(masked, 0, match.start())
                if not prefix or not (m := BINDING_PATTERN.search(prefix.group(1))): continue

                unit = int(m.group(1))
                if unit >= max_pool:
                    raise TlangBindingError(
                        f"Artifact '{artifact}': binding {unit} on {noun} '{name}' exceeds the "
                        f"driver's unit ceiling ({max_pool}, from {pool_source})",
                        SourceLocation(artifact),
                    )

                prev = explicit.setdefault(name, unit)
                if prev != unit:
                    raise TlangBindingError(
                        f"Artifact '{artifact}': {noun} '{name}' has conflicting explicit "
                        f"bindings ({prev} vs {unit}) across its stages",
                        SourceLocation(artifact),
                    )

        owner_of: dict[int, str] = {}
        for name, unit in explicit.items():
            if (owner := owner_of.get(unit)) is not None and owner != name:
                raise TlangBindingError(
                    f"Artifact '{artifact}': {noun}s '{owner}' and '{name}' are both explicitly "
                    f"bound to unit {unit}",
                    SourceLocation(artifact),
                )
            owner_of[unit] = name

        canon: dict[str, int] = dict(explicit)
        reserved = set(explicit.values())
        remaining = sorted(n for n in live if n not in canon)

        slot = 0
        for name in remaining:
            while slot in reserved: slot += 1
            if slot >= max_pool:
                raise TlangBindingError(
                    f"Artifact '{artifact}': out of {noun} units while assigning '{name}' "
                    f"(unit ceiling {max_pool}, from {pool_source})",
                    SourceLocation(artifact),
                )
            canon[name] = slot
            reserved.add(slot)
            slot += 1

        return canon

    @staticmethod
    def allocate_opaque_units(
        ctx: Context, artifact: str, stage_sources: dict[ShaderStage, str],
    ) -> tuple[dict[str, int], dict[str, int]]:
        """The units of an artifact's samplers and of its images. Raises if there aren't enough."""
        texture_canon = BindingRegistry._allocate_opaque_canon(ctx, artifact, stage_sources, 'texture')
        image_canon = BindingRegistry._allocate_opaque_canon(ctx, artifact, stage_sources, 'image')
        return texture_canon, image_canon

    @staticmethod
    def assign_opaque_units(
        linked: ComputeShader | Program, texture_canon: dict[str, int | tuple[int, ...]], image_canon: dict[str, int],
    ) -> None:
        """Sets the units in the linked program, and drops the uniforms it doesn't use.

        An array gets a unit per element: only the program knows how many.
        """
        for canon in (texture_canon, image_canon):
            reflected = {n: u for n in list(canon) if isinstance(u := linked.get(n, None), Uniform)}
            for name in [n for n in canon if n not in reflected]: del canon[name]

            taken = set(canon.values())
            for name in canon if canon is texture_canon else ():
                length = getattr(reflected[name], 'array_length', 1)
                if length == 1: continue
                max_pool, pool_source = BindingRegistry._max_pool(linked.ctx, 'texture')
                free = [unit for unit in range(max_pool) if unit not in taken][:length - 1]
                if len(free) < length - 1:
                    raise TlangBindingError(
                        f"out of sampler units for the {length} elements of '{name}' "
                        f"(unit ceiling {max_pool}, from {pool_source})"
                    )
                canon[name] = (canon[name], *free)
                taken.update(free)

            for name, held in canon.items():
                # moderngl's `value` ignores integer images and image arrays, leaving them at unit 0
                units = held if isinstance(held, tuple) else (held,)
                values = (ctypes.c_int * len(units))(*units)
                gl_raw.call(glProgramUniform1iv, linked.glo, reflected[name].location, len(units), values)

    @staticmethod
    def _allocate_counter_canon(
        ctx: Context, artifact: str, stage_sources: dict[ShaderStage, str],
    ) -> dict[str, tuple[int, int]]:
        """The binding and offset of each counter. Those without a `binding = N` share one."""
        noun = BLOCK_NOUN['counter']
        max_pool, pool_source = BindingRegistry._max_pool(ctx, 'counter')

        per_stage_names: dict[ShaderStage, set[str]] = {}
        live: set[str] = set()
        explicit: dict[str, tuple[int, int]] = {}
        for stage, src in stage_sources.items():
            masked = mask(src)
            names_here: set[str] = set()
            for match in ATOMIC_COUNTER_PATTERN.finditer(masked):
                name = match.group(1)
                names_here.add(name)
                live.add(name)

                prefix = OPAQUE_PREFIX_PATTERN.search(masked, 0, match.start())
                if not prefix or not (bm := BINDING_PATTERN.search(prefix.group(1))): continue

                binding = int(bm.group(1))
                if binding >= max_pool:
                    raise TlangBindingError(
                        f"Artifact '{artifact}': binding {binding} on {noun} '{name}' exceeds "
                        f"the driver's binding-index ceiling ({max_pool}, from {pool_source})",
                        SourceLocation(artifact),
                    )
                om = OFFSET_PATTERN.search(prefix.group(1))
                offset = int(om.group(1)) if om else 0

                prev = explicit.setdefault(name, (binding, offset))
                if prev != (binding, offset):
                    raise TlangBindingError(
                        f"Artifact '{artifact}': {noun} '{name}' has conflicting explicit "
                        f"bindings ({prev} vs {(binding, offset)}) across its stages",
                        SourceLocation(artifact),
                    )
            per_stage_names[stage] = names_here

        owner_of: dict[tuple[int, int], str] = {}
        for name, pos in explicit.items():
            if (owner := owner_of.get(pos)) is not None and owner != name:
                raise TlangBindingError(
                    f"Artifact '{artifact}': {noun}s '{owner}' and '{name}' are both explicitly "
                    f"bound to binding={pos[0]}, offset={pos[1]}",
                    SourceLocation(artifact),
                )
            owner_of[pos] = name

        canon: dict[str, tuple[int, int]] = dict(explicit)
        reserved_bindings = {b for b, _o in explicit.values()}
        remaining = sorted(n for n in live if n not in canon)

        if remaining:
            slot = 0
            while slot in reserved_bindings: slot += 1
            if slot >= max_pool:
                raise TlangBindingError(
                    f"Artifact '{artifact}': out of {noun} bindings while assigning "
                    f"'{remaining[0]}' (binding-index ceiling {max_pool}, from {pool_source})",
                    SourceLocation(artifact),
                )
            used_offsets = {o for b, o in explicit.values() if b == slot}
            next_offset = 0
            for name in remaining:
                while next_offset in used_offsets: next_offset += 4
                canon[name] = (slot, next_offset)
                used_offsets.add(next_offset)
                next_offset += 4

        for stage, names in per_stage_names.items():
            if not names: continue
            bindings_used = {canon[n][0] for n in names}
            limit, limit_source = BindingRegistry._stage_limit(ctx, stage, 'counter')
            if len(bindings_used) > limit:
                raise TlangBindingError(
                    f"Artifact '{artifact}': {stage.value} stage references {len(bindings_used)} "
                    f"{noun} buffer binding(s) {sorted(bindings_used)} but the driver allows only "
                    f"{limit} ({limit_source})",
                    SourceLocation(artifact),
                )

        return canon

    @staticmethod
    def allocate_atomic_counters(
        ctx: Context, artifact: str, stage_sources: dict[ShaderStage, str],
    ) -> tuple[dict[ShaderStage, str], dict[str, tuple[int, int]]]:
        """The sources with their counters' bindings filled in, and the bindings by name.

        The driver rejects a counter that has none.
        """
        canon = BindingRegistry._allocate_counter_canon(ctx, artifact, stage_sources)
        patched = {stage: BindingRegistry._patch_counter_bindings(src, canon) for stage, src in stage_sources.items()}
        return patched, canon

    @staticmethod
    def active_atomic_counter_bindings(linked: ComputeShader | Program) -> set[int]:
        """The bindings of the counter buffers the program uses, which moderngl doesn't reflect."""
        prog = linked.glo
        count = gl_raw.call(glGetProgramInterfaceiv, prog, GL_ATOMIC_COUNTER_BUFFER, GL_ACTIVE_RESOURCES)
        props = (ctypes.c_uint * 1)(GL_BUFFER_BINDING)
        bindings: set[int] = set()
        for i in range(count):
            params = (ctypes.c_int * 1)()
            gl_raw.call(glGetProgramResourceiv, prog, GL_ATOMIC_COUNTER_BUFFER, i, 1, props, 1, None, params)
            bindings.add(int(params[0]))
        return bindings

    @staticmethod
    def _patch_counter_bindings(src: str, canon: dict[str, tuple[int, int]]) -> str:
        """`src` with the counters' bindings filled in."""
        if not canon: return src

        out: list[str] = []
        cursor = 0
        for match in ATOMIC_COUNTER_PATTERN.finditer(src):
            name = match.group(1)
            if name not in canon: continue  # it's in a comment

            prefix = OPAQUE_PREFIX_PATTERN.search(src, 0, match.start())
            if prefix and BINDING_PATTERN.search(prefix.group(1)):
                continue

            binding, offset = canon[name]
            if prefix:
                out.append(src[cursor:prefix.start()])
                new_args = f"binding = {binding}, offset = {offset}, {prefix.group(1)}".strip().strip(',')
                out.append(f"layout({new_args})")
                cursor = prefix.end()
            else:
                out.append(src[cursor:match.start()])
                out.append(f"layout(binding = {binding}, offset = {offset}) ")
                cursor = match.start()

        out.append(src[cursor:])
        return ''.join(out)

    @staticmethod
    def _patch_bindings(src: str, keyword: str, canon: dict[str, int]) -> str:
        """`src` with the blocks' bindings filled in."""
        pattern = BLOCK_PATTERN[keyword]

        def replacer(match: re.Match) -> str:
            layout_args, qualifier, block_name = match.group(1), match.group(2), match.group(3)
            # it's in a comment
            if block_name not in canon: return match.group(0)
            if BINDING_PATTERN.search(layout_args): return match.group(0)
            new_args = f"binding = {canon[block_name]}, {layout_args}".strip().strip(',')
            newlines = '\n' * (match.group().count('\n') - qualifier.count('\n'))
            return f"layout({new_args}) {qualifier}{keyword} {block_name} {{{newlines}"

        return pattern.sub(replacer, src)

    @staticmethod
    def allocate_artifact(
        ctx: Context, artifact: str, stage_sources: dict[ShaderStage, str], pref_rank: dict[str, int],
    ) -> tuple[dict[ShaderStage, str], dict[str, int], dict[str, int]]:
        """The sources with their blocks' bindings filled in, the buffers' and the uniform blocks'.

        `stage_sources` is a kernel's one stage or all of a program's, without dead code.
        """
        ssbo_canon = BindingRegistry._allocate_canon(ctx, artifact, stage_sources, pref_rank, 'buffer')
        uniform_canon = BindingRegistry._allocate_canon(ctx, artifact, stage_sources, pref_rank, 'uniform')

        patched: dict[ShaderStage, str] = {}
        for stage, src in stage_sources.items():
            src = BindingRegistry._patch_bindings(src, 'buffer', ssbo_canon)
            src = BindingRegistry._patch_bindings(src, 'uniform', uniform_canon)
            patched[stage] = src

        return patched, ssbo_canon, uniform_canon

    @staticmethod
    def verify_link(
        linked: ComputeShader | Program, canon: dict[str, int], artifact: str,
        uniform_canon: dict[str, int] | None = None,
    ) -> None:
        """Raises if the linked program has a block at another binding."""
        for kind_canon, block_type in ((canon, StorageBlock), (uniform_canon or {}, UniformBlock)):
            for name, expected in kind_canon.items():
                block = linked.get(name, None)
                if not isinstance(block, block_type): continue
                if (actual := block.binding) != expected:
                    raise TlangBindingError(
                        f"Binding mismatch for block '{name}' in artifact '{artifact}': "
                        f"tlang assigned {expected} but the linked program reports {actual}. "
                        f"This should be impossible -- treat it as a tlang bug.",
                        SourceLocation(artifact),
                    )

