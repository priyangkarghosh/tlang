# -------------------------------------------------------------
# @file          dead_code.py
# @author        Priyangkar Ghosh
# @created       2025-07-13
# @description   Removes the functions, blocks, samplers, images and shared memory `main` never uses.
#                The driver counts what a shader declares, so what isn't used can fail the link.
# @license       MIT
# -------------------------------------------------------------

import logging
from collections import defaultdict
import regex as re

from tlang.compiler.declarations import BLOCK_PATTERN, OPAQUE_PATTERN, OPAQUE_PREFIX_PATTERN
from tlang.compiler.glsl_scan import (
    declarator_names, function_spans, mask, match_brace, splice, split_top_level, statement_field_names,
    used_macros, words,
)

logger = logging.getLogger(__name__)

# the rest of a block after its '}'
INSTANCE_TAIL_PATTERN = re.compile(r"\s*(\w+)?(?:\s*\[[^\]]*\])?\s*;")

SHARED_PATTERN = re.compile(r'\bshared\s+\w+\s+([^;{}()]+);')

# a call, a function's header or a type's constructor
CALL_SITE_PATTERN = re.compile(r'\b([A-Za-z_]\w*)\s*\(')


def remove_dead_blocks(src: str, keywords: tuple[str, ...] = ('buffer', 'uniform')) -> str:
    """Removes the blocks nothing names, keeping any that may be used.

    `remove_dead_functions` must run first, and the bindings be assigned after.
    """
    masked = mask(src)
    uses = words(f'{masked} {used_macros(src, masked)}')
    removable: list[tuple[int, int, str]] = []

    for keyword in keywords:
        pattern = BLOCK_PATTERN[keyword]
        for lm in pattern.finditer(masked):
            block_name = lm.group(3)
            open_brace = lm.end() - 1

            if (close_brace := match_brace(masked, open_brace)) is None:
                logger.warning("DCE: unbalanced braces in %s block '%s' -- keeping.", keyword, block_name)
                continue

            if not (tail := INSTANCE_TAIL_PATTERN.match(masked, close_brace + 1)):
                logger.warning("DCE: %s block '%s' has no terminating ';' -- keeping.", keyword, block_name)
                continue

            instance_name, block_end = tail.group(1), tail.end()
            body = masked[open_brace + 1:close_brace]
            field_names = [n for stmt in split_top_level(body)
                           for n in statement_field_names(stmt)]

            # with an instance name, its members are only read through that
            search_names = [instance_name] if instance_name else field_names
            if not search_names:
                logger.warning("DCE: %s block '%s' has no field/instance name to check -- keeping.", keyword, block_name)
                continue

            inside = words(masked[lm.start():block_end])
            if any(uses[name] > inside[name] for name in search_names): continue
            removable.append((lm.start(), block_end, ''))

    return splice(src, removable)


def remove_dead_globals(src: str) -> str:
    """Removes the samplers, images and shared variables nothing names."""
    masked = mask(src)
    uses = words(f'{masked} {used_macros(src, masked)}')
    removable: list[tuple[int, int, str]] = []
    for pattern in OPAQUE_PATTERN.values():
        for m in pattern.finditer(masked):
            if uses[m.group(2)] > 1: continue
            prefix = OPAQUE_PREFIX_PATTERN.search(masked, 0, m.start())
            removable.append((prefix.start() if prefix else m.start(), m.end(), ''))
    for m in SHARED_PATTERN.finditer(masked):
        if all(uses[name] <= 1 for name in declarator_names(m.group(1))): removable.append((*m.span(), ''))
    return splice(src, removable)


def _analyze_reachability(src: str) -> tuple[list[tuple[str, int, int, int, int]], set[str]] | None:
    """The functions, and the names of those that `main` reaches.

    Overloads count as one. None if `src` has no `main` or a brace that never closes.
    """
    masked = mask(src)
    if (spans := function_spans(masked)) is None: return None

    by_name: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
    for name, def_start, def_end, body_start, body_end in spans:
        by_name[name].append((def_start, def_end, body_start, body_end))

    if 'main' not in by_name:
        logger.warning("DFE: no 'main' function found in generated unit -- keeping everything.")
        return None

    graph = {
        name: {call for _, _, body_start, body_end in occurrences
               for call in CALL_SITE_PATTERN.findall(masked, body_start, body_end)} & by_name.keys()
        for name, occurrences in by_name.items()
    }

    module_scope_text, cursor = [], 0
    for _, def_start, def_end, _, _ in spans:
        module_scope_text.append(masked[cursor:def_start])
        cursor = def_end
    module_scope_text.append(masked[cursor:])
    module_calls = set(CALL_SITE_PATTERN.findall(''.join(module_scope_text)))

    macros = words(used_macros(src, masked)).keys()
    roots = {'main'} | ((module_calls | macros) & by_name.keys())
    reachable: set[str] = set()
    stack = list(roots)
    while stack:
        n = stack.pop()
        if n in reachable: continue
        reachable.add(n)
        stack.extend(graph.get(n, ()))

    return spans, reachable


def remove_dead_functions(src: str) -> str:
    """Removes the functions `main` never reaches."""
    if (analysis := _analyze_reachability(src)) is None: return src
    spans, reachable = analysis

    removable = [(def_start, def_end, '') for name, def_start, def_end, _, _ in spans if name not in reachable]
    return splice(src, removable)
