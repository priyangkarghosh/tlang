# -------------------------------------------------------------
# @file          dead_code.py
# @author        Priyangkar Ghosh
# @created       2025-07-13
# @description   Removes the functions, blocks, samplers and images `main` never uses. The driver
#                counts the ones a shader declares, so unused ones can fail the link.
# @license       MIT
# -------------------------------------------------------------

import logging
from collections import defaultdict
from functools import lru_cache
import regex as re

from tlang.compiler.binding_registry import BLOCK_PATTERN, OPAQUE_PATTERN, OPAQUE_PREFIX_PATTERN
from tlang.compiler.glsl_scan import mask, macro_bodies, match_brace, split_top_level, statement_field_names, used_macros
from tlang.frontend.function_manager import CONTROL_KEYWORDS, FUNC_PATTERN

logger = logging.getLogger(__name__)

# the rest of a block after its '}'
INSTANCE_TAIL_PATTERN = re.compile(r"\s*(\w+)?(?:\s*\[[^\]]*\])?\s*;")

# a call, a function's header or a type's constructor
CALL_SITE_PATTERN = re.compile(r'\b([A-Za-z_]\w*)\s*\(')


def remove_dead_blocks(src: str, keywords: tuple[str, ...] = ('buffer', 'uniform')) -> str:
    """Removes the blocks nothing names, keeping any that may be used.

    `remove_dead_functions` must run first, and the bindings be assigned after.
    """
    masked = mask(src)
    macros = used_macros(src, masked)
    removable: list[tuple[int, int]] = []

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

            rest = f'{masked[:lm.start()]} {macros} {masked[block_end:]}'
            if any(re.search(r'\b' + re.escape(n) + r'\b', rest) for n in search_names):
                continue

            removable.append((lm.start(), block_end))

    if not removable: return src
    removable.sort()

    # the newlines stay, to keep the lines of errors right
    out, cursor = [], 0
    for start, end in removable:
        out.append(src[cursor:start])
        out.append('\n' * src.count('\n', start, end))
        cursor = end
    out.append(src[cursor:])
    return ''.join(out)


def remove_dead_opaque(src: str) -> str:
    """Removes the samplers and images nothing names."""
    masked = mask(src)
    uses = f'{masked} {used_macros(src, masked)}'
    removable: list[tuple[int, int]] = []
    for pattern in OPAQUE_PATTERN.values():
        for m in pattern.finditer(masked):
            name = m.group(2)
            if len(re.findall(r'\b' + re.escape(name) + r'\b', uses)) > 1: continue
            prefix = OPAQUE_PREFIX_PATTERN.search(masked, 0, m.start())
            removable.append((prefix.start() if prefix else m.start(), m.end()))
    if not removable: return src
    removable.sort()

    out, cursor = [], 0
    for start, end in removable:
        out.append(src[cursor:start])
        out.append('\n' * src.count('\n', start, end))
        cursor = end
    out.append(src[cursor:])
    return ''.join(out)


def _function_spans(masked: str) -> list[tuple[str, int, int, int, int]] | None:
    """Each function in `masked`: its name, where it starts and ends, and where its body does.

    None if a brace never closes.
    """
    spans: list[tuple[str, int, int, int, int]] = []
    pos = 0
    while (m := FUNC_PATTERN.search(masked, pos)):
        def_start, header_end = m.span()
        name = m.group('name')
        ret_type = m.group('ret_type').strip()
        ret_last_word = ret_type.rsplit(None, 1)[-1] if ret_type else ''

        if ret_last_word in CONTROL_KEYWORDS or name in CONTROL_KEYWORDS:
            pos = def_start + 1
            continue

        open_brace = header_end - 1
        if (close_brace := match_brace(masked, open_brace)) is None:
            logger.warning("DFE: unbalanced braces in function '%s' -- keeping everything.", name)
            return None

        spans.append((name, def_start, close_brace + 1, open_brace + 1, close_brace))
        pos = close_brace + 1

    return spans


@lru_cache(maxsize=2)  # asked twice of one text
def _analyze_reachability(
    src: str,
) -> tuple[list[tuple[str, int, int, int, int]], set[str], set[str]] | None:
    """The functions, the names of those that `main` reaches, and the calls that reach none.

    Overloads count as one. None if `src` has no `main` or a brace that never closes.
    """
    masked = mask(src)
    if (spans := _function_spans(masked)) is None: return None

    by_name: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
    for name, def_start, def_end, body_start, body_end in spans:
        by_name[name].append((def_start, def_end, body_start, body_end))

    if 'main' not in by_name:
        logger.warning("DFE: no 'main' function found in generated unit -- keeping everything.")
        return None

    graph: dict[str, set[str]] = {}
    unresolved: dict[str, set[str]] = {}
    for name, occurrences in by_name.items():
        callees: set[str] = set()
        stray: set[str] = set()
        for _, _, body_start, body_end in occurrences:
            for call in CALL_SITE_PATTERN.finditer(masked, body_start, body_end):
                target = call.group(1)
                (callees if target in by_name else stray).add(target)
        graph[name] = callees
        unresolved[name] = stray

    module_scope_text, cursor = [], 0
    for _, def_start, def_end, _, _ in spans:
        module_scope_text.append(masked[cursor:def_start])
        cursor = def_end
    module_scope_text.append(masked[cursor:])
    module_calls = {m.group(1) for m in CALL_SITE_PATTERN.finditer(''.join(module_scope_text))}

    macros = set(re.findall(r'\w+', used_macros(src, masked)))
    roots = {'main'} | ((module_calls | macros) & by_name.keys())
    reachable: set[str] = set()
    stack = list(roots)
    while stack:
        n = stack.pop()
        if n in reachable: continue
        reachable.add(n)
        stack.extend(graph.get(n, ()))

    reachable_unresolved = set(module_calls - by_name.keys())
    for n in reachable:
        reachable_unresolved |= unresolved.get(n, set())

    return spans, reachable, reachable_unresolved - macro_bodies(src).keys()


def remove_dead_functions(src: str) -> str:
    """Removes the functions `main` never reaches."""
    if (analysis := _analyze_reachability(src)) is None: return src
    spans, reachable, _ = analysis

    removable = [(def_start, def_end) for name, def_start, def_end, _, _ in spans if name not in reachable]
    if not removable: return src
    removable.sort()

    out, cursor = [], 0
    for start, end in removable:
        out.append(src[cursor:start])
        out.append('\n' * src.count('\n', start, end))
        cursor = end
    out.append(src[cursor:])
    return ''.join(out)


def find_missing_export_calls(src: str) -> set[str]:
    """The calls `main` reaches that `src` has no function for, GLSL's own among them."""
    if (analysis := _analyze_reachability(src)) is None: return set()
    _, _, reachable_unresolved = analysis
    return reachable_unresolved
