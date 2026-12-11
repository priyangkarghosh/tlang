# -------------------------------------------------------------
# @file          function_manager.py
# @author        Priyangkar Ghosh
# @created       2025-06-13
# @description   Finds the functions and the top-level declarations of a module.
# @license       MIT
# -------------------------------------------------------------

import logging
logger = logging.getLogger(__name__)

import bisect
from tlang.frontend.attribute import Attribute
from tlang.errors import SourceLocation, TlangSyntaxError
from tlang.frontend.interface_registry import ExternConst, InterfaceTable
from tlang.shader_stages import ShaderStage
from tlang.shader_utils import mask_comments_and_strings, mask_directives
from dataclasses import dataclass, field
from functools import lru_cache
from typing import NamedTuple
import regex as re

from tlang.shader_source_line import ShaderSourceLine


class InterfaceRef(NamedTuple):
    """An `[in(...)]` or `[out(...)]`, looked up when the interfaces of all includes are known."""
    name: str
    direction: str
    location: SourceLocation


@dataclass(frozen=True, slots=True)
class TopLevelDecl:
    """A `const`, or a `buffer` or `uniform` block, that no attribute declares."""
    kind: str    # 'const' | 'buffer' | 'uniform'
    name: str
    line: int    # 1-based


# a function up to its brace
_HEADER = r'''
    [ \t]*  # not \s*, which would take in a comment above
    (?P<ret_type>\w[\w\s\*]*(?:\[[^\]{};]*\])*)\s+
    (?P<name>\w+)\s*
    \((?P<params>[^\)]*)\)\s*
    \{
'''
FUNC_PATTERN = re.compile(f'^{_HEADER}', re.MULTILINE | re.VERBOSE)
_NEXT_FUNC = re.compile(rf'(?<=\}}){_HEADER}', re.VERBOSE)

# the attributes a line starts with, however many lines they take
_ATTRIBUTES = re.compile(r'^[ \t]*(?:(?P<block>\[(?:[^\[\]]++|(?&block))*+\])[ \t]*)+', re.MULTILINE)
_IF = re.compile(r'^[ \t]*#[ \t]*if', re.MULTILINE)
_ENDIF = re.compile(r'^[ \t]*#[ \t]*endif\b', re.MULTILINE)
_NOT_NEWLINE = re.compile(r'[^\n]')

# `else if (x) {` looks like a function's header
CONTROL_KEYWORDS: frozenset[str] = frozenset({'if', 'for', 'while', 'switch', 'else', 'do'})

# starts with the keyword, as a pattern with an optional start is slow
_BLOCK_RE = re.compile(r'\b(buffer|uniform)\s+([A-Za-z_]\w*)\s*\{')
_CONST_RE = re.compile(r'\bconst\b')
_PARAM_QUALIFIER_WORDS = frozenset({
    'in', 'out', 'inout', 'const', 'highp', 'mediump', 'lowp',
    'precise', 'coherent', 'volatile', 'restrict', 'readonly', 'writeonly', 'patch',
})


def _split_top_level(s: str, sep: str) -> list[str]:
    """`s` split at each `sep` that isn't in brackets."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(s):
        if c in '([{': depth += 1
        elif c in ')]}': depth -= 1
        elif c == sep and depth == 0:
            parts.append(s[start:i])
            start = i + 1
    parts.append(s[start:])
    return parts


def _depth(mask: str, pos: int) -> int:
    """How many braces and parentheses are open at `pos`."""
    return sum(mask.count(c, 0, pos) for c in '({') - sum(mask.count(c, 0, pos) for c in ')}')


def _split(line: ShaderSourceLine, count: int) -> tuple[str, str]:
    """A line in two, the second its last `count` characters."""
    at = len(line.data.rstrip('\n')) - count
    return line.data[:at], line.data[at:]


def _is_conditional(code: str, pos: int) -> bool:
    """Whether `pos` is inside an #if."""
    return len(_IF.findall(code, 0, pos)) > len(_ENDIF.findall(code, 0, pos))


def _stmt_end(mask: str, start: int) -> int | None:
    """Where the statement at `start` ends, or None."""
    depth = 0
    for i in range(start, len(mask)):
        c = mask[i]
        if c in '([{': depth += 1
        elif c in ')]}': depth -= 1
        elif c == ';' and depth <= 0: return i
    return None


@lru_cache(maxsize=None)
def param_type_signature(params: str) -> tuple[str, ...] | None:
    """The types in a parameter list, so that overloads differ. None if they can't be told."""
    params = params.strip()
    if not params: return ()

    sigs: list[str] = []
    for part in _split_top_level(params, ','):
        part = part.strip()
        if not part: return None

        consumed = 0
        while (qm := re.match(r'(\w+)\s+', part[consumed:])):
            if qm.group(1) not in _PARAM_QUALIFIER_WORDS: break
            consumed += qm.end()

        if not (tm := re.match(r'([A-Za-z_]\w*)', part[consumed:])):
            return None
        type_name = tm.group(1)
        tail = part[consumed + tm.end():].strip()

        array = ''
        if tail:
            if (nm := re.match(r'[A-Za-z_]\w*\s*(\[[^\]]*\])?$', tail)):
                array = nm.group(1) or ''
            elif (am := re.match(r'(\[[^\]]*\])$', tail)):
                array = am.group(1)
            else:
                return None

        sigs.append(re.sub(r'\s+', '', type_name + array))
    return tuple(sigs)


@dataclass(eq=False)
class FunctionDef:
    module: str
    name: str
    return_type: str
    params: str
    stage: ShaderStage | None

    body: str
    line_start: int
    line_end: int
    line_body: dict[int, ShaderSourceLine]

    guard: str = ''  # if under an #if, a macro that is defined where the function is

    attrs: list[Attribute] = field(default_factory=list)
    config: list[str] = field(default_factory=list)
    iface_refs: list[InterfaceRef] = field(default_factory=list)


@dataclass
class FunctionList:
    items: list[FunctionDef]
    keyed_items: dict[str, list[FunctionDef]]  # more than one if overloaded
    interfaces: InterfaceTable = field(default_factory=InterfaceTable)
    decls: list[TopLevelDecl] = field(default_factory=list)
    externs: list[ExternConst] = field(default_factory=list)

    def __post_init__(self):
        self.starts: list[int] = [fn.line_start for fn in self.items]

    def find_next(self, line: int) -> FunctionDef | None:
        i = bisect.bisect_left(self.starts, line)
        return self.items[i] if i < len(self.items) else None

    def find_within(self, line: int) -> FunctionDef | None:
        i = bisect.bisect_right(self.starts, line) - 1
        if 0 <= i < len(self.items):
            if (fn := self.items[i]).line_start <= line <= fn.line_end:
                return fn
        return None


class FunctionManager:
    @staticmethod
    def extract_funcs(shader_name: str, src: str, src_map: dict[int, ShaderSourceLine]) -> FunctionList:
        funcs: list[FunctionDef] = []
        keyed_funcs: dict[str, list[FunctionDef]] = {}

        # what comments, strings, directives and attributes hold is not a function
        code = mask_comments_and_strings(src)
        mask = mask_directives(code)
        mask = _ATTRIBUTES.sub(lambda m: _NOT_NEWLINE.sub(' ', m.group()), mask)

        search_pos: int = 0
        while match := _NEXT_FUNC.match(mask, search_pos) or FUNC_PATTERN.search(mask, search_pos):
            func_start, header_end = match.start('ret_type'), match.end()

            name = match.group("name")
            ret_type = match.group("ret_type").strip()
            params = match.group("params").strip()

            ret_last_word = ret_type.rsplit(None, 1)[-1] if ret_type else ''
            if ret_last_word in CONTROL_KEYWORDS or name in CONTROL_KEYWORDS:
                search_pos = match.start() + 1
                continue

            line_start = src[:func_start].count('\n') + 1

            def match_brace():
                brace_depth = 1
                for i, chr in enumerate(mask[header_end:], start=header_end):
                    if chr == '{': brace_depth += 1
                    elif chr == '}': brace_depth -= 1
                    if not brace_depth: return i
                raise TlangSyntaxError("Unmatched brace in function", SourceLocation(shader_name, line_start))
            func_end = match_brace() + 1

            line_end = src[:func_end].count('\n') + 1
            line_body = {
                index: src_map.pop(index)
                for index in range(line_start, line_end + 1) if index in src_map
            }

            # its attributes come before it, and are left for AttributeManager
            first, last = line_body[line_start], line_body[line_end]
            before, first.data = _split(first, len(src[func_start:].partition('\n')[0]))
            guard = f'TLANG_IF_{re.sub(r"\W", "_", shader_name)}_{line_start}' if _is_conditional(code, func_start) else ''
            if guard: before += f'\n#define {guard}'
            if before.strip(): src_map[line_start] = ShaderSourceLine(shader_name, before + '\n')

            # what comes after it is the module's, or another function
            rest = len(src[func_end:].partition('\n')[0])
            if after := mask[func_end:func_end + rest].strip():
                if after.startswith('['):
                    raise TlangSyntaxError(
                        "an attribute can't be on the line that a function ends on",
                        SourceLocation(shader_name, line_end),
                    )
                last.data, tail = _split(last, rest)
                last.data += '\n'
                if line_end in src_map: tail = src_map[line_end].data.rstrip('\n') + tail
                src_map[line_end] = ShaderSourceLine(shader_name, tail)

            logger.info("Found function '%s' in %s", name, shader_name)

            fdef = FunctionDef(
                module=shader_name,
                name=name,
                return_type=ret_type,
                params=params,
                stage=None,

                body=src[func_start:func_end],
                line_start=line_start,
                line_end=line_end,
                line_body=line_body,
                guard=guard,
            )
            funcs.append(fdef)

            overloads = keyed_funcs.setdefault(name, [])
            if overloads: logger.info("Function '%s' has %d overloads in %s", name, len(overloads) + 1, shader_name)
            overloads.append(fdef)

            search_pos = func_end

        result = FunctionList(funcs, keyed_funcs)
        result.decls = FunctionManager._extract_top_level_decls(src, code, mask)
        return result

    @staticmethod
    def _extract_top_level_decls(src: str, code: str, mask: str) -> list[TopLevelDecl]:
        """The `const`s and blocks outside every function."""
        def skipped(pos: int) -> bool:
            # in a body or a parameter list, or one of several alternatives
            return _depth(mask, pos) > 0 or _is_conditional(code, pos)

        decls: list[TopLevelDecl] = []

        for m in _BLOCK_RE.finditer(mask):
            if skipped(m.start()): continue
            line = src[:m.start()].count('\n') + 1
            decls.append(TopLevelDecl(kind=m.group(1), name=m.group(2), line=line))

        pos = 0
        while (m := _CONST_RE.search(mask, pos)):
            pos = m.end()
            if skipped(m.start()): continue

            if (end := _stmt_end(mask, m.end())) is None: continue
            stmt = mask[m.end():end]

            if not (tm := re.match(r'\s*([A-Za-z_]\w*)\s+', stmt)): continue
            decl_list_offset = m.end() + tm.end()

            running = 0
            for part in _split_top_level(stmt[tm.end():], ','):
                if (nm := re.match(r'\s*([A-Za-z_]\w*)', part)):
                    name_offset = decl_list_offset + running + nm.start(1)
                    decl_line = src[:name_offset].count('\n') + 1
                    decls.append(TopLevelDecl(kind='const', name=nm.group(1), line=decl_line))
                running += len(part) + 1  # the comma

        return decls
