# -------------------------------------------------------------
# @file          glsl_scan.py
# @author        Priyangkar Ghosh
# @created       2025-07-13
# @description   Scans generated GLSL: masking, braces, statements and macros.
# @license       MIT
# -------------------------------------------------------------

import logging
from collections import Counter
from collections.abc import Iterable, Iterator
from functools import lru_cache

import regex as re

from tlang.errors import SourceLocation
from tlang.frontend.function_manager import CONTROL_KEYWORDS, FUNC_PATTERN
from tlang.shader_utils import mask_comments_and_strings, match_brace, split_top_level

logger = logging.getLogger(__name__)

# unlike shader_utils' mask, this blanks directives, which a .tlang file has attributes among
MASK_PATTERN = re.compile(
    r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|^[ \t]*#(?:[^\n\\/]++|\\\n|//[^\n]*|/\*.*?\*/|[^\n])*+',
    re.DOTALL | re.MULTILINE,
)

FIELD_QUALIFIER_WORDS = frozenset({
    "highp", "mediump", "lowp",
    "readonly", "writeonly", "coherent", "volatile", "restrict", "const",
})


@lru_cache(maxsize=16)  # most passes leave the text as it was
def mask(src: str) -> str:
    """`src` with its comments, strings and directives blanked, every offset kept."""
    return MASK_PATTERN.sub(_blank, src)


def code_only(src: str) -> str:
    """What decides the program that `src` compiles to: no comments, #lines or spacing."""
    if '__LINE__' in src or '__FILE__' in src: return src
    lines = (' '.join(line.split()) for line in mask_comments_and_strings(src).splitlines())
    return '\n'.join(line for line in lines if line and not _LINE_DIRECTIVE.match(line))


_LINE_DIRECTIVE = re.compile(r'#\s*line\b')
_NOT_NEWLINE = re.compile(r'[^\n]')
_WORD = re.compile(r'\w+')
_BRACKET = re.compile(r'[][(){}]')
_LINE = re.compile(r'^#line\s+(\d+)\s+"([^"]*)"', re.MULTILINE)


def _blank(match: re.Match) -> str:
    text = match.group(0)
    if '\n' not in text: return ' ' * len(text)
    return _NOT_NEWLINE.sub(' ', text)


DEFINE = re.compile(r'^[ \t]*#[ \t]*define[ \t]+(\w+)((?:\\\n|[^\n])*)', re.MULTILINE)


def macro_bodies(src: str) -> dict[str, str]:
    """Each macro `src` defines, and its text after the name. Several definitions are joined."""
    bodies: dict[str, str] = {}
    for m in DEFINE.finditer(src):
        bodies[m.group(1)] = bodies.get(m.group(1), '') + ' ' + m.group(2)
    return bodies


def used_macros(src: str, masked: str) -> str:
    """The text of the macros that `masked`, or another such macro, names."""
    bodies, text = macro_bodies(src), masked
    used: list[str] = []
    while bodies and (names := words(text).keys() & bodies.keys()):
        text = ' '.join(bodies.pop(name) for name in names)
        used.append(text)
    return ' '.join(used)


def words(text: str) -> Counter[str]:
    """How often each word is in `text`."""
    return Counter(_WORD.findall(text))


def match_bracket(text: str, open_pos: int) -> int | None:
    """Where the bracket of any kind at `open_pos` closes, or None."""
    depth = 0
    for m in _BRACKET.finditer(text, open_pos):
        depth += 1 if m.group() in '([{' else -1
        if not depth: return m.start()
    return None


def source_location(src: str, pos: int, module: str) -> SourceLocation:
    """Where the text at `pos` is from. Where no #line says, it's `module`."""
    at = pos
    while (at := src.rfind('#line', 0, at)) >= 0:
        if m := _LINE.match(src, at):
            return SourceLocation(m.group(2), int(m.group(1)) + src.count('\n', m.end(), pos) - 1)
    return SourceLocation(module, src.count('\n', 0, pos) + 1)


def splice(src: str, edits: Iterable[tuple[int, int, str]]) -> str:
    """`src` with the text from one place to another replaced, keeping its newlines."""
    out, cursor = [], 0
    for start, end, text in sorted(edits):
        out += src[cursor:start], text, '\n' * (src.count('\n', start, end) - text.count('\n'))
        cursor = end
    return ''.join(out) + src[cursor:]


def statements(body: str) -> list[str]:
    """The statements of a block's body. A struct defined in it stays in one."""
    return split_top_level(body, ';')[:-1]


def declarator_names(decl_list: str) -> list[str]:
    """The names in a list of declarators: `highp uint a[], b` has a and b."""
    names = []
    for segment in decl_list.split(','):
        segment = re.sub(r'\[[^\]]*\]', '', segment).split('=')[0]
        words = [w for w in segment.split() if w not in FIELD_QUALIFIER_WORDS]
        if (ids := re.findall(r'[A-Za-z_]\w*', ' '.join(words))):
            names.append(ids[-1])
    return names


def statement_field_names(stmt: str) -> list[str]:
    """The fields a statement of a block declares. A struct's own members aren't among them."""
    stmt = stmt.strip()
    if not stmt: return []
    if (brace := stmt.find('{')) == -1:
        return declarator_names(stmt)
    close = match_brace(stmt, brace)
    return declarator_names(stmt[close + 1:]) if close is not None else []


def function_spans(masked: str) -> list[tuple[str, int, int, int, int]] | None:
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
            logger.warning("unbalanced braces in function '%s' -- keeping everything.", name)
            return None

        spans.append((name, def_start, close_brace + 1, open_brace + 1, close_brace))
        pos = close_brace + 1

    return spans


# a type, or the comma after a declarator
_BEFORE_NAME = re.compile(r'(?:([A-Za-z_]\w*)(?:\s*\[[^\]]*\])*\s+|,\s*)$')
_STATEMENTS = frozenset({'return', 'case', 'else', 'do'})
_COMMA = re.compile(r'\s*,')
_DECLARES = re.compile(r'\s*(?:layout\s*\([^)]*\)\s*)?([A-Za-z_]\w*)(?:\s*\[[^\]]*\])*\s+[A-Za-z_]')


def _is_declaration(masked: str, end: int) -> bool:
    """Whether the statement that `end` is in declares variables, and so what comes after its commas."""
    depth, start = 0, end
    while start:
        char = masked[start - 1]
        # the end of a block, or of a list of values that a comma follows
        if char in ')]' or char == '}' and (depth or _COMMA.match(masked, start)): depth += 1
        elif char in '([{' and depth: depth -= 1
        elif not depth and char in ';{}(': break
        start -= 1
    m = _DECLARES.match(masked, start, end)
    return m is not None and m.group(1) not in _STATEMENTS


def redeclared(masked: str, names: Iterable[str]) -> Iterator[tuple[str, int]]:
    """Where a name of `names` is declared as a variable or a parameter."""
    for m in re.finditer(rf'(?<![\w.])({"|".join(names)})\s*(?:\[[^\]]*\]\s*)*([=;,)])', masked):
        before = _BEFORE_NAME.search(masked, max(0, m.start() - 80), m.start())
        if before is None: continue
        if before.group(1): is_declared = before.group(1) not in _STATEMENTS
        else: is_declared = m.group(2) in '=;' and _is_declaration(masked, before.start())
        if is_declared: yield m.group(1), m.start()
