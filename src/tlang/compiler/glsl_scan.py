# -------------------------------------------------------------
# @file          glsl_scan.py
# @author        Priyangkar Ghosh
# @created       2025-07-13
# @description   Scans generated GLSL: masking, braces, statements and macros.
# @license       MIT
# -------------------------------------------------------------

from functools import lru_cache

import regex as re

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


_NOT_NEWLINE = re.compile(r'[^\n]')


def _blank(match: re.Match) -> str:
    text = match.group(0)
    if '\n' not in text: return ' ' * len(text)
    return _NOT_NEWLINE.sub(' ', text)


_DEFINE = re.compile(r'^[ \t]*#[ \t]*define[ \t]+(\w+)((?:\\\n|[^\n])*)', re.MULTILINE)


def macro_bodies(src: str) -> dict[str, str]:
    """Each macro `src` defines, and its text after the name. Several definitions are joined."""
    bodies: dict[str, str] = {}
    for m in _DEFINE.finditer(src):
        bodies[m.group(1)] = bodies.get(m.group(1), '') + ' ' + m.group(2)
    return bodies


def used_macros(src: str, masked: str) -> str:
    """The text of the macros that `masked`, or another such macro, names."""
    bodies, text = macro_bodies(src), masked
    used: list[str] = []
    while (names := [name for name in bodies if re.search(rf'\b{name}\b', text)]):
        text = ' '.join(bodies.pop(name) for name in names)
        used.append(text)
    return ' '.join(used)


def match_brace(text: str, open_pos: int) -> int | None:
    """Where the brace at `open_pos` closes, or None."""
    depth = 0
    for i in range(open_pos, len(text)):
        if text[i] == '{': depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0: return i
    return None


def split_top_level(body: str) -> list[str]:
    """The statements of a block's body. A struct defined in it stays in one."""
    stmts, depth, start = [], 0, 0
    for i, c in enumerate(body):
        if c == '{': depth += 1
        elif c == '}': depth -= 1
        elif c == ';' and depth == 0:
            stmts.append(body[start:i])
            start = i + 1
    return stmts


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
