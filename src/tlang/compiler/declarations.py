# -------------------------------------------------------------
# @file          declarations.py
# @description   Rewrites buffer, uniform block, sampler and image declarations into the one
#                form the later passes look for.
# @license       MIT
# -------------------------------------------------------------

import regex as re

from tlang.compiler.binding_registry import BUFFER_QUALIFIER, IMAGE_TYPE_ALT, SAMPLER_TYPE_ALT
from tlang.compiler.glsl_scan import mask
from tlang.errors import SourceLocation, TlangBindingError

_PRECISION = ('highp', 'mediump', 'lowp')
_QUALIFIER = rf'(?:{BUFFER_QUALIFIER}|{"|".join(_PRECISION)})'
_BLOCK = re.compile(r'\b(buffer|uniform)\s+\w+\s*\{')
_OPAQUE = re.compile(rf'\buniform\s+((?:{_QUALIFIER}\s+)*)({SAMPLER_TYPE_ALT}|{IMAGE_TYPE_ALT})\s+([^;{{}}()]+);')
_BEFORE = re.compile(rf'(?<!\w)(?:layout\s*\([^)]*\)\s*|{_QUALIFIER}\s+)+$')
_LAYOUT = re.compile(r'layout\s*\(([^)]*)\)')
_BINDING = re.compile(r'\blayout\s*\([^)]*\bbinding\s*=\s*+(?!\d+\s*[,)])([^,)]+)')
_CONSTANT = r'(?m)^[ \t]*(?:#[ \t]*define[ \t]+{0}[ \t]+|const\s+u?int\s+{0}\s*=\s*)(\d+)u?\s*(?:;|$)'
_WINDOW = 300  # how far back a declaration's qualifiers may start


def _splice(src: str, edits: list[tuple[int, int, str]]) -> str:
    out, cursor = [], 0
    for start, end, text in sorted(edits):
        out += src[cursor:start], text, '\n' * (src.count('\n', start, end) - text.count('\n'))
        cursor = end
    return ''.join(out) + src[cursor:]


def _before(masked: str, pos: int) -> tuple[int, str, str]:
    """Where the qualifiers that end at `pos` start, the arguments of their layouts, and the rest."""
    if (m := _BEFORE.search(masked, max(0, pos - _WINDOW), pos)) is None: return pos, '', ''
    layout = ', '.join(text.strip() for text in _LAYOUT.findall(m.group()))
    return m.start(), layout, ' '.join(_LAYOUT.sub(' ', m.group()).split())


def resolve_bindings(src: str, module: str) -> str:
    """`src` with each `binding = NAME` the number NAME is defined as."""
    edits: list[tuple[int, int, str]] = []
    for m in _BINDING.finditer(mask(src)):
        name = m.group(1).strip()
        value = re.search(_CONSTANT.format(name), src) if name.isidentifier() else None
        if value is None:
            raise TlangBindingError(f"'binding = {name}': a binding is a number, or a name defined as one",
                                    SourceLocation(module))
        edits.append((*m.span(1), value.group(1)))
    return _splice(src, edits)


def normalize_declarations(src: str) -> str:
    """Each block as `layout(...) qualifiers buffer Name {`, each sampler and image as
    `layout(...) uniform qualifiers type name;`.
    """
    masked = mask(src)
    edits: list[tuple[int, int, str]] = []
    for m in _BLOCK.finditer(masked):
        start, layout, qualifiers = _before(masked, m.start())
        text = f'layout({layout}) {qualifiers} '.replace('  ', ' ')
        # an empty layout isn't GLSL, but the binding goes in it
        if src[start:m.start()].split() != text.split(): edits.append((start, m.start(), text))

    for m in _OPAQUE.finditer(masked):
        start, layout, before = _before(masked, m.start())
        inner, kind, names = m.groups()
        found = [q for q in f'{before} {inner}'.split() if q not in _PRECISION]  # desktop GL ignores precision
        ordered = re.match(r'layout|$', masked[start:m.start()]) is not None
        if ordered and ',' not in names and found == f'{before} {inner}'.split(): continue
        qualifiers = ' '.join(found)
        head = f'layout({layout}) ' if layout else ''
        edits.append((start, m.end(), ' '.join(
            ' '.join(f'{head}uniform {qualifiers} {kind} {name.strip()};'.split()) for name in names.split(',')
        )))
    return _splice(src, edits) if edits else src
