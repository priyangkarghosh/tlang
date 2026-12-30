# -------------------------------------------------------------
# @file          declarations.py
# @description   Finds the declarations of blocks, samplers, images and counters, and rewrites
#                them into the one form the patterns here match.
# @license       MIT
# -------------------------------------------------------------

import regex as re

from tlang.compiler.glsl_scan import mask, splice
from tlang.errors import SourceLocation, TlangBindingError

BUFFER_QUALIFIER = r'(?:readonly|writeonly|coherent|volatile|restrict)'


def _block_pattern(keyword: str) -> re.Pattern:
    """A block up to its '{', with the layout's arguments, the qualifiers and the name."""
    return re.compile(
        rf'layout\s*\(\s*([^)]*?)\s*\)\s*((?:{BUFFER_QUALIFIER}\s+)*){keyword}\s+(\w+)\s*{{',
    )


def _any_of(*names: str) -> str:
    return '|'.join(sorted(set(names), key=len, reverse=True))


def _opaque_pattern(types: str) -> re.Pattern:
    """A uniform of one of the types, with its type and name."""
    return re.compile(
        rf'\buniform\s+(?:{BUFFER_QUALIFIER}\s+)*({types})\s+(\w+)\s*(?:\[[^\]]*\])?\s*;',
    )


_DIMS = (
    '1D', '2D', '3D', 'Cube', '1DArray', '2DArray', 'CubeArray', '2DMS', '2DMSArray', 'Buffer',
    '2DRect',
)
_SHADOW_DIMS = ('1D', '2D', 'Cube', '1DArray', '2DArray', 'CubeArray', '2DRect')
_SAMPLER_TYPES = _any_of(
    *(f'{prefix}sampler{dim}' for prefix in ('', 'i', 'u') for dim in _DIMS),
    *(f'sampler{dim}Shadow' for dim in _SHADOW_DIMS),
)
_IMAGE_TYPES = _any_of(*(f'{prefix}image{dim}' for prefix in ('', 'i', 'u') for dim in _DIMS))

# the form that normalize_declarations gives each declaration
BLOCK_PATTERN = {keyword: _block_pattern(keyword) for keyword in ('buffer', 'uniform')}
OPAQUE_PATTERN = {
    'texture': _opaque_pattern(_SAMPLER_TYPES), 'image': _opaque_pattern(_IMAGE_TYPES),
}
ATOMIC_COUNTER_PATTERN = re.compile(r'\buniform\s+atomic_uint\s+(\w+)\s*(?:\[([^\]]*)\])?\s*;')

# what may come before the last two. One pattern for both parts took 60 times as long
OPAQUE_PREFIX_PATTERN = re.compile(rf'layout\s*\(\s*([^)]*)\s*\)\s*(?:{BUFFER_QUALIFIER}\s+)*$')

BINDING_PATTERN = re.compile(r'\bbinding\s*=\s*(\d+)\b')
OFFSET_PATTERN = re.compile(r'\boffset\s*=\s*(\d+)\b')

_PRECISION = ('highp', 'mediump', 'lowp')
_QUALIFIER = rf'(?:{BUFFER_QUALIFIER}|{"|".join(_PRECISION)})'
_BLOCK = re.compile(r'\b(buffer|uniform)\s+\w+\s*\{')
_OPAQUE = re.compile(rf'\buniform\s+((?:{_QUALIFIER}\s+)*)({_SAMPLER_TYPES}|{_IMAGE_TYPES})\s+([^;{{}}()]+);')
_BEFORE = re.compile(rf'(?<!\w)(?:layout\s*\([^)]*\)\s*|{_QUALIFIER}\s+)+$')
_LAYOUT = re.compile(r'layout\s*\(([^)]*)\)')
_BINDING = re.compile(r'\blayout\s*\([^)]*\bbinding\s*=\s*+(?!\d+\s*[,)])([^,)]+)')
_CONSTANT = r'(?m)^[ \t]*(?:#[ \t]*define[ \t]+{0}[ \t]+|const\s+u?int\s+{0}\s*=\s*)(\d+)u?\s*(?:;|$)'
_LISTED = re.compile(
    rf'\buniform\s+(?:{_QUALIFIER}\s+)*(\w+)\s*((?:\[[^\]]*\]\s*)*)(?<!\w)(\w[^;{{}}=]*(?:=[^;]*)?);')
_NAME = re.compile(r'\s*(\w+)\s*((?:\[[^\]]*\]\s*)*)(?:=|$)')
_IN_BRACKETS = re.compile(r'\((?:[^()]|(?R))*\)|\{(?:[^{}]|(?R))*\}')
_WINDOW = 300  # how far back a declaration's qualifiers may start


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
    return splice(src, edits)


def counter_lengths(src: str, artifact: str) -> dict[str, int]:
    """How many counters each `atomic_uint` in `src` is: 1, or an array's length."""
    lengths: dict[str, int] = {}
    for m in ATOMIC_COUNTER_PATTERN.finditer(mask(src)):
        size = '1' if m[2] is None else m[2].strip().rstrip('uU')
        if size.isidentifier() and (value := re.search(_CONSTANT.format(size), src)): size = value[1]
        if not size.isdecimal():
            raise TlangBindingError(f"atomic counter '{m[1]}[{m[2]}]': an array's length is a number, or a "
                                    f"name defined as one", SourceLocation(artifact))
        lengths[m[1]] = int(size)
    return lengths


def list_uniforms(src: str) -> dict[str, str]:
    """The GLSL type of each uniform that `src` declares outside blocks, used or not."""
    found: dict[str, str] = {}
    for m in _LISTED.finditer(mask(src)):
        kind, sizes, names = m.groups()
        # a default's own commas are in brackets
        for name in _IN_BRACKETS.sub('', names).split(','):
            if (one := _NAME.match(name)) is None: continue
            found[one[1]] = kind + ''.join((sizes + one[2]).split())
    return found


def is_opaque(type_name: str) -> bool:
    """Whether a uniform of the type is a texture, an image or a counter, and not a value."""
    return re.match(rf'(?:{_SAMPLER_TYPES}|{_IMAGE_TYPES}|atomic_uint)\b', type_name) is not None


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
    return splice(src, edits) if edits else src
