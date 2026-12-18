# -------------------------------------------------------------
# @file          shader_utils.py
# @author        Priyangkar Ghosh
# @created       2025-06-10
# @description   GLSL's extensions and functions, and finding one's way in its text.
# @license       MIT
# -------------------------------------------------------------

import regex as re

# an apostrophe's string ends with its line, as `#error can't` isn't one
_MASKED = re.compile(
    r'''//[^\n]*|/\*.*?(?:\*/|\Z)|"(?:\\.|[^"\\])*(?:"|\\?\Z)|'(?:\\[^\n]|[^'\\\n])*'?''', re.DOTALL,
)
_DIRECTIVE = re.compile(r'^[ \t]*#(?:\\\n|[^\n])*', re.MULTILINE)
_NOT_NEWLINE = re.compile(r'[^\n]')
_BRACE = re.compile(r'[{}]')


def _blank(match: re.Match) -> str:
    return _NOT_NEWLINE.sub(' ', match.group())


LIST_COUNT = 'count'  # what shaders and Python call a [list]'s count


def list_count(name: str) -> str:
    """The GLSL name of the count of the `[list]` `name`, which shaders write as `name.count`."""
    # drivers reject a name with two underscores together
    return f'tlang_count{name}'


def mask_comments_and_strings(src: str, mask_strings: bool = True) -> str:
    """`src` with its comments and strings blanked, every offset kept.

    `mask_strings=False` blanks only the comments.
    """
    def blank(match: re.Match) -> str:
        keep = not mask_strings and match.group()[0] in '"\''
        return match.group() if keep else _blank(match)

    return _MASKED.sub(blank, src)


def mask_directives(masked: str) -> str:
    """Text masked by `mask_comments_and_strings` with its preprocessor directives blanked too."""
    return _DIRECTIVE.sub(_blank, masked)


def match_brace(masked: str, open_pos: int) -> int | None:
    """Where the brace at `open_pos` closes, or None."""
    depth = 0
    for m in _BRACE.finditer(masked, open_pos):
        depth += 1 if m.group() == '{' else -1
        if not depth: return m.start()
    return None


def split_top_level(masked: str, separator: str) -> list[str]:
    """Text split at each `separator` that isn't in brackets."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(masked):
        if c in '([{': depth += 1
        elif c in ')]}': depth -= 1
        elif c == separator and depth == 0:
            parts.append(masked[start:i])
            start = i + 1
    return [*parts, masked[start:]]


def statement_end(masked: str, start: int) -> int | None:
    """Where the statement at `start` ends, or None."""
    depth = 0
    for i in range(start, len(masked)):
        c = masked[i]
        if c in '([{': depth += 1
        elif c in ')]}': depth -= 1
        elif c == ';' and depth <= 0: return i
    return None


# the names `[extend]` takes for a set of extensions
EXTENSION_GROUPS: dict[str, list[str]] = {
    'vulkan_glsl': [
        'GL_KHR_vulkan_glsl',
    ],
    # NVIDIA has the 64-bit atomics in GL_NV_gpu_shader5, not in GL_NV_shader_atomic_int64: C1115
    'int64': [
        'GL_ARB_gpu_shader_int64',
        'GL_EXT_shader_atomic_int64',
        'GL_KHR_shader_atomic_int64',
        'GL_NV_shader_atomic_int64',
        'GL_NV_gpu_shader5',
    ],
}

_SUBGROUP_EXTENSIONS = {
    f'GL_KHR_shader_subgroup_{name}': re.compile(rf'\b(?:{names})\b') for name, names in {
        'basic': r'subgroup(?:Elect|(?:Memory)?Barrier\w*)|gl_(?:NumSubgroups|Subgroup(?:ID|Size|InvocationID))',
        'vote': 'subgroup(?:All|Any|AllEqual)',
        'ballot': r'subgroup(?:Broadcast(?:First)?|(?:Inverse)?Ballot\w*)|gl_Subgroup\w\wMask',
        'arithmetic': 'subgroup(?:Inclusive|Exclusive)?(?:Add|Mul|Min|Max|And|Or|Xor)',
        'shuffle': 'subgroupShuffle(?:Xor)?',
        'shuffle_relative': 'subgroupShuffle(?:Up|Down)',
        'clustered': r'subgroupClustered\w+',
        'quad': r'subgroupQuad\w+',
    }.items()
}


def subgroup_extensions(src: str) -> list[str]:
    """The extensions that the subgroup functions and variables in `src` need."""
    return [ext for ext, names in _SUBGROUP_EXTENSIONS.items() if 'ubgroup' in src and names.search(src)]


GLSL_FUNCTIONS = frozenset('''
    abs acos acosh all allInvocations allInvocationsEqual any anyInvocation asin asinh atan atanh
    atomicAdd atomicAnd atomicCompSwap atomicCounter atomicCounterAdd atomicCounterAnd
    atomicCounterCompSwap atomicCounterDecrement atomicCounterExchange atomicCounterIncrement
    atomicCounterMax atomicCounterMin atomicCounterOr atomicCounterSubtract atomicCounterXor
    atomicExchange atomicMax atomicMin atomicOr atomicXor barrier bitCount bitfieldExtract
    bitfieldInsert bitfieldReverse ceil clamp cos cosh cross dFdx dFdxCoarse dFdxFine dFdy
    dFdyCoarse dFdyFine degrees determinant distance dot EmitStreamVertex EmitVertex
    EndPrimitive EndStreamPrimitive equal exp exp2 faceforward findLSB findMSB floatBitsToInt
    floatBitsToUint floor fma fract frexp fwidth fwidthCoarse fwidthFine greaterThan
    greaterThanEqual groupMemoryBarrier imageAtomicAdd imageAtomicAnd imageAtomicCompSwap
    imageAtomicExchange imageAtomicMax imageAtomicMin imageAtomicOr imageAtomicXor imageLoad
    imageSamples imageSize imageStore imulExtended intBitsToFloat interpolateAtCentroid
    interpolateAtOffset interpolateAtSample inverse inversesqrt isinf isnan ldexp length
    lessThan lessThanEqual log log2 matrixCompMult max memoryBarrier memoryBarrierAtomicCounter
    memoryBarrierBuffer memoryBarrierImage memoryBarrierShared min mix mod modf normalize not
    notEqual outerProduct packDouble2x32 packHalf2x16 packSnorm2x16 packSnorm4x8 packUnorm2x16
    packUnorm4x8 pow radians reflect refract round roundEven sign sin sinh smoothstep sqrt step
    tan tanh texelFetch texelFetchOffset texture textureGather textureGatherOffset
    textureGatherOffsets textureGrad textureGradOffset textureLod textureLodOffset textureOffset
    textureProj textureProjGrad textureProjGradOffset textureProjLod textureProjLodOffset
    textureProjOffset textureQueryLevels textureQueryLod textureSamples textureSize transpose
    trunc uaddCarry uintBitsToFloat umulExtended unpackDouble2x32 unpackHalf2x16 unpackSnorm2x16
    unpackSnorm4x8 unpackUnorm2x16 unpackUnorm4x8 usubBorrow
'''.split())
