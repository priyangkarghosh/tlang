# -------------------------------------------------------------
# @file          shader_utils.py
# @author        Priyangkar Ghosh
# @created       2025-06-10
# @description   Extension groups, and blanking the comments and strings of a text.
# @license       MIT
# -------------------------------------------------------------

import regex as re

# an apostrophe's string ends with its line, as `#error can't` isn't one
_MASKED = re.compile(
    r'''//[^\n]*|/\*.*?(?:\*/|\Z)|"(?:\\.|[^"\\])*(?:"|\\?\Z)|'(?:\\[^\n]|[^'\\\n])*'?''', re.DOTALL,
)
_DIRECTIVE = re.compile(r'^[ \t]*#(?:\\\n|[^\n])*', re.MULTILINE)
_NOT_NEWLINE = re.compile(r'[^\n]')


def _blank(match: re.Match) -> str:
    return _NOT_NEWLINE.sub(' ', match.group())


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


# the names `[extend]` and `[require]` take for a set of extensions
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
    'subgroup': [
        'GL_KHR_shader_subgroup_basic',
        'GL_KHR_shader_subgroup_vote',
        'GL_KHR_shader_subgroup_ballot',
        'GL_KHR_shader_subgroup_arithmetic',
    ],
    'subgroup_all': [
        'GL_KHR_shader_subgroup_basic',
        'GL_KHR_shader_subgroup_vote',
        'GL_KHR_shader_subgroup_ballot',
        'GL_KHR_shader_subgroup_arithmetic',
        'GL_KHR_shader_subgroup_shuffle',
        'GL_KHR_shader_subgroup_shuffle_relative',
        'GL_KHR_shader_subgroup_clustered',
        'GL_KHR_shader_subgroup_quad',
    ],
}

