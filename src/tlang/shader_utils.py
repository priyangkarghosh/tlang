# -------------------------------------------------------------
# @file          shader_utils.py
# @author        Priyangkar Ghosh
# @created       2025-06-10
# @description   Extension-group constants plus comment/string-aware text-scanning helpers
#                shared by the attribute and function extraction passes.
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


# Tlang-defined convenience aliases for `#extension` sets, expanded by
# [extend(...)]/[require(...)] (see ShaderProcessor._process_global_attrs). Each
# group name below is a single token a shader can request; the listed GL
# extensions are what actually gets emitted as `#extension ... : enable/require`
# lines. Keeping the exact membership documented here means "I asked for group X
# and feature Y doesn't resolve" is a debuggable statement instead of a driver
# mystery -- see the int64 group's comment below for the case that prompted this.
EXTENSION_GROUPS: dict[str, list[str]] = {
    'vulkan_glsl': [
        'GL_KHR_vulkan_glsl',
    ],
    # NVIDIA gates the 64-bit atomic builtin overloads (e.g. atomicCompSwap on a
    # uint64_t/u64vec2 in an SSBO) behind GL_NV_gpu_shader5 -- its int64 *type*
    # extension -- not behind GL_NV_shader_atomic_int64, despite the name.
    # Verified empirically (RTX 3090, NVIDIA 616.64, GL 4.6): with GL_NV_gpu_shader5
    # absent, atomicCompSwap(uint64_t, u64vec2) fails to compile with
    # "error C1115: unable to find compatible overloaded function", which reads
    # like a hardware limitation but isn't. Do not remove this as a "duplicate"
    # of GL_ARB_gpu_shader_int64.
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

