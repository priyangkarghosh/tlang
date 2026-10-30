# -------------------------------------------------------------
# @file          test_glsl_scan_mask.py
# @description   `glsl_scan.mask` against a per-character reference blanking (`_reference`): byte-identical
#                on a synthetic corpus and, when PBD_TREE names a pbd checkout, on every text a
#                GL-free build of that tree masks, and on the tree's final generated GLSL.
# -------------------------------------------------------------

import os
import random
import sys
from pathlib import Path

import pytest

from tlang.compiler import glsl_scan


def _reference(src: str) -> str:
    blank = lambda m: ''.join(c if c == '\n' else ' ' for c in m.group(0))
    return glsl_scan.MASK_PATTERN.sub(blank, src)


CORPUS = [
    '',
    'void main() { x = 1; }',
    '// line comment\nint a; /* block\n spans \r\n lines */ int b;',
    '#version 460 core\n#line 1 "mod"\n  #define X 3\nint y = X; // tail',
    'printf("str with // and /* inside", 1); "esc \\" quote"',
    'unicode: // é中\U0001f600\n/* é\n\U0001f600 */ x',
    '/* unterminated comment\nint z;',
    '\r\n// crlf\r\nint w;\r\n',
]


@pytest.mark.parametrize('src', CORPUS)
def test_mask_matches_reference_on_corpus(src):
    assert glsl_scan.mask(src) == _reference(src)


def test_mask_matches_reference_on_random_text():
    rng = random.Random(1234)
    alphabet = ['/', '*', '"', '\\', '#', '\n', '\r', ' ', '\t', 'a', '{', '}', ';', 'é', '\U0001f600']
    for _ in range(500):
        src = ''.join(rng.choice(alphabet) for _ in range(rng.randint(0, 200)))
        assert glsl_scan.mask(src) == _reference(src)


class _FakeCtx:
    info = {
        'GL_VENDOR': 'test', 'GL_RENDERER': 'test', 'GL_VERSION': 'test',
        'GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS': 16, 'GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS': 16,
        'GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS': 16, 'GL_MAX_GEOMETRY_SHADER_STORAGE_BLOCKS': 16,
        'GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS': 96, 'GL_MAX_UNIFORM_BUFFER_BINDINGS': 84,
        'GL_MAX_COMPUTE_UNIFORM_BLOCKS': 14, 'GL_MAX_VERTEX_UNIFORM_BLOCKS': 14,
        'GL_MAX_FRAGMENT_UNIFORM_BLOCKS': 14, 'GL_MAX_GEOMETRY_UNIFORM_BLOCKS': 14,
        'GL_MAX_TEXTURE_IMAGE_UNITS': 32,
    }


def _pbd_build(tree: Path, monkeypatch, mask_impl) -> tuple[list, list]:
    """GL-free build of a pbd tree's shaders: every masked text and every artifact's final
    GLSL, with `mask_impl` as glsl_scan.mask everywhere it is imported."""
    from tlang.compiler import binding_registry, dead_code, shader as tshader
    from tlang.compiler.shader_manager import ShaderManager

    masked: list[str] = []

    def recording(src):
        masked.append(src)
        return mask_impl(src)

    for module in (glsl_scan, binding_registry, dead_code):
        monkeypatch.setattr(module, 'mask', recording)
    artifacts: list = []
    monkeypatch.setattr(tshader.Shader, '_link_kernel', lambda self, plan: artifacts.append((plan.name, plan.source)))
    monkeypatch.setattr(tshader.Shader, '_link_program', lambda self, plan: artifacts.append(
        (plan.name, sorted((str(k), v) for k, v in plan.sources.items()))))

    sys.path.insert(0, str(tree))
    try:
        from config import ConfigBase, ShaderConstants
        constants = ConfigBase.dict.__func__(ShaderConstants)
    finally:
        sys.path.remove(str(tree))
    ShaderManager(_FakeCtx(), '460 core', str(tree / 'shaders'), constants, strict=False, cache=False)
    return masked, artifacts


@pytest.mark.skipif(not os.environ.get('PBD_TREE'), reason='PBD_TREE names a pbd checkout to check against')
def test_mask_byte_identical_on_the_pbd_shader_tree(monkeypatch):
    tree = Path(os.environ['PBD_TREE'])
    fast = glsl_scan.mask
    masked, new_artifacts = _pbd_build(tree, monkeypatch, fast)
    assert len(masked) > 100 and len(new_artifacts) > 100
    for src in masked:
        assert fast(src) == _reference(src)
    monkeypatch.undo()
    _, old_artifacts = _pbd_build(tree, monkeypatch, _reference)
    assert new_artifacts == old_artifacts
