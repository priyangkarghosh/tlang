# -------------------------------------------------------------
# @file          test_docs.py
# @description   The docs, the examples and the editor grammar match the code.
# -------------------------------------------------------------

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import moderngl
import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = [
    *ROOT.glob('*.md'),
    *(p for folder in ('docs', 'plugins', 'editors') for p in (ROOT / folder).rglob('*.md')),
]


@pytest.mark.parametrize('path', DOCS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_links_lead_somewhere(path):
    targets = re.findall(r'\]\(([^)#\s]+)', path.read_text(encoding='utf-8'))
    missing = [t for t in targets if '://' not in t and not (path.parent / t).exists()]
    assert not missing


def test_the_attribute_tables_are_current():
    spec = importlib.util.spec_from_file_location('gen', ROOT / 'scripts' / 'gen_attribute_docs.py')
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    for path, text in gen.render().items():
        assert path.read_text(encoding='utf-8') == text, 'run scripts/gen_attribute_docs.py'


def test_every_manifest_has_the_same_version():
    project = (ROOT / 'pyproject.toml').read_text(encoding='utf-8')
    plugin = json.loads((ROOT / 'plugins/tlang/.claude-plugin/plugin.json').read_text('utf-8'))
    market = json.loads((ROOT / '.claude-plugin/marketplace.json').read_text('utf-8'))
    version = re.search(r'^version = "(.+)"', project, re.M).group(1)
    assert plugin['version'] == market['plugins'][0]['version'] == version


def grammar_pattern(name: str) -> re.Pattern:
    path = ROOT / 'editors/vscode-tlang/syntaxes/tlang.tmLanguage.json'
    return re.compile(json.loads(path.read_text('utf-8'))['repository'][name]['match'])


@pytest.mark.parametrize('name, words', [
    ('types', 'vec3 ivec2 dmat3x4 mat4 sampler2D usampler2DArray uimage2DArray image2DMS float16_t'),
    ('builtin-functions', 'frexp( fma( umulExtended( printf( subgroupAdd( atomicCounterIncrement('),
    ('builtin-variables', 'gl_VertexID gl_BaseInstance gl_DrawID gl_HelperInvocation'),
])
def test_the_grammar_knows(name, words):
    pattern = grammar_pattern(name)
    assert [w for w in words.split() if not pattern.match(w)] == []


@pytest.mark.parametrize('name, words', [
    ('types', 'vector matrix sampler my_vec3'), ('builtin-functions', 'frexp printf2( myfma('),
])
def test_the_grammar_leaves_alone(name, words):
    pattern = grammar_pattern(name)
    assert [w for w in words.split() if pattern.match(w)] == []


@pytest.mark.gl
def test_the_smoke_example_passes(gl_ctx):
    env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src')}
    script = ROOT / 'examples' / 'smoke.py'
    run = subprocess.run([sys.executable, script], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr


@pytest.mark.gl
def test_the_readme_example_runs(gl_ctx, tmp_path, monkeypatch):
    # the tests' context is older than the README's
    text = (ROOT / 'README.md').read_text(encoding='utf-8').replace('460 core', '430 core')

    (tmp_path / 'shaders').mkdir()
    for block in re.findall(r'```glsl\n(.*?)```', text, re.S):
        name = re.match(r'// shaders/(\S+)', block).group(1)
        (tmp_path / 'shaders' / name).write_text(block, encoding='utf-8')

    monkeypatch.setattr(moderngl, 'create_context', lambda **_: gl_ctx)
    target = gl_ctx.framebuffer([gl_ctx.texture((8, 8), 4)])
    target.use()

    # shader folders are found from the file that names them
    code = '\n'.join(re.findall(r'```python\n(.*?)```', text, re.S))
    exec(compile(code, str(tmp_path / 'main.py'), 'exec'), {})
    assert target.read(components=4) != bytes(8 * 8 * 4)
