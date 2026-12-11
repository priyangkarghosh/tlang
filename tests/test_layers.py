# -------------------------------------------------------------
# @file          test_layers.py
# @description   The import rule of docs/architecture.md: compiler -> frontend -> leaves, and
#                runtime takes nothing of the other two.
# -------------------------------------------------------------

import ast
from pathlib import Path

import pytest

import tlang

ROOT = Path(tlang.__file__).parent


@pytest.mark.parametrize('layer, barred', [
    ('runtime', ('compiler', 'frontend')), ('frontend', ('compiler', 'runtime')),
])
def test_imports_run_one_way(layer, barred):
    for path in (ROOT / layer).glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            names = [node.module or ''] if isinstance(node, ast.ImportFrom) else \
                [a.name for a in node.names] if isinstance(node, ast.Import) else []
            for name in names:
                assert not any(name.startswith(f'tlang.{b}') for b in barred), path.name


def test_the_suite_tests_this_checkout():
    # an editable install elsewhere would otherwise be what every test runs
    assert ROOT == Path(__file__).resolve().parent.parent / 'src' / 'tlang'
