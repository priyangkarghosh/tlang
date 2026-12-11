# -------------------------------------------------------------
# @file          conftest.py
# @description   Fixtures of the suite. Only a test that asks for `gl_ctx` needs a GPU, and is
#                skipped without one.
# -------------------------------------------------------------

import pytest


@pytest.fixture(scope="session")
def gl_ctx():
    """A standalone GL context, which every test shares."""
    moderngl = pytest.importorskip("moderngl")
    try:
        ctx = moderngl.create_context(require=430, standalone=True)
    except Exception as exc:
        pytest.skip(f"Could not create a standalone GL context: {exc}")

    yield ctx
    ctx.release()


@pytest.fixture
def make_shader_dir(tmp_path):
    """Writes {path: source} to a folder."""

    def _make(files: dict) -> "object":
        for rel_path, content in files.items():
            p = tmp_path / rel_path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        return tmp_path

    return _make


@pytest.fixture
def build_manager(gl_ctx):
    """Makes a `ShaderManager` in the shared context."""

    def _build(dir_path, constants=None, strict=True, version="430 core", keep_sources=False):
        from tlang import ShaderManager

        return ShaderManager(
            ctx=gl_ctx,
            version=version,
            dir=str(dir_path),
            constants=constants or {},
            strict=strict,
            keep_sources=keep_sources,
        )

    return _build


@pytest.fixture(autouse=True)
def _isolated_build_cache(tmp_path_factory, monkeypatch):
    """Gives each test a cache of its own."""
    from tlang.compiler.build_cache import BuildCache

    BuildCache.clear_memo()
    monkeypatch.setenv("TLANG_CACHE_DIR", str(tmp_path_factory.mktemp("tlang-cache")))
    monkeypatch.delenv("TLANG_CACHE", raising=False)
    yield
    BuildCache.clear_memo()
