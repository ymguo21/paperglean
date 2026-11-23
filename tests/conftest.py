import pytest


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    for key in (
        "LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL", "EMBED_API_KEY", "EMBED_MODEL",
        "EMBED_BASE_URL", "OPENREVIEW_USERNAME", "OPENREVIEW_PASSWORD", "S2_API_KEY",
        "OPENAI_API_KEY", "OPENAI_BASE_URL", "NCBI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    home = tmp_path / "paperglean-home"
    (home / "alice").mkdir(parents=True)
    (home / "shared").mkdir()
    monkeypatch.setenv("PAPERGLEAN_HOME", str(home))
    monkeypatch.setenv("PAPERGLEAN_USER", "alice")
    return home
