from types import SimpleNamespace

import pytest

from paperglean.papers import rate


@pytest.fixture(autouse=True)
def source_clock(monkeypatch, request):
    if request.node.get_closest_marker("live"):
        return
    clock = SimpleNamespace(now=100.0, waits=[])

    def sleep(delay):
        clock.waits.append(delay)
        clock.now += delay

    monkeypatch.setattr(rate, "time", SimpleNamespace(time=lambda: clock.now, sleep=sleep))
    return clock


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    for key in (
        "LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL", "EMBED_API_KEY", "EMBED_MODEL",
        "EMBED_BASE_URL", "OPENREVIEW_USERNAME", "OPENREVIEW_PASSWORD", "S2_API_KEY",
        "OPENAI_API_KEY", "OPENAI_BASE_URL", "NCBI_API_KEY", "OPENALEX_API_KEY", "PAPER_FETCH_ORDER",
        "PAPER_FETCH_ORDER_ML", "PAPER_FETCH_ORDER_AI4BIO", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)
    home = tmp_path / "paperglean-home"
    (home / "alice").mkdir(parents=True)
    (home / "shared").mkdir()
    monkeypatch.setenv("PAPERGLEAN_HOME", str(home))
    monkeypatch.setenv("PAPERGLEAN_USER", "alice")
    return home


@pytest.fixture(autouse=True)
def venue_registry():
    """Undo venues, fetchers, pacing services and plugin loads that a test registers."""
    from paperglean.sources import registry
    from paperglean.testing import plugin_scope

    with plugin_scope():
        yield registry
