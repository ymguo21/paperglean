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
    """Undo venues, pacing services and plugin loads that a test registers."""
    from paperglean.papers import plugins
    from paperglean.sources import registry

    before = {spec.id: spec for spec in registry.venues()}
    services = {name: value for name, value in rate.SERVICES.items()}
    hosts = dict(rate._SERVICE_BY_HOST)
    yield registry
    for spec in registry.venues():
        if before.get(spec.id) is not spec:
            registry.unregister(spec.id)
    for venue_id, spec in before.items():
        if registry.get(venue_id) is None:
            registry.register(spec)
    rate.SERVICES.clear()
    rate.SERVICES.update(services)
    rate._SERVICE_BY_HOST.clear()
    rate._SERVICE_BY_HOST.update(hosts)
    registry._plugin_errors.clear()
    plugins._loaded.clear()


@pytest.fixture(autouse=True)
def embedding_providers():
    """Undo embedding providers that a test or a loaded plugin registers."""
    from paperglean.embed import registry

    before = dict(registry._providers) if registry._builtins_loaded else None
    yield registry
    if before is None:
        before = {provider.name: provider for provider in registry.providers() if provider.origin == "builtin"}
    registry._providers.clear()
    registry._providers.update(before)
