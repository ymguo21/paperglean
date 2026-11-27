import json
import logging
import textwrap
from dataclasses import replace
from datetime import date
from pathlib import Path

import httpx
import numpy as np
import pytest
import respx
import yaml

from paperglean import check, cli
from paperglean.config import ConfigError, load_settings
from paperglean.discovery import _stable_ids
from paperglean.embed import create_embedding_client, registry
from paperglean.embed.google import GoogleEmbeddingClient
from paperglean.embed.openai import OpenAIEmbeddingClient
from paperglean.embed.registry import EmbeddingContext, EmbeddingProvider, embedding_provider
from paperglean.embed.service import describe_backlog, embed_pending, embedding_backlog
from paperglean.models import Bucket, SourceRecord, Status
from paperglean.paths import REPO_ROOT, RESOURCES, shared_paths, user_paths
from paperglean.plugin import HttpEmbeddingClient
from paperglean.sources import registry as venue_registry
from paperglean.store.db import Database, encode_vector

GOOGLE_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents"
TEI_URL = "http://localhost:8080/embed"


def _user_settings(text: str) -> None:
    user_paths().user_settings.write_text(textwrap.dedent(text))


def _plugins(**files: str) -> Path:
    directory = shared_paths().plugins
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (directory / f"{name}.py").write_text(textwrap.dedent(text))
    return directory


class FixedClient:
    """Returns unnormalised vectors, as a careless plugin might."""

    def __init__(self, dimensions: int, scale: float = 5.0):
        self.dimensions = dimensions
        self.scale = scale
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        rows = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        rows[:, 0] = self.scale
        return rows


def _paper(db: Database, index: int) -> int:
    return db.upsert_paper(SourceRecord(
        title=f"Title {index}", abstract=f"Abstract {index}", authors=(), paper_date=date(2026, 11, 21),
        bucket=Bucket.ARXIV, source="arxiv", source_id=f"2611.{index:05d}", url=f"https://example.org/{index}",
    ))


# Registry


def test_builtins_are_registered_providers():
    assert registry.names()[:2] == ["google", "openai"]
    google = registry.get("google")
    assert google.origin == "builtin" and google.requires_api_key(_context()) is True
    openai = registry.get("openai")
    assert openai.requires_api_key(_context()) is True
    assert openai.requires_api_key(_context(base_url="http://localhost:11434/v1")) is False


def _context(**changes) -> EmbeddingContext:
    return EmbeddingContext(**{"provider": "x", "model": "m", "dimensions": 2, **changes})


def test_register_rejects_duplicates_and_malformed_names():
    with pytest.raises(ValueError, match=r"'google' is already registered \(built-in\)"):
        registry.register(EmbeddingProvider(name="google", factory=lambda ctx: None))
    for name in ("Upper", "1st", "has-dash", "", None):
        with pytest.raises(ValueError, match="Invalid embedding provider name"):
            registry.register(EmbeddingProvider(name=name, factory=lambda ctx: None))
    with pytest.raises(ValueError, match="needs a factory"):
        registry.register(EmbeddingProvider(name="nofactory", factory=None))
    with pytest.raises(ValueError, match="tuple of option names"):
        registry.register(EmbeddingProvider(name="badopts", factory=lambda ctx: None, vector_options="salt"))

    @embedding_provider("mine")
    def create(ctx):
        return FixedClient(ctx.dimensions)

    assert registry.get("mine").origin == __file__
    with pytest.raises(ValueError, match=rf"'mine' is already registered \(plugin {__file__}\)"):
        embedding_provider("mine")(create)
    assert registry.unregister("mine").factory is create
    assert registry.get("mine") is None


def test_space_labels_keep_builtin_names_and_separate_everything_else():
    google, openai = registry.get("google"), registry.get("openai")
    model = "gemini-embedding-001"
    assert google.space(model, google.validate_options({})) == model
    clustering = google.validate_options({"task_type": "CLUSTERING"})
    assert google.space(model, clustering) == f"{model} (task_type=CLUSTERING)"
    assert openai.space("m", openai.validate_options({"send_dimensions": False})) == "m"
    extra = openai.validate_options({"extra_body": {"task": "classification", "b": 1}})
    assert openai.space("m", extra) == 'm (extra_body={"b": 1, "task": "classification"})'
    plugin = registry.register(EmbeddingProvider(name="other", factory=lambda ctx: None, origin="/x/other.py"))
    assert plugin.space("gemini-embedding-001", {}) == "other:gemini-embedding-001"


# Settings


def test_existing_settings_keep_identical_requests_and_storage(monkeypatch):
    _user_settings("embedding:\n  provider: google\n  model: gemini-embedding-001\n")
    monkeypatch.setenv("EMBED_API_KEY", "test-key")
    settings = load_settings()
    assert settings.embedding["dimensions"] == 768
    assert settings.embedding["options"] == {"task_type": "CLASSIFICATION"}
    assert settings.embedding["space"] == "gemini-embedding-001"

    client = create_embedding_client(settings)
    assert isinstance(client, GoogleEmbeddingClient)
    with respx.mock:
        route = respx.post(GOOGLE_URL).respond(json={"embeddings": [{"values": [1.0] + [0.0] * 767}]})
        client.embed(["text"])
    assert json.loads(route.calls[0].request.content)["requests"] == [{
        "model": "models/gemini-embedding-001", "content": {"parts": [{"text": "text"}]},
        "taskType": "CLASSIFICATION", "outputDimensionality": 768,
    }]
    assert route.calls[0].request.headers["x-goog-api-key"] == "test-key"


def test_openai_settings_without_options_send_the_same_request(monkeypatch):
    _user_settings("embedding:\n  provider: openai\n  model: text-embedding-3-small\n")
    monkeypatch.setenv("EMBED_API_KEY", "test-key")
    settings = load_settings()
    assert settings.embedding["space"] == "text-embedding-3-small"
    with respx.mock:
        route = respx.post("https://api.openai.com/v1/embeddings").respond(
            json={"data": [{"index": 0, "embedding": [1.0] + [0.0] * 767}]}
        )
        create_embedding_client(settings).embed(["text"])
    assert json.loads(route.calls[0].request.content) == {
        "model": "text-embedding-3-small", "input": ["text"], "encoding_format": "float", "dimensions": 768,
    }
    assert route.calls[0].request.headers["authorization"] == "Bearer test-key"


def test_unknown_provider_lists_registered_names_and_failed_plugins():
    venue_registry.load_plugins(_plugins(broken="raise ImportError('no module named voyage')\n"))
    _user_settings("embedding:\n  provider: voyage\n")
    with pytest.raises(ConfigError, match=r"must be one of google, openai \(got 'voyage'\) \(plugins failed to load: "
                                          r"broken\.py: ImportError"):
        load_settings()


@pytest.mark.parametrize(("text", "message"), [
    ("embedding:\n  options:\n    google: {task: x}\n", r"embedding\.options\.google: unknown options task"),
    ("embedding:\n  options:\n    google: {task_type: lower}\n", r"task_type must be a Gemini task type"),
    ("embedding:\n  options:\n    openai: {extra_body: {model: x}}\n", r"extra_body cannot set model"),
    ("embedding:\n  options:\n    openai: {send_dimensions: 'no'}\n", r"send_dimensions must be true or false"),
    ("embedding:\n  options:\n    gogle: {}\n", r"Unknown embedding provider in embedding\.options: 'gogle'"),
    ("embedding:\n  options: [google]\n", r"embedding\.options must be a mapping"),
    ("embedding:\n  dimensions: 0\n", r"embedding\.dimensions must be an integer"),
    ("embedding:\n  dimensions: 768.0\n", r"embedding\.dimensions must be an integer"),
    ("embedding:\n  task_type: CLUSTERING\n", r"unknown parameters: task_type .*embedding\.options\.<provider>"),
])
def test_invalid_embedding_settings_are_rejected(text, message):
    _user_settings(text)
    with pytest.raises(ConfigError, match=message):
        load_settings()


def test_provider_options_and_dimensions_reach_the_client(monkeypatch):
    _user_settings("""\
        embedding:
          provider: openai
          model: nomic-embed-text
          dimensions: 3
          options:
            openai: {send_dimensions: false, extra_body: {truncate: true}}
    """)
    monkeypatch.setenv("EMBED_BASE_URL", "http://localhost:11434/v1")
    settings = load_settings()
    assert settings.embedding["space"] == 'nomic-embed-text (extra_body={"truncate": true})'
    client = create_embedding_client(settings)
    assert isinstance(client, OpenAIEmbeddingClient)
    with respx.mock:
        route = respx.post("http://localhost:11434/v1/embeddings").respond(
            json={"data": [{"index": 0, "embedding": [0, 3, 4]}]}
        )
        np.testing.assert_allclose(client.embed(["text"]), [[0, 0.6, 0.8]])
    assert json.loads(route.calls[0].request.content) == {
        "truncate": True, "model": "nomic-embed-text", "input": ["text"], "encoding_format": "float",
    }
    assert "authorization" not in route.calls[0].request.headers


def test_openai_without_key_or_server_names_the_key(monkeypatch):
    _user_settings("embedding:\n  provider: openai\n  model: text-embedding-3-small\n")
    with pytest.raises(ConfigError, match="Set EMBED_API_KEY to use the openai embedding provider"):
        create_embedding_client(load_settings())


# Example plugin


@respx.mock
def test_example_plugin_registers_a_working_provider():
    assert venue_registry.load_plugins(Path(str(RESOURCES / "plugins"))) == []
    provider = registry.get("tei")
    assert provider.origin.endswith("example_embedding.py") and provider.requires_api_key(_context()) is False

    _user_settings("""\
        embedding:
          provider: tei
          model: BAAI/bge-base-en-v1.5
          dimensions: 3
          options:
            tei: {prompt_name: classification}
    """)
    settings = load_settings()
    assert settings.embedding["space"] == "tei:BAAI/bge-base-en-v1.5 (prompt_name=classification)"
    route = respx.post(TEI_URL).respond(json=[[3, 4, 0], [0, 0, 2]])
    vectors = create_embedding_client(settings).embed(["first", "second"])
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(vectors, [[0.6, 0.8, 0], [0, 0, 1]])
    assert json.loads(route.calls[0].request.content) == {
        "inputs": ["first", "second"], "normalize": True, "truncate": True, "prompt_name": "classification",
    }
    assert "authorization" not in route.calls[0].request.headers

    _user_settings("embedding:\n  provider: tei\n  model: m\n  options:\n    tei: {prompt: x}\n")
    with pytest.raises(ConfigError, match=r"embedding\.options\.tei: unknown options prompt"):
        load_settings()


def test_plugin_providers_are_visible_before_settings_are_validated(capsys):
    _plugins(local_hash="""\
        import numpy as np
        from paperglean.plugin import embedding_provider

        @embedding_provider("local_hash", needs_api_key=False)
        class Client:
            def __init__(self, ctx):
                self.dimensions = ctx.dimensions

            def embed(self, texts):
                return np.ones((len(texts), self.dimensions), dtype=np.float32)
    """)
    _user_settings("embedding:\n  provider: local_hash\n  model: v1\n")
    assert cli.main(["status"]) == 0
    assert registry.get("local_hash").origin.endswith("local_hash.py")


def test_http_base_class_retries_and_normalises(monkeypatch):
    monkeypatch.setattr("paperglean.embed.base.sleep", lambda _: None)
    monkeypatch.setattr("paperglean.embed.base.uniform", lambda *_: 0)

    class Client(HttpEmbeddingClient):
        def embed_batch(self, http, texts):
            return self.post_json(http, "https://embed.example.org/v1", headers={}, payload={"n": len(texts)})["v"]

    client = Client(model="m", dimensions=2)
    with respx.mock:
        respx.post("https://embed.example.org/v1").mock(side_effect=[
            httpx.Response(503), httpx.Response(200, json={"v": [[0, 2], [5, 0]]}),
        ])
        np.testing.assert_array_equal(client.embed(["a", "b"]), [[0, 1], [1, 0]])
    assert client.retry_count == 1


# Check


def test_check_names_plugin_providers_and_optional_keys(monkeypatch, capsys):
    venue_registry.load_plugins(Path(str(RESOURCES / "plugins")))
    _user_settings("embedding:\n  provider: tei\n  model: bge\n  dimensions: 2\n")
    for key in ("LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.setenv(key, "offline")
    for probe in ("_llm", "_openreview"):
        monkeypatch.setattr(check, probe, lambda *_: "Reachable")
    monkeypatch.setattr(check, "schedule_action", lambda *_, **__: {"registered": True, "daily_at": "09:00",
                                                                    "timezone": "UTC"})
    paths = user_paths()
    raw = yaml.safe_load((Path(__file__).parent / "fixtures/profile_with_seeds.yaml").read_text())
    raw["topics"] = []
    paths.profile.write_text(yaml.safe_dump(raw))
    with respx.mock, Database(":memory:") as db:
        respx.post(TEI_URL).respond(json=[[3, 4]])
        check.run_check(db, load_settings(), paths, REPO_ROOT)
    output = capsys.readouterr().out
    assert "PASS EMBED_API_KEY — not set (optional for tei)" in output
    assert ("PASS Embedding provider — tei (example_embedding.py), model bge, 2 dimensions, vectors stored as "
            "tei:bge; plugin providers: tei (example_embedding.py)") in output
    assert "PASS Embedding endpoint — Received a 2-dimensional vector" in output
    assert "PASS Embedding vectors — 0 of 0 papers embedded with tei:bge @ 2" in output


def test_check_reports_wrong_vector_size(monkeypatch):
    settings = load_settings()
    settings = replace(settings, embedding={**settings.embedding, "dimensions": 3})
    monkeypatch.setattr(check, "create_embedding_client", lambda _: FixedClient(2))
    with pytest.raises(Exception, match=r"Expected one 3-dimensional vector, received shape \(1, 2\)"):
        check._embedding(settings)


# Switching provider, model, options or dimensions


def test_switch_reembeds_every_paper_and_never_mixes_spaces(caplog):
    settings = load_settings()
    settings = replace(settings, embedding={**settings.embedding, "dimensions": 2})
    clustering = replace(settings, embedding={
        **settings.embedding, "options": {"task_type": "CLUSTERING"},
        "space": "gemini-embedding-001 (task_type=CLUSTERING)",
    })
    with Database(":memory:") as db:
        ids = [_paper(db, index) for index in range(3)]
        client = FixedClient(2)
        assert embed_pending(db, settings, client) == (3, 0)
        np.testing.assert_allclose(db.get_embedding(ids[0], "gemini-embedding-001"), [1, 0])
        db.set_status(ids[2], Status.REJECTED)
        assert describe_backlog(embedding_backlog(db, settings)) is None

        backlog = embedding_backlog(db, clustering)
        assert backlog == {
            "space": "gemini-embedding-001 (task_type=CLUSTERING)", "dimensions": 2, "papers": 3, "missing": 3,
            "reembed": 3, "stored": {"gemini-embedding-001 @ 2": 3},
        }
        assert describe_backlog(backlog).startswith(
            "3 of 3 papers have vectors only from gemini-embedding-001 @ 2, not from "
            "gemini-embedding-001 (task_type=CLUSTERING) @ 2."
        )
        with caplog.at_level(logging.WARNING, logger="paperglean.embed.service"):
            # The shared cache holds the old vectors under the old label only, so the client is called.
            assert embed_pending(db, clustering, FixedClient(2, scale=-1)) == (3, 0)
        assert "Embedding settings changed: 3 of 3 papers" in caplog.text
        np.testing.assert_allclose(db.get_embedding(ids[0], clustering.embedding["space"]), [-1, 0])
        np.testing.assert_allclose(db.get_embedding(ids[0], "gemini-embedding-001"), [1, 0])
        assert db.get_paper(ids[2]).status == Status.REJECTED
        assert embedding_backlog(db, clustering)["reembed"] == 0

        # Switching back finds the old vectors in the database and calls nothing.
        unused = FixedClient(2)
        assert embed_pending(db, settings, unused) == (0, 0) and unused.calls == 0


def test_research_map_does_not_reuse_cluster_ids_across_spaces():
    centroid = np.array([1.0, 0.0], dtype=np.float32)
    with Database(":memory:") as db:
        db.conn.execute(
            "INSERT INTO clusters (id, area, size, centroid, label) VALUES (7, 0, 1, ?, 'Old label')",
            (encode_vector(centroid),),
        )
        db.conn.execute(
            "INSERT INTO research_map (id, version, built_on, embedding_model, dim, papers) "
            "VALUES (1, 'v', '2026-11-01', 'old-model', 2, 1)"
        )
        assert _stable_ids(db, centroid[None, :], "old-model") == ([7], ["Old label"])
        assert _stable_ids(db, centroid[None, :], "new-model") == ([8], [None])


def test_plugin_providers_join_plugin_records_and_declare_credentials(tmp_path):
    from paperglean.papers import plugins
    from paperglean.testing import plugin_scope

    good = tmp_path / "good_embed.py"
    good.write_text(
        "from paperglean.plugin import embedding_provider\n"
        "@embedding_provider('voyage_like', env=('VOYAGE_LIKE_KEY',))\n"
        "def create(ctx):\n    raise NotImplementedError\n", encoding="utf-8",
    )
    broken = tmp_path / "broken_embed.py"
    broken.write_text(
        "from paperglean.plugin import embedding_provider\n"
        "@embedding_provider('half_done')\n"
        "def create(ctx):\n    raise NotImplementedError\n"
        "raise RuntimeError('boom')\n", encoding="utf-8",
    )
    with plugin_scope() as scope:
        scope.load(good)
        record = plugins.registration(registry.KIND, "voyage_like")
        assert record.origin == str(good) and record.env == ("VOYAGE_LIKE_KEY",)
        assert registry.get("voyage_like").describe() == f"plugin {good}"
        assert "VOYAGE_LIKE_KEY" in plugins.declared_env()
        with pytest.raises(RuntimeError, match="boom"):
            scope.load(broken)
        assert registry.get("half_done") is None
    assert registry.get("voyage_like") is None
    assert plugins.registration(registry.KIND, "voyage_like") is None
