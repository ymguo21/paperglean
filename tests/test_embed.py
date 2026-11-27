import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import date
from hashlib import sha256

import httpx
import numpy as np
import pytest
import respx

from paperglean.config import ConfigError, load_settings
from paperglean.embed import create_embedding_client
from paperglean.embed import registry as embedding_registry
from paperglean.embed.base import BATCH_SIZE, EmbeddingError
from paperglean.embed.google import GoogleEmbeddingClient
from paperglean.embed.openai import OpenAIEmbeddingClient
from paperglean.embed.service import embed_pending
from paperglean.models import Bucket, SourceRecord, Status
from paperglean.paths import shared_paths
from paperglean.store.db import Database, encode_vector

GOOGLE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-embedding-001:batchEmbedContents"
)
OPENAI_URL = "https://api.openai.com/v1/embeddings"


@respx.mock
def test_google_batches_retries_and_normalizes(monkeypatch):
    waits = []
    monkeypatch.setattr("paperglean.embed.base.sleep", waits.append)
    monkeypatch.setattr("paperglean.embed.base.uniform", lambda *_: 0)
    vector = [3.0, 4.0] + [0.0] * 766
    route = respx.post(GOOGLE_URL).mock(side_effect=[
        httpx.Response(429, headers={"retry-after": "2"}),
        httpx.Response(200, json={"embeddings": [{"values": vector}] * BATCH_SIZE}),
        httpx.Response(200, json={"embeddings": [{"values": vector}]}),
    ])
    client = GoogleEmbeddingClient(api_key="test-key")
    texts = [f"Paper {index}\nAbstract" for index in range(BATCH_SIZE + 1)]

    result = client.embed(texts)

    assert result.shape == (BATCH_SIZE + 1, 768)
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1)
    np.testing.assert_allclose(result[0, :2], [0.6, 0.8])
    assert waits[0] == 2
    assert len(waits) == 2
    assert 0 < waits[1] <= client.batch_interval
    assert client.retry_count == 1
    requests = [json.loads(call.request.content)["requests"] for call in route.calls]
    assert requests[0] == requests[1]
    assert requests[1][0] == {
        "model": "models/gemini-embedding-001",
        "content": {"parts": [{"text": texts[0]}]},
        "taskType": "CLASSIFICATION",
        "outputDimensionality": 768,
    }
    assert requests[2][0]["content"]["parts"] == [{"text": texts[-1]}]
    assert route.calls[0].request.headers["x-goog-api-key"] == "test-key"
    assert client.embed([]).shape == (0, 768)


@respx.mock
def test_openai_factory_and_response_order():
    settings = load_settings()
    settings = replace(
        settings,
        embedding=replace(
            settings.embedding, provider="openai", model="text-embedding-3-small", dimensions=2,
            options=embedding_registry.get("openai").validate_options({}),
        ),
        env={"EMBED_API_KEY": "test-key"},
    )
    route = respx.post(OPENAI_URL).respond(200, json={"data": [
        {"index": 1, "embedding": [0, 9]},
        {"index": 0, "embedding": [8, 0]},
    ]})

    client = create_embedding_client(settings)

    assert isinstance(client, OpenAIEmbeddingClient)
    np.testing.assert_array_equal(client.embed(["first", "second"]), [[1, 0], [0, 1]])
    assert json.loads(route.calls[0].request.content) == {
        "model": "text-embedding-3-small", "input": ["first", "second"],
        "encoding_format": "float", "dimensions": 2,
    }
    assert route.calls[0].request.headers["authorization"] == "Bearer test-key"
    with pytest.raises(ConfigError, match="EMBED_API_KEY"):
        create_embedding_client(replace(settings, env={}))


@respx.mock
def test_provider_rejects_zero_vector_and_does_not_retry_auth_failure():
    route = respx.post(GOOGLE_URL).mock(side_effect=[
        httpx.Response(200, json={"embeddings": [{"values": [0, 0]}]}),
        httpx.Response(401),
    ])
    client = GoogleEmbeddingClient(api_key="test-key", dimensions=2)
    with pytest.raises(EmbeddingError, match="nonzero norm"):
        client.embed(["title"])
    with pytest.raises(EmbeddingError, match="HTTP 401"):
        client.embed(["title"])
    assert route.call_count == 2


def test_embed_pending_retries_failed_papers_and_backfills_a_new_model():
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))

    class Client:
        fail = True
        dimensions = 2

        def embed(self, texts):
            assert texts == ["Input title\nInput abstract"]
            if self.fail:
                raise EmbeddingError("temporary failure")
            return np.array([[0.6, 0.8] + [0.0] * (self.dimensions - 2)], dtype=np.float32)

    client = Client()
    with Database(":memory:") as db:
        paper_id = db.upsert_paper(SourceRecord(
            title="Input title", abstract="Input abstract", authors=(),
            paper_date=date(2026, 11, 21), bucket=Bucket.ARXIV,
            source="arxiv", source_id="2611.00001", url="https://example.org/paper",
        ))
        model = settings.embedding.model
        assert embed_pending(db, settings, client) == (0, 0)
        assert db.get_embedding(paper_id, model) is None
        assert db.get_paper(paper_id).status == Status.INGESTED

        client.fail = False
        assert embed_pending(db, settings, client) == (1, 0)
        assert db.get_paper(paper_id).status == Status.EMBEDDED
        vector = db.get_embedding(paper_id, model)
        np.testing.assert_allclose(vector, [0.6, 0.8], atol=0.001)
        assert vector.dtype == np.float32
        assert db.conn.execute("SELECT length(vector) FROM embeddings").fetchone()[0] == 4
        assert embed_pending(db, settings, client) == (0, 0)

        db.set_status(paper_id, Status.REJECTED)
        new_settings = replace(settings, embedding=replace(settings.embedding, model="future-model",
                                                                       space="future-model"))
        assert embed_pending(db, new_settings, client) == (1, 0)
        np.testing.assert_array_equal(db.get_embedding(paper_id, "future-model"), vector)

        client.dimensions = 3
        resized = replace(settings, embedding=replace(settings.embedding, dimensions=3))
        assert embed_pending(db, resized, client) == (1, 0)
        resized_vector = db.get_embedding(paper_id, model)
        np.testing.assert_array_equal(resized_vector, [*vector, 0])
        assert db.get_paper(paper_id).status == Status.REJECTED

    digest = sha256(b"Input title\nInput abstract").hexdigest()
    with closing(sqlite3.connect(shared_paths().embeddings)) as cache:
        assert cache.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert set(cache.execute("SELECT model, dim, text_sha256, vector FROM embeddings")) == {
            (model, 2, digest, encode_vector(vector)),
            ("future-model", 2, digest, encode_vector(vector)),
            (model, 3, digest, encode_vector(resized_vector)),
        }
