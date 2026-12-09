import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest
import requests
import respx

from paperglean.cli import main
from paperglean.config import load_settings
from paperglean.models import DecisionType
from paperglean.paths import shared_paths, user_paths
from paperglean.sources import jmlr, openreview
from paperglean.sources.ingest import JOURNAL_CACHE_SECONDS, ingest
from paperglean.store.db import Database

DAY = date(2026, 11, 21)
FIXTURES = Path(__file__).parent / "fixtures" / "sources"


class Embeddings:
    def embed(self, texts):
        return np.tile([1.0, 0.0], (len(texts), 1))


class CachedEmbeddings:
    def embed(self, texts):
        pytest.fail(f"Unexpected embedding request for {texts}")


@pytest.fixture
def readers(isolated_home):
    (isolated_home / "bob").mkdir()
    return user_paths("alice"), user_paths("bob")


@pytest.fixture
def openreview_calls(monkeypatch):
    notes = json.loads((FIXTURES / "openreview-iclr.json").read_text())["notes"]
    calls = []

    def get(session, url, *, params, **kwargs):
        assert url == f"{openreview.API_URL}/notes"
        venue = params["content.venueid"]
        calls.append((venue, params["limit"]))
        page = notes[params["offset"]:][:params["limit"]] if venue == "ICLR.cc/2026/Conference" else []
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps({"notes": page}).encode()
        return response

    monkeypatch.setattr(requests.Session, "get", get)
    monkeypatch.setattr(openreview, "cached_token", lambda: "offline-example")
    return calls


def test_conference_cli_reuses_edition_and_records_with_reader_overrides(
    readers, openreview_calls, monkeypatch, capsys,
):
    alice, bob = readers
    monkeypatch.delenv("PAPERGLEAN_USER")
    monkeypatch.setattr("paperglean.cli.date", SimpleNamespace(today=lambda: DAY))
    alice.user_settings.write_text("embedding: {dimensions: 2}\ndecision_overrides: {iclr-2026: {'*': poster}}\n")
    bob.user_settings.write_text("embedding: {dimensions: 2}\n")
    monkeypatch.setattr("paperglean.embed.create_embedding_client", lambda _: Embeddings())
    assert main(["--user", "alice", "ingest", "iclr"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["decision_types"] == {"poster": 3}
    assert openreview_calls == [
        ("ICLR.cc/2027/Conference", 1), ("ICLR.cc/2026/Conference", 1), ("ICLR.cc/2026/Conference", 50),
    ]
    assert not bob.db.exists()
    monkeypatch.setattr("paperglean.embed.create_embedding_client", lambda _: CachedEmbeddings())
    assert main(["--user", "bob", "ingest", "iclr", "--year", "2026"]) == 0
    second = json.loads(capsys.readouterr().out)
    assert len(openreview_calls) == 3
    assert second["added"] == second["embedded"] == second["embedding_cache_hits"] == 3
    assert second["decision_types"] == {"oral": 1, "spotlight": 1, "poster": 1}
    with Database.read_only(alice.db) as first_db, Database.read_only(bob.db) as second_db:
        original = next(first_db.iter_papers())
        cached = second_db.find_paper_by_title(original.title)
        assert original.decision_type == DecisionType.POSTER
        assert cached.decision_type == DecisionType.ORAL
        assert cached.rating_mean == original.rating_mean == 7
        for field in ("abstract", "authors", "paper_date", "openreview_id", "url", "pdf_url", "venue", "venue_year"):
            assert getattr(cached, field) == getattr(original, field)

    assert main(["--user", "bob", "ingest", "iclr", "--dry-run", "--limit", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["fetched"] == 1
    assert len(openreview_calls) == 3
    assert main(["--user", "bob", "ingest", "iclr", "--refresh"]) == 0
    assert json.loads(capsys.readouterr().out)["added"] == 0
    assert len(openreview_calls) == 6


def test_limited_conference_fetch_does_not_cache_partial_records(readers, openreview_calls):
    alice, bob = readers
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))
    with Database(alice.db) as first, Database(bob.db) as second:
        assert ingest(first, settings, None, "iclr", today=DAY, dry_run=True, limit=1)["fetched"] == 1
        assert not shared_paths().venue_records.exists()
        assert first.count_papers() == 0
        assert ingest(first, settings, Embeddings(), "iclr", today=DAY, limit=1)["added"] == 1
        assert not shared_paths().venue_records.exists()
        assert ingest(second, settings, Embeddings(), "iclr", today=DAY)["added"] == 3
    assert len(openreview_calls) == 9


@respx.mock
def test_journal_reuses_only_a_matching_fresh_window(readers, monkeypatch):
    alice, bob = readers
    clock = SimpleNamespace(now=100_000.0)
    monkeypatch.setattr("paperglean.sources.ingest.time", lambda: clock.now)
    rss = respx.get(jmlr.RSS_URL).respond(text=(FIXTURES / "jmlr.xml").read_text())
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))
    since = date(2026, 1, 1)
    with Database(alice.db) as first, Database(bob.db) as second:
        assert ingest(first, settings, Embeddings(), "jmlr", today=DAY, since=since)["added"] == 1
        assert ingest(second, settings, CachedEmbeddings(), "jmlr", today=DAY, since=since)["added"] == 1
        assert rss.call_count == 1
        later = date(2027, 1, 1)
        assert ingest(second, settings, CachedEmbeddings(), "jmlr", today=DAY, since=later)["fetched"] == 0
        assert ingest(first, settings, CachedEmbeddings(), "jmlr", today=DAY, since=later)["fetched"] == 0
        assert rss.call_count == 2
        clock.now += JOURNAL_CACHE_SECONDS + 1
        assert ingest(second, settings, CachedEmbeddings(), "jmlr", today=DAY, since=since)["fetched"] == 1
        assert rss.call_count == 3


def test_concurrent_conference_ingests_fetch_once(readers, openreview_calls):
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))
    ready = Barrier(2)

    def run(paths):
        with Database(paths.db) as db:
            ready.wait(timeout=10)
            return ingest(db, settings, Embeddings(), "iclr", today=DAY)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert [run["added"] for run in pool.map(run, readers)] == [3, 3]
    assert len(openreview_calls) == 3


def test_failed_conference_fetch_does_not_publish_partial_records(readers, openreview_calls, monkeypatch):
    alice, bob = readers
    real_fetch = openreview.OpenReviewAdapter.fetch
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))

    def interrupted(adapter, *, since=None, limit=None):
        records = real_fetch(adapter, since=since, limit=limit)
        if limit is not None:
            yield from records
        else:
            yield next(records)
            raise RuntimeError("Venue page unavailable")

    with Database(alice.db) as first, Database(bob.db) as second:
        with monkeypatch.context() as patch:
            patch.setattr(openreview.OpenReviewAdapter, "fetch", interrupted)
            with pytest.raises(RuntimeError, match="Venue page unavailable"):
                ingest(first, settings, Embeddings(), "iclr", today=DAY)
        assert first.count_papers() == 0
        assert ingest(second, settings, Embeddings(), "iclr", today=DAY)["added"] == 3
    assert len(openreview_calls) == 4
