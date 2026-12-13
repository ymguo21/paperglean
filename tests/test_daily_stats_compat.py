"""The daily run's stored statistics stay compatible: each scenario replays against a recorded fixture.

A fixture holds every write to the `runs` table (so each checkpoint, in order), the statistics each call
returned, the final screenings and paper statuses, and the pipeline's log lines. The fixtures were recorded
from the daily run before it was split into stages, again when the Interest path began to read its Members
first and select cards from the Reserve, when it began to screen Members one at a time by coverage,
and when both paths began to share that loop. Re-record them only for an intended change to the stored
statistics, with `PAPERGLEAN_RECORD_DAILY_FIXTURES=1 uv run python -m pytest tests/test_daily_stats_compat.py`,
and review the fixture diff.
"""

import json
import logging
import os
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from paperglean.config import load_settings
from paperglean.daily import run_daily
from paperglean.models import Bucket, Extraction, ExtractionMethod, Screening, SourceRecord, Status
from paperglean.papers.errors import SourceError
from paperglean.profile import InterestQuota, load_profile
from paperglean.screen.llm import ScreeningError
from paperglean.store.db import Database

DAY = date(2026, 11, 21)
ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/daily"
RECORD = os.environ.get("PAPERGLEAN_RECORD_DAILY_FIXTURES") == "1"
OUTPUT = json.loads((ROOT / "tests/fixtures/screen/matched.json").read_text())


class Embeddings:
    """Seeds and test papers at [1, 0], Members of the topic; "Background ..." papers at [-1, 0], outside it."""

    def embed(self, texts):
        return np.array([[-1.0, 0.0] if text.startswith("Background") else [1.0, 0.0] for text in texts])


def _background(db, count=20):
    """Papers outside the topic at no venue with a queue: the background its Membership Model learns against."""
    for number in range(count):
        db.upsert_paper(_record(f"Background {number}", Bucket.CONFERENCE, venue="Unlisted venue"))


def _record(title, bucket=Bucket.ARXIV, **metadata):
    return SourceRecord(title=title, abstract="Abstract", authors=(), paper_date=DAY,
                        url="https://example.test/paper", bucket=bucket, source="fixture",
                        source_id=title, **metadata)


def _screening(paper, profile, score=4, **usage):
    return Screening(paper_id=paper.id, llm_model="offline", profile_hash=profile.hash,
                     output=_scored(OUTPUT, score), **usage)


def _feed(monkeypatch, titles, error=None):
    """Serve `titles` from the arXiv feed, then fail with `error` when one is given."""

    class Adapter:
        def __init__(self, categories, *, until):
            pass

        def fetch(self, *, since, limit=None):
            yield from (_record(title) for title in titles)
            if error:
                raise SourceError("arXiv", error, 503)

    monkeypatch.setattr("paperglean.papers.arxiv.ArxivAdapter", Adapter)


def _extract_ok(_db, _client, _settings, paper_id, **_):
    return Extraction(paper_id=paper_id, method=ExtractionMethod.HTML, intro="Intro")


@pytest.fixture
def setup(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_MODEL", "offline-model")
    for module in ("runs", "papers"):  # the store modules that stamp run and paper rows
        monkeypatch.setattr(f"paperglean.store.{module}.utc_now", lambda: "2026-11-21T08:00:00+00:00")
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))
    loaded = load_profile(ROOT / "tests/fixtures/profile_with_seeds.yaml", settings.gate)
    topic = replace(loaded.active_topics[0], interest=InterestQuota(counts={"arxiv": 2}))
    profile = replace(
        loaded, topics=(topic,), paths={"interest": True, "explore": True}, quotas={"explore": {"jmlr": 1}},
    )

    def resolve(ref, **_kwargs):
        kind, _, title = ref.partition(":")
        return _record(title.strip(), arxiv_id=title.strip() if kind == "arxiv" else None)

    monkeypatch.setattr("paperglean.daily.resolve_seed", resolve)
    return settings, profile, tmp_path / "gate"


def _normal(db, settings, profile, gate_dir, monkeypatch):
    """A daily run with one low-quality rejection, then a repeat that finds today's run complete."""
    _feed(monkeypatch, [f"Feed paper {number}" for number in range(5)])
    for number in range(2):
        db.upsert_paper(_record(f"Background journal {number}", Bucket.JOURNAL, venue="JMLR"))
    monkeypatch.setattr("paperglean.daily.extract_paper", _extract_ok)
    monkeypatch.setattr("paperglean.daily.screen_paper", lambda paper, _e, active, _s: _screening(
        paper, active, score=2 if paper.title == "Feed paper 0" else 4,
        tokens_in=100, tokens_cached=20, tokens_out=10,
    ))
    return [run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=gate_dir) for _ in range(2)]


def _extra(db, settings, profile, gate_dir, monkeypatch):
    """A daily run, two extra rounds, and a forced daily run on the same day."""
    _feed(monkeypatch, [f"Feed paper {number}" for number in range(8)])
    for number in range(4):
        db.upsert_paper(_record(f"Background journal {number}", Bucket.JOURNAL, venue="JMLR"))
    monkeypatch.setattr("paperglean.daily.extract_paper", _extract_ok)
    monkeypatch.setattr("paperglean.daily.screen_paper", lambda paper, _e, active, _s: _screening(
        paper, active, tokens_in=50, tokens_cached=10, tokens_out=10, first_usage=(40, 10, 8),
    ))
    return [
        run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=gate_dir),
        run_daily(db, settings, profile, Embeddings(), DAY, extra=True, gate_dir=gate_dir),
        run_daily(db, settings, profile, Embeddings(), DAY, extra=True, gate_dir=gate_dir),
        run_daily(db, settings, profile, Embeddings(), DAY, force=True, gate_dir=gate_dir),
    ]


def _failures(db, settings, profile, gate_dir, monkeypatch):
    """A feed error, extraction and screening failures and outages; the next day's run stops after three outages."""
    profile = replace(profile, topics=tuple(
        replace(topic, interest=InterestQuota(counts={"arxiv": 3})) for topic in profile.topics
    ))
    _feed(monkeypatch, ["Feed paper 0", "Feed paper 1"], error="incomplete results page — retry")
    for title in ("Permanent", "Retryable", "Paper 2", "Paper 3", "Paper 4", "Paper 5", "Paper 6", "Paper 7"):
        db.upsert_paper(_record(title))
    db.upsert_paper(_record("Background journal", Bucket.JOURNAL, venue="JMLR"))

    def extract(db, _client, _settings, paper_id, **_):
        title = db.get_paper(paper_id).title
        if title == "Permanent":
            db.set_status(paper_id, Status.EXTRACT_FAILED, "PDF: HTTP 403")
            return None
        if title == "Retryable":
            return None
        return _extract_ok(db, _client, _settings, paper_id)

    outcomes = iter([
        ScreeningError("Provider unreachable", transient=True),
        ScreeningError("Invalid JSON", calls=2, tokens=(30, 0, 12), first_usage=(15, 0, 6)),
        "pass",
        ScreeningError("Provider overloaded", calls=1, tokens=(20, 0, 0), transient=True),
        "pass", "pass", "pass", "pass", "pass", "pass",
    ])

    def screen(paper, _extraction, active, _settings):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return _screening(paper, active, tokens_in=80, tokens_cached=0, tokens_out=9)

    monkeypatch.setattr("paperglean.daily.extract_paper", extract)
    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    results = [run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=gate_dir)]

    def unavailable(paper, _extraction, _profile, _settings):
        raise ScreeningError("Provider unreachable", calls=1, tokens=(5, 0, 0), transient=True)

    for number in range(3):
        db.upsert_paper(_record(f"Late paper {number}"))
    monkeypatch.setattr("paperglean.daily.screen_paper", unavailable)
    with pytest.raises(RuntimeError, match="failed 3 times in a row"):
        run_daily(db, settings, profile, Embeddings(), DAY + timedelta(days=1), gate_dir=gate_dir)
    return results


def _resume(db, settings, profile, gate_dir, monkeypatch):
    """A killed run, an extra round before today's daily that closes it, a failed run, and a resumed run."""
    _feed(monkeypatch, [])
    for title in ("Permanent", "Broken", "Paper 2", "Paper 3", "Paper 4", "Paper 5", "Paper 6"):
        db.upsert_paper(_record(title))
    db.upsert_paper(_record("Background journal", Bucket.JOURNAL, venue="JMLR"))

    def extract(db, _client, _settings, paper_id, **_):
        if db.get_paper(paper_id).title == "Permanent":
            db.set_status(paper_id, Status.EXTRACT_FAILED, "PDF: HTTP 403")
            return None
        return _extract_ok(db, _client, _settings, paper_id)

    calls = []

    def screen(paper, _extraction, active, _settings):
        calls.append(paper.title)
        if paper.title == "Broken":
            raise ScreeningError("Invalid JSON", calls=1, tokens=(10, 0, 2))
        if len(calls) in {3, 5}:
            raise RuntimeError("interrupted")
        return _screening(paper, active, tokens_in=70, tokens_cached=5, tokens_out=7)

    monkeypatch.setattr("paperglean.daily.extract_paper", extract)
    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    finish_run = Database.finish_run

    def killed(self, run_id, *, stats=None, error=None):
        # A killed process never records how its run ended; the next daily run closes it.
        if error != "interrupted":
            finish_run(self, run_id, stats=stats, error=error)

    monkeypatch.setattr(Database, "finish_run", killed)
    with pytest.raises(RuntimeError, match="interrupted"):
        run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=gate_dir)
    monkeypatch.setattr(Database, "finish_run", finish_run)
    with pytest.raises(RuntimeError, match="interrupted"):
        run_daily(db, settings, profile, Embeddings(), DAY, extra=True, gate_dir=gate_dir)
    return [run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=gate_dir)]


SCENARIOS = {"normal": _normal, "extra": _extra, "failures": _failures, "resume": _resume}


@pytest.mark.parametrize("name", SCENARIOS)
def test_daily_run_matches_recorded_statistics(setup, monkeypatch, caplog, name):
    settings, profile, gate_dir = setup
    writes = []

    def trace(sql):
        text = " ".join(sql.split())
        if text.startswith(("INSERT INTO runs", "UPDATE runs")):
            writes.append(text)

    caplog.set_level(logging.INFO, logger="paperglean")
    with Database(":memory:") as db:
        _background(db)
        db.conn.set_trace_callback(trace)
        returned = SCENARIOS[name](db, settings, profile, gate_dir, monkeypatch)
        db.conn.set_trace_callback(None)
        actual = {
            "returned": returned,
            "runs": [dict(row) for row in db.conn.execute(
                "SELECT id, job, status, error, stats_json FROM runs ORDER BY id"
            )],
            "run_writes": writes,
            "screenings": [dict(row) for row in db.conn.execute(
                """
                SELECT paper_id, run_date, path, queue, queue_topic, queue_pos,
                       ROUND(gate_score, 6) AS gate_score, gate_topic_id,
                       quality, topic_id, passed, reject_reason, card_no, tokens_in, tokens_cached, tokens_out,
                       selection_json
                FROM screenings ORDER BY paper_id
                """
            )],
            "papers": [dict(row) for row in db.conn.execute(
                "SELECT id, title, status, status_detail FROM papers ORDER BY id"
            )],
            "logs": [[record.name, record.levelname, record.getMessage()] for record in caplog.records
                     if record.name.startswith("paperglean")],
        }
    path = FIXTURES / f"{name}.json"
    if RECORD:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(actual, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    expected = json.loads(path.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(actual, ensure_ascii=False))
    # Stored statistics are compared as text, so their key order is fixed too. Membership probabilities (gate_score)
    # are compared to 6 decimals: the float32 arithmetic behind them differs in the last digits between machines.
    for key in expected:
        assert actual[key] == expected[key], key


def _scored(output, score):
    """`output` with originality and significance both rated `score`, so its composed Quality is `score`."""
    quality = output["quality"]
    return {**output, "quality": {
        **quality, "originality": {**quality["originality"], "rating": score},
        "significance": {**quality["significance"], "rating": score},
    }}
