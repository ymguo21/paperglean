import json
import plistlib
import shutil
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
import yaml
from jsonschema import Draft202012Validator

from paperglean.cards import read_cards
from paperglean.check import run_check
from paperglean.config import ConfigError, load_settings
from paperglean import daily
from paperglean.daily import FILLED_NOTICE, run_daily
from paperglean.attributes import Attributes, Interest, RunContext
from paperglean.attributes.interest import InterestModel, interest_status
from paperglean.feedback import write_feedback
from paperglean.membership import explore_auc, membership_status
from paperglean.models import Bucket, DecisionType, Extraction, ExtractionMethod, Screening, SourceRecord, Status
from paperglean.models import Path as PathKind
from paperglean.papers.errors import SourceError
from paperglean.paths import RESOURCES, shared_paths, user_paths
from paperglean.profile import InterestQuota, Schedule, load_profile
from paperglean.quality import ScreenedQuality
from paperglean.review import quality_review, status_report
from paperglean.schedule import render_units
from paperglean.select import RoundQuota
from paperglean.sources import registry
from paperglean.sources.ingest import collect_feed, ingest, ingest_list
from paperglean.papers.openreview_auth import OpenReviewAuthError
from paperglean.store.db import Database
from paperglean.summary import read_summary

DAY = date(2026, 11, 21)
ROOT = Path(__file__).resolve().parents[1]


class Embeddings:
    """Seeds and test papers at [1, 0], so they are Members of t_icl; "Second ..." at [0, 1] (t_second's seeds and
    Members); "Background ..." at [-1, 0], outside every topic."""

    def embed(self, texts):
        return np.array([
            [-1.0, 0.0] if text.startswith("Background") else [0.0, 1.0] if text.startswith("Second") else [1.0, 0.0]
            for text in texts
        ])


def _background(db, count=20):
    """Papers outside every topic, at no venue with a queue: the background the Membership Models learn against."""
    for number in range(count):
        db.upsert_paper(_record(f"Background {number}", Bucket.CONFERENCE, venue="Unlisted venue"))


def _second_topic(topic):
    return replace(topic, id="t_second", seeds=tuple(f"title: Second seed {number}" for number in range(5)))


def _set_interest(profile, counts, venues=()):
    """The profile with every topic's `interest` set to `counts` (`published` picking from `venues`)."""
    interest = InterestQuota(counts=counts, venues=tuple(venues))
    return replace(profile, topics=tuple(replace(topic, interest=interest) for topic in profile.topics))


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))
    loaded = load_profile(ROOT / "tests/fixtures/profile_with_seeds.yaml", settings.gate)
    profile = _set_interest(replace(
        loaded, topics=(loaded.active_topics[0],),
        paths={"interest": True, "explore": False},
        quotas={"explore": {}},
    ), {"arxiv": 2})

    def resolve(ref, **_kwargs):
        kind, _, title = ref.partition(":")
        return _record(title.strip(), arxiv_id=title.strip() if kind == "arxiv" else None)

    monkeypatch.setattr("paperglean.daily.resolve_seed", resolve)
    return settings, profile


def test_daily_requires_a_model_before_starting_a_run(inputs, monkeypatch, tmp_path):
    _, profile = inputs
    monkeypatch.delenv("LLM_MODEL")
    with Database(":memory:") as db:
        with pytest.raises(ConfigError, match="LLM_MODEL"):
            run_daily(db, load_settings(), profile, Embeddings(), DAY, gate_dir=tmp_path / "gate")
        assert db.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0


@pytest.mark.parametrize(("cache_exists", "auth_error"), [(False, False), (True, False), (True, True)])
def test_daily_checks_openreview_session_before_collecting_arxiv(inputs, monkeypatch, tmp_path, cache_exists, auth_error):
    settings, profile = inputs
    calls = []
    if cache_exists:
        shared_paths().openreview_token.touch()

    def cached_token():
        calls.append("openreview")
        if auth_error:
            raise OpenReviewAuthError("Session expired")
        return "offline-session"

    monkeypatch.setattr("paperglean.daily.cached_token", cached_token)
    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: calls.append("arxiv"))
    with Database(":memory:") as db:
        run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=tmp_path / "gate")
        assert db.last_successful_run("daily") is not None
    assert calls == (["openreview", "arxiv"] if cache_exists else ["arxiv"])


def _record(title, bucket=Bucket.ARXIV, *, era=DAY, **metadata):
    return SourceRecord(title=title, abstract="Abstract", authors=(), paper_date=era,
                        url="https://example.test/paper", bucket=bucket, source="fixture",
                        source_id=title, **metadata)


def test_daily_reuses_embeddings_across_user_databases(inputs, monkeypatch):
    settings, profile = inputs
    first_user = user_paths()
    (first_user.home / "bob").mkdir()
    second_user = user_paths("bob")
    record = _record("Shared paper")
    monkeypatch.setattr("paperglean.daily.collect_feed", lambda db, *_: db.upsert_paper(record))
    monkeypatch.setattr("paperglean.daily.extract_paper", lambda *_, **__: None)

    class NoProviderCalls:
        def embed(self, texts):
            pytest.fail(f"Unexpected embedding request for {texts}")

    with Database(first_user.db) as first_db, Database(second_user.db) as second_db:
        first = run_daily(first_db, settings, profile, Embeddings(), DAY, gate_dir=first_user.gate_dir)
        assert second_db.find_paper_by_title(record.title) is None
        second = run_daily(second_db, settings, profile, NoProviderCalls(), DAY, gate_dir=second_user.gate_dir)
        model = settings.embedding.model
        first_paper = first_db.find_paper_by_title(record.title)
        second_paper = second_db.find_paper_by_title(record.title)
        np.testing.assert_array_equal(
            first_db.get_embedding(first_paper.id, model), second_db.get_embedding(second_paper.id, model),
        )
        assert first_paper.status == second_paper.status == Status.EMBEDDED
        papers = 1 + len(profile.active_topics[0].seeds)
        assert (first["embedded"], first["embedding_cache_hits"]) == (papers, 0)
        assert (second["embedded"], second["embedding_cache_hits"]) == (papers, papers)
        saved_stats = json.loads(second_db.last_successful_run("daily")["stats_json"])
        assert saved_stats["embedding_cache_hits"] == papers


def test_explicit_cli_user_binds_daily_extra_and_status(inputs, isolated_home, monkeypatch, capsys):
    from paperglean.cli import main

    monkeypatch.delenv("PAPERGLEAN_USER")
    (isolated_home / "bob").mkdir()
    reader = user_paths("bob")
    other = user_paths("alice")
    shutil.copyfile(ROOT / "tests/fixtures/profile_with_seeds.yaml", reader.profile)
    reader.user_settings.write_text("embedding: {dimensions: 2}\n")

    def collect(db, *_):
        assert user_paths() == reader
        assert load_settings().embedding.dimensions == 2
        db.upsert_paper(_record("Selected reader paper"))
        _background(db)

    monkeypatch.setattr("paperglean.embed.create_embedding_client", lambda _: Embeddings())
    monkeypatch.setattr("paperglean.cards.local_date", lambda _: DAY)
    monkeypatch.setattr("paperglean.daily.collect_feed", collect)
    monkeypatch.setattr("paperglean.daily.extract_paper", lambda *_, **__: None)
    for options in ([], ["--extra"]):
        assert main(["--user", "bob", "daily", *options]) == 0
        assert "run_date" in json.loads(capsys.readouterr().out)
    assert main(["--user", "bob", "status"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert [(run["job"], run["status"]) for run in status["recent_runs"]] == [
        ("extra", "succeeded"), ("daily", "succeeded"),
    ]
    assert json.loads(reader.interest_model.read_text())["report"] == status["interest"]
    assert (reader.gate_dir / "t_icl.yaml").is_file()
    with Database.read_only(reader.db) as db:
        assert db.find_paper_by_title("Selected reader paper").status == Status.EMBEDDED
    assert not list(other.directory.iterdir())
    with pytest.raises(ValueError, match="Select a PaperGlean user"):
        user_paths()


def test_daily_continues_and_revisits_the_arxiv_window_after_a_partial_fetch(inputs, monkeypatch, tmp_path, caplog):
    settings, profile = inputs
    requested = {}
    failure_day = DAY + timedelta(days=2)
    next_day = DAY + timedelta(days=3)
    record = _record("Paper saved before arXiv failure")

    class Adapter:
        def __init__(self, categories, *, until):
            self.until = until

        def fetch(self, *, since, limit=None):
            requested[self.until] = since
            if self.until == failure_day:
                yield record
                raise SourceError("arXiv", "incomplete results page", 503)

    monkeypatch.setattr("paperglean.papers.arxiv.ArxivAdapter", Adapter)
    monkeypatch.setattr("paperglean.daily.extract_paper", lambda *_, **__: None)

    gate_dir = tmp_path / "gate"
    with Database(":memory:") as db:
        start = run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=gate_dir)
        partial = run_daily(db, settings, profile, Embeddings(), failure_day, gate_dir=gate_dir)
        error = "arXiv: incomplete results page"
        assert start["feeds"]["arxiv"]["completed"]
        assert partial["feeds"]["arxiv"]["error"] == error
        assert partial["feeds"]["arxiv"]["added"] == 1
        assert partial["embedded"] == 1
        assert db.find_paper_by_title(record.title).status == Status.EMBEDDED
        assert db.last_successful_run("daily")["status"] == "succeeded"
        persisted = json.loads(db.last_successful_run("daily")["stats_json"])
        assert persisted["feeds"]["arxiv"]["error"] == error
        assert status_report(db, failure_day, gate_dir)["recent_runs"][0]["arxiv_error"] == error
        assert error in caplog.text

        run_daily(db, settings, profile, Embeddings(), next_day, gate_dir=gate_dir)

    assert requested[next_day] == requested[failure_day] == DAY - timedelta(days=1)


def test_arxiv_preserves_the_first_window_until_a_fetch_completes(inputs, monkeypatch):
    settings, profile = inputs
    monkeypatch.setattr("paperglean.papers.arxiv.ArxivAdapter.fetch", lambda *args, **kwargs: ())
    next_day = DAY + timedelta(days=3)
    with Database(":memory:") as db:
        run_id = db.start_run("daily")
        first = {}
        collect_feed(db, settings, profile, registry.get("arxiv"), DAY, first)
        assert first["since"] == "2026-11-19"
        db.finish_run(run_id, stats={
            "run_date": DAY.isoformat(), "arxiv": {"since": first["since"], "error": "arXiv API unavailable"},
        })
        stats = {}
        collect_feed(db, settings, profile, registry.get("arxiv"), next_day, stats)
    assert stats["since"] == first["since"]


def test_daily_counts_retryable_extraction_only_for_the_current_run(inputs, monkeypatch, tmp_path):
    settings, profile = inputs
    settings = replace(settings, try_factor=1)
    selections = []

    def extract(db, _client, _settings, paper_id, **_):
        if not selections:
            db.set_status(paper_id, Status.EXTRACT_FAILED, "PDF: HTTP 403")
        selections.append(paper_id)

    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    monkeypatch.setattr("paperglean.daily.extract_paper", extract)
    gate_dir = tmp_path / "gate"
    with Database(tmp_path / "db.sqlite") as db:
        _background(db)
        db.upsert_paper(_record("First paper"))
        db.upsert_paper(_record("Later paper"))
        first = run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=gate_dir)
        second = run_daily(db, settings, profile, Embeddings(), DAY, force=True, gate_dir=gate_dir)

    # The Interest loop tries both Members; a forced run tries again only the one whose failure was not permanent.
    assert len(selections) == 3
    assert selections[2] == selections[1] != selections[0]
    assert (first["topics"]["t_icl"]["extract_failed"], second["topics"]["t_icl"]["extract_failed"]) == (2, 1)
    assert first["topics"]["t_icl"]["unread"] == 2 and second["topics"]["t_icl"]["unread"] == 1
    for stats in (first, second):
        assert stats["topics"]["t_icl"]["read"] == stats["queues"]["interest.arxiv/t_icl"]["cards"] == 0
        assert stats["topics"]["t_icl"]["empty"] == {"interest.arxiv/t_icl": {"missing": 2, "reason": "ran_out"}}


def test_daily_resumes_and_cards_feedback_and_review_stay_consistent(inputs, monkeypatch, tmp_path):
    settings, profile = inputs
    # The screenings place every paper outside the topics; Membership decides, so they are cards all the same.
    calls = []
    output = json.loads((ROOT / "tests/fixtures/screen/suggested.json").read_text())

    def extract(_db, _client, _settings, paper_id, **_):
        return Extraction(paper_id=paper_id, method=ExtractionMethod.HTML, intro="Intro")

    def screen(paper, _extraction, _profile, _settings):
        calls.append(paper.id)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        score = {1: 3, 2: 5}[paper.id]
        return Screening(paper_id=paper.id, llm_model="offline", profile_hash=profile.hash,
                         output=_scored(output, score),
                         tokens_in=100, tokens_cached=25, tokens_out=10)

    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    monkeypatch.setattr("paperglean.daily.extract_paper", extract)
    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    gate_dir = tmp_path / "gate"
    with Database(tmp_path / "db.sqlite") as db:
        for number in range(2):
            db.upsert_paper(_record(f"Paper {number}"))
        _background(db)
        with pytest.raises(RuntimeError, match="interrupted"):
            run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=gate_dir)
        assert read_cards(db, profile, DAY) == {"date": str(DAY), "status": "pending", "cards": []}
        stats = run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=gate_dir)
        assert calls == [1, 2, 2]
        queue = stats["queues"]["interest.arxiv/t_icl"]
        assert (queue["cards"], queue["adjacent"]) == (2, 0)
        assert stats["topics"]["t_icl"]["read"] == 1
        assert stats["llm"] == {"calls": 1, "tokens_in": 100, "tokens_cached": 25, "tokens_out": 10}
        cards = read_cards(db, profile, DAY)
        validator = Draft202012Validator(json.loads((RESOURCES / "cards.schema.json").read_text()))
        validator.validate(cards)
        assert [card["paper_id"] for card in cards["cards"]] == [2, 1]
        assert [card["ref"] for card in cards["cards"]] == [f"{DAY}/1", f"{DAY}/2"]
        gist = output["summary"]["gist"]
        assert cards["cards"][0]["gist"] == gist
        write_feedback(db, f"{DAY}/1", interest=5, quality=2, note="Too routine")
        write_feedback(db, "2", interest=0)
        write_feedback(db, f"{DAY}/2", quality=5, interest=5)
        assert read_cards(db, profile, DAY)["cards"][0]["feedback"] == {
            "interest": None, "quality": 2, "note": "Too routine", "read": False, "read_at": None,
            "deep_marked_at": None, "deep_done_at": None,
        }
        with pytest.raises(ValueError, match="No card"):
            write_feedback(db, "3", interest=5)
        with pytest.raises(ValueError, match="1 to 5"):
            write_feedback(db, f"{DAY}/1", quality=6)
        report = quality_review(db, settings, profile)
        assert report["agreement"]["overall"]["spearman"] == pytest.approx(-1)
        assert len(report["quality_disagreements"]) == 2
        assert report["new_topic_candidates"][0]["paper_id"] == 1
        assert explore_auc(db)["auc"] is None
        assert status_report(db, DAY, gate_dir)["llm_last_7_days"]["calls"] == 2
        assert run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=gate_dir) is None
        run_daily(db, settings, profile, Embeddings(), DAY, force=True, gate_dir=gate_dir)
        assert calls == [1, 2, 2]
        assert read_cards(db, profile, DAY)["cards"][0]["feedback"]["note"] == "Too routine"


def test_daily_keeps_rejected_screenings_without_card_numbers(inputs, monkeypatch, tmp_path):
    settings, profile = inputs
    output = json.loads((ROOT / "tests/fixtures/screen/matched.json").read_text())

    def extract(_db, _client, _settings, paper_id, **_):
        return Extraction(paper_id=paper_id, method=ExtractionMethod.HTML, intro="Intro")

    def screen(paper, _extraction, _profile, _settings):
        score = 2 if paper.title == "Paper 0" else 4
        return Screening(paper_id=paper.id, llm_model="offline", profile_hash=profile.hash,
                         output=_scored(output, score))

    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    monkeypatch.setattr("paperglean.daily.extract_paper", extract)
    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    with Database(tmp_path / "db.sqlite") as db:
        for number in range(3):
            db.upsert_paper(_record(f"Paper {number}"))
        _background(db)
        stats = run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=tmp_path / "gate")
        low = db.find_paper_by_title("Paper 0")
        row = db.conn.execute(
            "SELECT passed, reject_reason, card_no FROM screenings WHERE paper_id = ?", (low.id,)
        ).fetchone()
        cards = read_cards(db, profile, DAY)["cards"]

    # Identical papers: the loop takes the lowest paper id first. The paper under the floor is rejected and the
    # loop screens one more to fill the slot.
    topic = stats["topics"]["t_icl"]
    assert (topic["read"], topic["reserve"], topic["eligible"], topic["excluded"], topic["cards"]) == (
        3, 0, 3, {"below_floor": 1}, 2,
    )
    assert tuple(row) == (0, "low_quality", None)
    assert low.status == Status.REJECTED
    assert [card["ref"] for card in cards] == [f"{DAY}/1", f"{DAY}/2"]
    assert low.id not in {card["paper_id"] for card in cards}


class _RanksOnly(Interest):
    """Interest that ranks papers by id and has validated only the given Topics."""

    def __init__(self, topics):
        self.topics = frozenset(topics)

    def values(self, ctx, topic_id, paper_ids):
        return {paper_id: paper_id / 1000 for paper_id in paper_ids}

    def ranked_topics(self, ctx):
        return self.topics


def test_each_topic_draws_interest_tiers_only_when_it_ranks_by_interest(inputs, monkeypatch, tmp_path):
    settings, profile = inputs
    topic, = profile.active_topics
    profile = _set_interest(replace(profile, topics=(topic, _second_topic(topic))), {"arxiv": 2})
    output = json.loads((ROOT / "tests/fixtures/screen/matched.json").read_text())
    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    monkeypatch.setattr("paperglean.daily.extract_paper", lambda _db, _client, _settings, paper_id, **_: Extraction(
        paper_id=paper_id, method=ExtractionMethod.HTML))
    monkeypatch.setattr("paperglean.daily.screen_paper", lambda paper, _extraction, active, _settings: Screening(
        paper_id=paper.id, llm_model="offline", profile_hash=active.hash, output=output))
    monkeypatch.setattr("paperglean.daily.load_attributes", lambda _settings: Attributes(
        quality=ScreenedQuality(), interest=_RanksOnly({"t_icl"})))
    with Database(":memory:") as db:
        for number in range(4):
            db.upsert_paper(_record(f"arXiv {number}"))
            db.upsert_paper(_record(f"Second arXiv {number}"))
        _background(db)
        stats = run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=tmp_path / "gate")
        tiers = {card["title"]: card["why"]["coverage"]["tier"] for card in read_cards(db, profile, DAY)["cards"]}
    assert (stats["topics"]["t_icl"]["tiered"], stats["topics"]["t_second"]["tiered"]) == (True, False)
    assert sum(stats["topics"]["t_icl"]["tiers"].values()) == 2 and stats["topics"]["t_second"]["tiers"] == {}
    assert {title.startswith("Second") for title, tier in tiers.items() if tier is None} == {True}
    assert len(tiers) == 4


def test_daily_extra_appends_round_without_disrupting_daily(inputs, monkeypatch, tmp_path):
    settings, profile = inputs
    topic, = profile.active_topics
    profile = _set_interest(replace(
        profile, paths={"interest": True, "explore": True},
        topics=(topic, _second_topic(topic)),
        quotas={"explore": {"jmlr": 1}},
    ), {"arxiv": 1})
    # Screening places every paper under t_icl; Membership decides, so t_second's cards still fill its slot.
    output = json.loads((ROOT / "tests/fixtures/screen/matched.json").read_text())
    screened = []
    extracted = []

    def extract(_db, _client, _settings, paper_id, **_):
        extracted.append(paper_id)
        return Extraction(paper_id=paper_id, method=ExtractionMethod.HTML,
                          outline=("Intro",), intro="Intro", conclusion="Conclusion")

    def screen(paper, _extraction, _profile, _settings):
        screened.append(paper.id)
        return Screening(paper_id=paper.id, llm_model="offline", profile_hash=profile.hash,
                         output=_scored(output, 4),
                         tokens_in=50, tokens_cached=10, tokens_out=10)

    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    monkeypatch.setattr("paperglean.daily.extract_paper", extract)
    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    gate_dir = tmp_path / "gate"
    slots = {"interest.arxiv/t_icl", "interest.arxiv/t_second", "explore.jmlr"}
    with Database(tmp_path / "db.sqlite") as db:
        for number in range(3):
            db.upsert_paper(_record(f"Paper {number}"))
            db.upsert_paper(_record(f"Second paper {number}"))
        for number in range(3):
            db.upsert_paper(_record(f"Background journal {number}", Bucket.JOURNAL, venue="JMLR"))
        _background(db)
        daily_stats = run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=gate_dir)
        # The Interest loop screens one Member per slot, as every paper passes; Explore screens one paper.
        assert len(read_cards(db, profile, DAY)["cards"]) == 3
        assert len(extracted) == 2 + 1
        assert {topic_id: entry["read"] for topic_id, entry in daily_stats["topics"].items()} == {
            "t_icl": 1, "t_second": 1,
        }
        assert set(daily_stats["queues"]) == slots
        assert all(item["cards"] == item["quota"] == 1 for item in daily_stats["queues"].values())
        write_feedback(db, f"{DAY}/1", read=True, interest=5)
        extra_stats = run_daily(db, settings, profile, Embeddings(), DAY, extra=True, gate_dir=gate_dir)
        assert set(extra_stats["queues"]) == slots
        assert all(item["cards"] == 2 for item in extra_stats["queues"].values())
        # Nothing is screened twice. The extra round starts with all three Cards from the daily round.
        assert {entry["read"] for entry in extra_stats["topics"].values()} == {1}
        assert {entry["unread"] for entry in extra_stats["topics"].values()} == {2}
        assert {entry["covered"] for entry in extra_stats["topics"].values()} == {3}
        assert [tuple(row) for row in db.conn.execute("""
            SELECT queue_topic, COUNT(*) FROM screenings WHERE path = 'interest' AND card_no IS NOT NULL
            GROUP BY queue_topic ORDER BY queue_topic
        """)] == [("t_icl", 2), ("t_second", 2)]
        cards = read_cards(db, profile, DAY)["cards"]
        assert [card["ref"] for card in cards] == [f"{DAY}/{number}" for number in range(1, 7)]
        assert cards[0]["feedback"]["read"] is True
        assert cards[0]["feedback"]["interest"] == 5
        assert len(set(screened)) == len(extracted) == 6
        jobs = [row["job"] for row in db.conn.execute("SELECT job FROM runs ORDER BY id")]
        assert jobs == ["daily", "extra"]
        assert run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=gate_dir) is None
        status = status_report(db, DAY, gate_dir, profile=profile, settings=settings)
        assert status["paths"] == profile.paths
        assert [run["job"] for run in status["recent_runs"]] == ["extra", "daily"]
        queues = status["queues_last_7_days"][DAY.isoformat()]
        assert queues == {slot: {"cards": 1, "quota": 1, "adjacent": 0, "filled": True} for slot in slots}
        assert status["topics"]["t_second"]["covered"] == 6 and status["topics"]["t_second"]["unread"] == 1
        assert status["topics"]["t_second"]["last_run"] == {"read": 1, "cards": 1, "empty": {}, "tiered": False}
        assert status["interest_tiers"]["enabled"] is False
        interest_cards = [card for card in cards if card["path"] == "interest"]
        assert not any(card["why"]["screening"]["adjacent"] for card in cards)
        assert all(card["why"]["method"] == "coverage" for card in interest_cards)
        assert sorted(card["why"]["coverage"]["covered"] for card in interest_cards) == [0, 1, 3, 4]
        assert all(card["diversity"] is None for card in cards)
        assert read_summary(db, profile, gate_dir)["pool"]["last_run"]["job"] == "extra"



def test_status_counts_the_unread_members_the_next_run_reads(inputs, monkeypatch, tmp_path):
    """`status` counts each topic's unread Members as the next run's Interest loop does; it trains, embeds and
    screens nothing."""
    settings, profile = inputs
    topic, = profile.active_topics
    profile = _set_interest(replace(profile, topics=(topic, _second_topic(topic))), {"arxiv": 1})
    output = json.loads((ROOT / "tests/fixtures/screen/matched.json").read_text())
    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    monkeypatch.setattr("paperglean.daily.extract_paper", lambda _db, _client, _settings, paper_id, **_: Extraction(
        paper_id=paper_id, method=ExtractionMethod.HTML, outline=("Intro",), intro="Intro", conclusion="Conclusion",
    ))
    monkeypatch.setattr("paperglean.daily.screen_paper", lambda paper, *_: Screening(
        paper_id=paper.id, llm_model="offline", profile_hash=profile.hash, output=output,
    ))
    gate_dir = tmp_path / "gate"
    with Database(tmp_path / "db.sqlite") as db:
        before = status_report(db, DAY, gate_dir, profile=profile, settings=settings)
        # No Membership Model yet: nothing to count.
        assert before["topics"]["t_icl"]["unread"] is None and before["topics"]["t_icl"]["covered"] == 0
        for number in range(5):
            db.upsert_paper(_record(f"Paper {number}"))
        for number in range(3):
            db.upsert_paper(_record(f"Second paper {number}"))
        _background(db)
        run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=gate_dir)

        def no_calls(*_args, **_kwargs):
            pytest.fail("status must not train, fetch or screen")

        names = ("train_membership", "extract_paper", "screen_paper")
        kept = {name: getattr(daily, name) for name in names}
        for name in names:
            monkeypatch.setattr(daily, name, no_calls)
        status = status_report(db, DAY, gate_dir, profile=profile, settings=settings)
        # The run screened one Member per slot: 4 + 2 are left.
        assert {topic_id: entry["unread"] for topic_id, entry in status["topics"].items()} == {
            "t_icl": 4, "t_second": 2,
        }
        assert {topic_id: entry["covered"] for topic_id, entry in status["topics"].items()} == {
            "t_icl": 2, "t_second": 2,
        }
        unvalidated = {
            "ranked": False, "cv_auc": None, "examples": {"positive": 0, "weak_negative": 0, "negative": 0},
            "reason": "needs 10 engaged and 10 not-engaged cards (has 0 and 0)",
        }
        assert status["interest_tiers"] == {
            "enabled": False, "topics": {"t_icl": unvalidated, "t_second": unvalidated},
            "within_topic_auc": None, "min_interest_auc": settings.select.min_interest_auc,
            "note": "No Topic has passed its own Interest validation yet, so Interest Slots are untiered; "
                    "`topics` says why.",
            "explore_enabled": False, "explore_auc": None,
        }
        assert status_report(db, DAY, gate_dir, profile=profile)["interest_tiers"] is None
        # Past the feed window the next run would age every unread Member out first, and the cards leave the window.
        late = DAY + timedelta(days=max(settings.arxiv_window_days, settings.select.window_days) + 1)
        late_topics = status_report(db, late, gate_dir, profile=profile, settings=settings)["topics"]
        assert {(entry["unread"], entry["covered"]) for entry in late_topics.values()} == {(0, 0)}
        # The next run finds exactly what status counted.
        for name, value in kept.items():
            monkeypatch.setattr(daily, name, value)
        monkeypatch.setattr(daily, "extract_paper", lambda *_, **__: None)
        following = run_daily(db, settings, profile, Embeddings(), DAY + timedelta(days=1), gate_dir=gate_dir)
        assert {topic_id: entry["unread"] for topic_id, entry in following["topics"].items()} == {
            "t_icl": 4, "t_second": 2,
        }

def test_daily_run_validates_interest_and_records_its_probability(inputs, monkeypatch, tmp_path):
    """Each run validates Interest and records its scores in the Cards."""
    settings, profile = inputs
    settings = replace(settings, interest=replace(settings.interest, min_examples=2))
    profile = _set_interest(profile, {"arxiv": 4})
    output = json.loads((ROOT / "tests/fixtures/screen/matched.json").read_text())

    class Spread(Embeddings):
        """Members of t_icl that differ along the second axis: "Paper n" at [1, (n - 4) / 10]."""

        def embed(self, texts):
            return np.array([
                [1.0, (int(text.split()[1]) - 4) / 10] if text.startswith("Paper ") else row
                for text, row in zip(texts, super().embed(texts))
            ])

    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    monkeypatch.setattr("paperglean.daily.extract_paper", lambda _db, _client, _settings, paper_id, **_: Extraction(
        paper_id=paper_id, method=ExtractionMethod.HTML, outline=("Intro",), intro="Intro", conclusion="Conclusion",
    ))
    monkeypatch.setattr("paperglean.daily.screen_paper", lambda paper, *_: Screening(
        paper_id=paper.id, llm_model="offline", profile_hash=profile.hash, output=output,
        tokens_in=1, tokens_cached=0, tokens_out=1,
    ))
    gate_dir = tmp_path / "gate"
    with Database(tmp_path / "db.sqlite") as db:
        papers = {number: db.upsert_paper(_record(f"Paper {number}")) for number in range(9)}
        _background(db)
        first = run_daily(db, settings, profile, Spread(), DAY, gate_dir=gate_dir)
        assert first["attributes"]["interest"]["state"] == "prior"
        cards = read_cards(db, profile, DAY)["cards"]
        assert len(cards) == 4 and {card["why"]["coverage"]["interest"] for card in cards} == {0.5}
        assert first["topics"]["t_icl"]["tiered"] is False and first["topics"]["t_icl"]["tiers"] == {}
        # The reader engages with the two cards highest on the second axis and only reads the other two.
        number = {paper_id: n for n, paper_id in papers.items()}
        ranked = sorted(cards, key=lambda card: -number[card["paper_id"]])
        for card in ranked[:2]:
            write_feedback(db, card["ref"], deep=True)
        for card in ranked[2:]:
            write_feedback(db, card["ref"], read=True)

        second = run_daily(db, settings, profile, Spread(), DAY + timedelta(days=1), gate_dir=gate_dir)
        report = second["attributes"]["interest"]
        assert report["state"] == "ready" and report["examples"]["positive"] == 2
        assert report["examples"]["weak_negative"] == 2 and "trained_at" not in report
        assert interest_status(user_paths().interest_model)["cv_auc_within_topic"] == report["cv_auc_within_topic"]
        model = InterestModel.from_context(RunContext(db, settings, profile, DAY + timedelta(days=1)))
        new_cards = read_cards(db, profile, DAY + timedelta(days=1))["cards"]
        assert new_cards
        used = {card["paper_id"]: card["why"]["coverage"]["interest"] for card in new_cards}
        assert used == pytest.approx({pid: value.value for pid, value in model.scores(list(used), "t_icl").items()}, abs=1e-4)  # cards round to 4 decimals
        assert len(set(used.values())) == len(used) and 0.5 not in used.values()
        # Picks draw Interest tiers only when the model ranks papers within a topic well enough.
        tiered = report["cv_auc_within_topic"] >= settings.select.min_interest_auc
        assert second["topics"]["t_icl"]["tiered"] is tiered
        assert sum(second["topics"]["t_icl"]["tiers"].values()) == (second["topics"]["t_icl"]["read"] if tiered else 0)
        assert all((card["why"]["coverage"]["tier"] is not None) is tiered for card in new_cards)


def test_status_counts_only_on_topic_cards_toward_a_quota_and_reads_older_runs(tmp_path):
    slot = "interest.arxiv/t_icl"
    earlier = DAY - timedelta(days=1)
    with Database(":memory:") as db:
        # A run stored before adjacent cards were counted has no `adjacent` key.
        db.finish_run(db.start_run("daily"), stats={
            "run_date": earlier.isoformat(), "queues": {slot: {"cards": 2, "quota": 2}},
        })
        db.finish_run(db.start_run("daily"), stats={
            "run_date": DAY.isoformat(), "queues": {slot: {"cards": 2, "quota": 2, "adjacent": 1}},
        })
        queues = status_report(db, DAY, tmp_path)["queues_last_7_days"]
    assert queues == {
        earlier.isoformat(): {slot: {"cards": 2, "quota": 2, "filled": True}},
        DAY.isoformat(): {slot: {"cards": 2, "quota": 2, "adjacent": 1, "filled": False}},
    }


def test_extra_round_with_quota_fills_only_that_queue(inputs, monkeypatch, tmp_path):
    settings, profile = inputs
    topic, = profile.active_topics
    # Both topics list JMLR as a published venue with no daily count, so only an extra round picks from it.
    profile = _set_interest(replace(
        profile, paths={"interest": True, "explore": True},
        topics=(topic, _second_topic(topic)),
        quotas={"explore": {"jmlr": 1}},
    ), {"arxiv": 1, "published": 0}, ["jmlr"])
    output = json.loads((ROOT / "tests/fixtures/screen/matched.json").read_text())

    def extract(_db, _client, _settings, paper_id, **_):
        return Extraction(paper_id=paper_id, method=ExtractionMethod.HTML)

    def screen(paper, _extraction, active_profile, _settings):
        return Screening(paper_id=paper.id, llm_model="offline", profile_hash=active_profile.hash, output=output)

    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    monkeypatch.setattr("paperglean.daily.extract_paper", extract)
    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    gate_dir = tmp_path / "gate"
    with Database(":memory:") as db:
        for number in range(3):
            db.upsert_paper(_record(f"arXiv {number}"))
            db.upsert_paper(_record(f"Second arXiv {number}"))
            db.upsert_paper(_record(f"Second journal {number}", Bucket.JOURNAL, venue="JMLR"))
            db.upsert_paper(_record(f"Background journal {number}", Bucket.JOURNAL, venue="JMLR"))
        _background(db)
        interest = RoundQuota(PathKind.INTEREST, "published", 2, "t_second")
        with pytest.raises(RuntimeError, match="run `paperglean daily` first"):
            run_daily(db, settings, profile, Embeddings(), DAY, extra=True, gate_dir=gate_dir, quota=interest)
        assert db.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0
        run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=gate_dir)
        assert len(read_cards(db, profile, DAY)["cards"]) == 3

        stats = run_daily(db, settings, profile, Embeddings(), DAY, extra=True, gate_dir=gate_dir, quota=interest)
        assert set(stats["queues"]) == {"interest.published/t_second"}
        assert stats["queues"]["interest.published/t_second"]["cards"] == 2
        # The round screens only its queue's Members: t_second's journal papers, which the profile's counts skip.
        assert (stats["topics"]["t_second"]["read"], stats["topics"]["t_icl"]["read"]) == (2, 0)
        assert stats["topics"]["t_second"]["unread"] == 3
        explore = RoundQuota(PathKind.EXPLORE, "jmlr", 1)
        stats = run_daily(db, settings, profile, Embeddings(), DAY, extra=True, gate_dir=gate_dir, quota=explore)
        assert set(stats["queues"]) == {"explore.jmlr"}
        assert stats["queues"]["explore.jmlr"]["cards"] == 2
        assert [tuple(row) for row in db.conn.execute("""
            SELECT queue, queue_topic, COUNT(*) FROM screenings WHERE card_no > 3
            GROUP BY queue, queue_topic ORDER BY queue
        """)] == [("explore.jmlr", None, 1), ("interest.published", "t_second", 2)]
        assert len(read_cards(db, profile, DAY)["cards"]) == 6
        jobs = [row["job"] for row in db.conn.execute("SELECT job FROM runs ORDER BY id")]
        assert jobs == ["daily", "extra", "extra"]


@pytest.mark.parametrize("removed", [{}, {"arxiv": 0}])
def test_same_day_quota_edits_preserve_cards_for_extra_and_force(inputs, monkeypatch, tmp_path, removed):
    settings, profile = inputs
    profile = _set_interest(profile, {"arxiv": 1, "published": 1}, ["jmlr"])
    output = json.loads((ROOT / "tests/fixtures/screen/matched.json").read_text())

    def extract(_db, _client, _settings, paper_id, **_):
        return Extraction(paper_id=paper_id, method=ExtractionMethod.HTML)

    def screen(paper, _extraction, active_profile, _settings):
        return Screening(paper_id=paper.id, llm_model="offline", profile_hash=active_profile.hash, output=output)

    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    monkeypatch.setattr("paperglean.daily.extract_paper", extract)
    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    edited = _set_interest(profile, {"published": 1, **removed}, ["jmlr"])
    with Database(":memory:") as db:
        for number in range(3):
            db.upsert_paper(_record(f"arXiv {number}"))
            db.upsert_paper(_record(f"Journal {number}", Bucket.JOURNAL, venue="JMLR"))
        _background(db)
        gate_dir = tmp_path / "gate"
        initial = run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=gate_dir)
        assert set(initial["queues"]) == {"interest.arxiv/t_icl", "interest.published/t_icl"}
        write_feedback(db, f"{DAY}/1", read=True, interest=4)
        cards = read_cards(db, profile, DAY)["cards"]
        assert len(cards) == 2

        extra = run_daily(db, settings, edited, Embeddings(), DAY, extra=True, gate_dir=gate_dir)
        assert set(extra["queues"]) == {"interest.published/t_icl"}
        assert extra["queues"]["interest.published/t_icl"]["cards"] == 2
        after_extra = read_cards(db, edited, DAY)["cards"]
        assert len(after_extra) == 3
        assert after_extra[:2] == cards
        assert [tuple(row) for row in db.conn.execute("""
            SELECT queue, queue_topic, card_no FROM screenings WHERE card_no IS NOT NULL ORDER BY card_no
        """)] == [("interest.arxiv", "t_icl", 1), ("interest.published", "t_icl", 2),
                  ("interest.published", "t_icl", 3)]

        forced = run_daily(db, settings, edited, Embeddings(), DAY, force=True, gate_dir=gate_dir)
        assert set(forced["queues"]) == {"interest.published/t_icl"}
        assert forced["topics"]["t_icl"]["cards"] == 0
        assert read_cards(db, edited, DAY)["cards"] == after_extra


@pytest.mark.parametrize("topics", ["none", "short", "mixed"])
def test_explore_daily_uses_gate_when_topics_have_enough_seeds(inputs, monkeypatch, tmp_path, topics):
    settings, profile = inputs
    (topic,) = profile.topics
    short_topic = replace(topic, id="t_short", seeds=topic.seeds[:4])
    configured = {"none": (), "short": (short_topic,), "mixed": (topic, short_topic)}
    profile = replace(
        profile, paths={"interest": False, "explore": True}, topics=configured[topics],
        quotas={**profile.quotas, "explore": {"jmlr": 1}},
    )
    output = json.loads((ROOT / "tests/fixtures/screen/suggested.json").read_text())

    def extract(_db, _client, _settings, paper_id, **_):
        return Extraction(paper_id=paper_id, method=ExtractionMethod.HTML)

    def screen(paper, _extraction, _profile, _settings):
        return Screening(paper_id=paper.id, llm_model="offline", profile_hash=profile.hash, output=output)

    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    monkeypatch.setattr("paperglean.daily.extract_paper", extract)
    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    gate_dir = tmp_path / "gate"
    with Database(":memory:") as db:
        db.upsert_paper(_record("arXiv paper"))
        for number in range(2):
            db.upsert_paper(_record(f"Background journal {number}", Bucket.JOURNAL, venue="JMLR"))
        for extra in (False, True):
            stats = run_daily(db, settings, profile, Embeddings(), DAY, extra=extra, gate_dir=gate_dir)
            assert set(stats["queues"]) == {"explore.jmlr"}
            assert stats["queues"]["explore.jmlr"]["candidates"] == 1

        cards = read_cards(db, profile, DAY)
        validator = Draft202012Validator(json.loads((RESOURCES / "cards.schema.json").read_text()))
        validator.validate(cards)
        assert len(cards["cards"]) == 2
        assert all(card["path"] == "explore" for card in cards["cards"])
        # No feedback yet: each card's Interest rests on its prior.
        assert all(card["interest_prior"] is True for card in cards["cards"])
        if topics == "mixed":
            assert all(1.0 <= card["interest"] <= 5.0 for card in cards["cards"])
            assert {row["topic_id"] for row in membership_status(gate_dir)} == {topic.id}
            assert all(row["gate_topic_id"] == topic.id for row in db.conn.execute("SELECT gate_topic_id FROM screenings"))
        else:
            assert all(card["interest"] == 2.3 for card in cards["cards"])
            assert not (gate_dir / "models").exists()
            assert all(row["gate_topic_id"] is None for row in db.conn.execute("SELECT gate_topic_id FROM screenings"))


def test_forced_daily_on_a_filled_day_points_to_an_extra_round(inputs, monkeypatch, tmp_path, caplog):
    settings, profile = inputs
    output = json.loads((ROOT / "tests/fixtures/screen/matched.json").read_text())

    def extract(_db, _client, _settings, paper_id, **_):
        return Extraction(paper_id=paper_id, method=ExtractionMethod.HTML)

    def screen(paper, _extraction, active, _settings):
        return Screening(paper_id=paper.id, llm_model="offline", profile_hash=active.hash, output=output)

    def notices():
        found = [record for record in caplog.records if record.getMessage() == FILLED_NOTICE]
        caplog.clear()
        return len(found)

    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    monkeypatch.setattr("paperglean.daily.extract_paper", extract)
    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    gate_dir = tmp_path / "gate"
    raised = _set_interest(profile, {"arxiv": 5})
    with Database(":memory:") as db:
        for number in range(6):
            db.upsert_paper(_record(f"Paper {number}"))
        _background(db)
        daily = run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=gate_dir)
        assert notices() == 0
        forced = run_daily(db, settings, profile, Embeddings(), DAY, force=True, gate_dir=gate_dir)
        assert notices() == 1
        assert forced["topics"]["t_icl"]["cards"] == 0
        assert set(forced) <= set(daily)
        stored = json.loads(db.last_successful_run("daily")["stats_json"])
        assert stored == forced
        # Neither an extra round nor a forced run with a slot still short of its quota says so.
        run_daily(db, settings, profile, Embeddings(), DAY, extra=True, gate_dir=gate_dir)
        assert notices() == 0
        topped_up = run_daily(db, settings, raised, Embeddings(), DAY, force=True, gate_dir=gate_dir)
        assert notices() == 0
        assert topped_up["topics"]["t_icl"]["cards"] == 1


def test_daily_extra_before_daily_success_runs_as_daily(inputs, monkeypatch, tmp_path):
    settings, profile = inputs
    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    with Database(tmp_path / "db.sqlite") as db:
        stale = db.start_run("daily")
        db.conn.execute("UPDATE runs SET stats_json = ? WHERE id = ?",
                        (json.dumps({"run_date": DAY.isoformat(), "queues": {}}), stale))
        assert run_daily(db, settings, profile, Embeddings(), DAY, extra=True, gate_dir=tmp_path / "gate")
        rows = db.conn.execute("SELECT job, status, error FROM runs ORDER BY id").fetchall()
        assert [tuple(row) for row in rows] == [
            ("daily", "failed", "Interrupted daily run"), ("daily", "succeeded", None),
        ]


def test_ingest_is_incremental_and_embeds_and_counts_raw_labels(inputs, monkeypatch, tmp_path):
    settings, _ = inputs
    settings = replace(settings, decision_overrides={"colt-2025": {"Unusual": DecisionType.ORAL}})
    records = [_record("Conference title", Bucket.CONFERENCE, venue="COLT", venue_year=2025,
                       decision_raw="Unusual", decision_type=DecisionType.UNTIERED)]

    class Adapter:
        def __init__(self, name, match, year, **_):
            assert (name, year) == ("COLT", 2025)

        def fetch(self, *, since, limit):
            assert since is None
            return iter(records[:limit])

    monkeypatch.setattr("paperglean.sources.pmlr.PmlrAdapter", Adapter)
    monkeypatch.setattr("paperglean.sources.pmlr.editions", lambda *_: [2026, 2025])
    with Database(tmp_path / "db.sqlite") as db:
        assert ingest(db, settings, Embeddings(), "colt", today=DAY, year=2025, limit=1) == {
            "since": None, "embedded": 1, "embedding_cache_hits": 0, "embedding_retries": 0,
            "fetched": 1, "added": 1,
            "decision_types": {"oral": 1}, "decision_raw": {"Unusual": 1},
        }
        paper = db.find_paper_by_title("Conference title")
        assert paper.status == Status.EMBEDDED
        assert paper.decision_type == DecisionType.ORAL
        rerun = ingest(db, settings, Embeddings(), "colt", today=DAY, year=2025, limit=1)
        assert (rerun["added"], rerun["embedded"], rerun["decision_raw"]) == (0, 0, {"Unusual": 1})
        assert ingest_list(db) == [{
            "id": "colt-2025", "papers": 1,
            "last_ingested_at": db.last_successful_run("ingest:colt-2025")["finished_at"],
        }]


def test_openreview_ingest_defaults_to_newest_edition_and_supports_five(inputs, monkeypatch, tmp_path):
    settings, _ = inputs
    editions = []

    class Adapter:
        def __init__(self, name, year, **_):
            self.edition = f"{name.lower()}-{year}"

        def fetch(self, *, since=None, limit=None):
            if limit is None:
                editions.append(self.edition)
            if self.edition == "iclr-2027":
                return iter(())
            year = int(self.edition.split("-")[1])
            return iter([_record(f"ICLR paper {year}", Bucket.CONFERENCE, venue="ICLR",
                                 venue_year=year, decision_type=DecisionType.POSTER)])

    monkeypatch.setattr("paperglean.sources.openreview.OpenReviewAdapter", Adapter)
    today = date(2026, 11, 22)
    with Database(tmp_path / "db.sqlite") as db:
        assert ingest(db, settings, Embeddings(), "iclr", today=today)["added"] == 1
        assert ingest(db, settings, Embeddings(), "iclr", today=today, year=2022)["added"] == 1
        with pytest.raises(ValueError, match="ICLR ingest supports 2022–2026"):
            ingest(db, settings, Embeddings(), "iclr", today=today, year=2021)
        with pytest.raises(ValueError, match="ICLR 2027 has no accepted papers yet; the newest is 2026"):
            ingest(db, settings, Embeddings(), "iclr", today=today, year=2027)
    assert editions == ["iclr-2026", "iclr-2022"]


def test_journal_backfill_and_since_after_success(inputs, tmp_path, monkeypatch):
    settings, _ = inputs
    dates = []

    class Adapter:
        def fetch(self, *, since, limit):
            dates.append(since)
            return iter(())

    monkeypatch.setattr("paperglean.sources.jmlr.JmlrAdapter", Adapter)
    with Database(tmp_path / "db.sqlite") as db:
        ingest(db, settings, Embeddings(), "jmlr", today=DAY)
        last = date.fromisoformat(db.last_successful_run("ingest:jmlr")["finished_at"][:10])
        ingest(db, settings, Embeddings(), "jmlr", today=DAY)
    assert dates == [date(2023, 11, 21), last + timedelta(days=1)]


def test_journal_ingest_applies_venue_and_edition_decision_overrides(inputs, tmp_path, monkeypatch):
    settings, _ = inputs
    settings = replace(settings, decision_overrides={
        "jmlr": {"Featured": DecisionType.SPOTLIGHT, "*": DecisionType.POSTER},
        "jmlr-2025": {"Featured": DecisionType.ORAL},
    })
    records = [
        _record("Featured 2025", Bucket.JOURNAL, venue="JMLR", venue_year=2025, decision_raw="Featured"),
        _record("Featured 2024", Bucket.JOURNAL, venue="JMLR", venue_year=2024, decision_raw="Featured"),
        _record("Regular 2025", Bucket.JOURNAL, venue="JMLR", venue_year=2025, decision_raw="Regular"),
    ]

    class Adapter:
        def fetch(self, *, since, limit):
            return iter(records)

    monkeypatch.setattr("paperglean.sources.jmlr.JmlrAdapter", Adapter)
    with Database(tmp_path / "db.sqlite") as db:
        ingest(db, settings, Embeddings(), "jmlr", today=DAY)
        tiers = {title: db.find_paper_by_title(title).decision_type for title in (record.title for record in records)}
    # The edition's label replaces the venue's; other labels fall back to the venue's `*`.
    assert tiers == {"Featured 2025": DecisionType.ORAL, "Featured 2024": DecisionType.SPOTLIGHT,
                     "Regular 2025": DecisionType.POSTER}


@pytest.mark.parametrize(("fail_openreview", "missing_model"), [(False, False), (True, False), (False, True)])
def test_check_warns_for_unregistered_schedule_but_only_fails_for_failed_probes(
    inputs, monkeypatch, capsys, fail_openreview, missing_model,
):
    settings, _ = inputs
    if missing_model:
        monkeypatch.delenv("LLM_MODEL")
        settings = load_settings()
    settings = replace(settings, env={"LLM_API_KEY": "offline", "EMBED_API_KEY": "offline"})

    def openreview():
        if fail_openreview:
            raise RuntimeError("Expired")
        return "Accepted"

    monkeypatch.setattr("paperglean.check._llm", lambda _: "Reachable")
    monkeypatch.setattr("paperglean.check._embedding", lambda _: "Reachable")
    monkeypatch.setattr("paperglean.check._openreview", openreview)
    monkeypatch.setattr("paperglean.check.create_embedding_client", lambda _: Embeddings())
    monkeypatch.setattr("paperglean.check.prepare_seeds", lambda *_: {})
    monkeypatch.setattr("paperglean.check.schedule_action", lambda *_, **__: {"registered": False})
    paths = user_paths()
    shutil.copyfile(ROOT / "tests/fixtures/profile_with_seeds.yaml", paths.profile)
    with Database(":memory:") as db:
        assert run_check(db, settings, paths, ROOT) == (not missing_model)
    output = capsys.readouterr().out
    assert f"PaperGlean user: {paths.user_id}" in output
    assert "WARN Schedule" in output
    assert "PASS Paths — interest on, explore on" in output
    assert ("WARN OpenReview token" in output) is fail_openreview
    assert ("FAIL LLM endpoint — requires LLM_MODEL" in output) is missing_model
    assert ("PASS LLM endpoint" in output) is not missing_model


def test_check_warns_about_missing_explore_only_seeds(inputs, monkeypatch, tmp_path, capsys):
    settings, _ = inputs
    settings = replace(settings, env={"LLM_API_KEY": "offline", "EMBED_API_KEY": "offline"})
    raw = yaml.safe_load((ROOT / "tests/fixtures/profile_with_seeds.yaml").read_text())
    raw["paths"] = {"interest": False}
    paths = user_paths()
    paths.profile.write_text(yaml.safe_dump(raw))
    monkeypatch.setattr("paperglean.check._llm", lambda _: "Reachable")
    monkeypatch.setattr("paperglean.check._embedding", lambda _: "Reachable")
    monkeypatch.setattr("paperglean.check._openreview", lambda: "Accepted")
    monkeypatch.setattr("paperglean.check.create_embedding_client", lambda _: Embeddings())
    monkeypatch.setattr("paperglean.check.resolve_seed", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("paperglean.check.schedule_action", lambda *_, **__: {"registered": False})
    with Database(":memory:") as db:
        assert run_check(db, settings, paths, ROOT)
    output = capsys.readouterr().out
    assert "PASS Paths — interest off, explore on" in output
    assert "WARN Seeds — Topic t_icl requires 5 distinct usable seeds (found 0)" in output


def test_render_scheduling_templates():
    schedule = Schedule(daily_at="09:00", timezone="UTC")
    paths = user_paths()
    linux = render_units("Linux", ROOT, schedule, "/usr/bin/uv", paths=paths)
    assert "OnCalendar=*-*-* 09:00:00 UTC" in linux["paperglean-alice.timer"]
    assert "Persistent=true" in linux["paperglean-alice.timer"]
    service = linux["paperglean-alice.service"]
    assert "run paperglean --user alice daily" in service
    assert f"WorkingDirectory={ROOT}" in service
    assert f'Environment="PAPERGLEAN_HOME={paths.home}"' in service
    assert f"StandardError=append:{paths.logs_dir / 'daily.err.log'}" in service
    (name, contents), = render_units("Darwin", ROOT, schedule, "/opt/homebrew/bin/uv", paths=paths).items()
    agent = plistlib.loads(contents.encode())
    assert name == agent["Label"] + ".plist"
    assert agent["Label"].endswith(".alice")
    assert agent["WorkingDirectory"] == str(ROOT)
    assert agent["StartInterval"] == 60
    assert "TZ=UTC /bin/date +%H:%M" in agent["ProgramArguments"][-1]
    assert "09:00" in agent["ProgramArguments"][-1]
    assert "run paperglean --user alice daily" in agent["ProgramArguments"][-1]
    assert agent["EnvironmentVariables"] == {"PAPERGLEAN_HOME": str(paths.home)}
    assert agent["StandardErrorPath"] == str(paths.logs_dir / "daily.err.log")


@pytest.mark.parametrize(("argv", "message"), [
    (["daily", "--quota", "interest.published=3"], "--quota needs --extra"),
    (["daily", "--extra", "--topic", "t_icl"], "--topic needs --quota"),
])
def test_daily_quota_options_need_an_extra_round(argv, message, capsys):
    from paperglean.cli import main

    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def _scored(output, score):
    """`output` with originality and significance both rated `score`, so its composed Quality is `score`."""
    quality = output["quality"]
    return {**output, "quality": {
        **quality, "originality": {**quality["originality"], "rating": score},
        "significance": {**quality["significance"], "rating": score},
    }}
