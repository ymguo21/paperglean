"""Stages of the daily run tested on their own: opening a run, queue planning and the Explore candidate loop."""

import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from paperglean.attributes import ConstantInterest, RunContext, load_attributes
from paperglean.attributes.base import InterestScore
from paperglean.config import load_settings
from paperglean.daily import (
    FILLED_NOTICE, DailyRun, open_run, plan_round, regate_rejections, relabel_other_cards, screen_slots,
)
from paperglean.models import Bucket, Extraction, ExtractionMethod, Screening, SourceRecord, Status
from paperglean.pipeline.queues import QueuePlan, open_queues, plan_queues
from paperglean.pipeline.state import QueueStats, RunStats, TopicStats
from paperglean.profile import InterestQuota, load_profile
from paperglean.screen.llm import ScreeningError
from paperglean.store.db import Database
from paperglean.store.papers import InvalidStatusTransition

DAY = date(2026, 11, 21)
ROOT = Path(__file__).resolve().parents[1]
SLOT = "interest.arxiv/t_icl"
EXPLORE = "explore.jmlr"
OUTPUT = json.loads((ROOT / "tests/fixtures/screen/matched.json").read_text())


def _set_interest(profile, counts, venues=()):
    """The profile with every topic's `interest` set to `counts` (`published` picking from `venues`)."""
    interest = InterestQuota(counts=counts, venues=tuple(venues))
    return replace(profile, topics=tuple(replace(topic, interest=interest) for topic in profile.topics))


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = load_settings()
    loaded = load_profile(ROOT / "tests/fixtures/profile_with_seeds.yaml", settings.gate)
    profile = _set_interest(replace(
        loaded, topics=(loaded.active_topics[0],), paths={"interest": True, "explore": False},
        quotas={"explore": {}},
    ), {"arxiv": 2})
    return settings, profile


def _record(title):
    return SourceRecord(title=title, abstract="Abstract", authors=(), paper_date=DAY,
                        url="https://example.test/paper", bucket=Bucket.ARXIV, source="fixture", source_id=title)


def _stored(db, run: DailyRun) -> dict:
    return json.loads(db.conn.execute("SELECT stats_json FROM runs WHERE id = ?", (run.run_id,)).fetchone()[0])


def test_open_queues_carries_failures_over_from_the_days_previous_run(inputs):
    _, profile = inputs
    profile = _set_interest(profile, {"published": 1, "arxiv": 2}, ["jmlr", "iclr"])
    prior = {
        SLOT: {**QueueStats(quota=2).to_json(), "screened": 3, "cards": 2, "candidates": 4,
               "screen_failed": 1, "permanent_extract_failed": 2, "extract_failed": 3},
        "interest.removed/t_icl": QueueStats(quota=1, screen_failed=5).to_json(),
    }
    queues = open_queues(profile, prior)
    # Feeds come first, then the published papers of every listed venue as one queue.
    assert list(queues) == [SLOT, "interest.published/t_icl"]
    # Only failures carry over; screenings are counted again from the day's screenings.
    assert queues[SLOT] == QueueStats(quota=2, screen_failed=1, permanent_extract_failed=2, extract_failed=2)
    assert queues["interest.published/t_icl"] == QueueStats(quota=1)


def test_open_queues_accepts_a_previous_run_stored_before_adjacent_was_counted(inputs):
    _, profile = inputs
    prior = {key: value for key, value in QueueStats(quota=2, screen_failed=1, cards=2).to_json().items()
             if key != "adjacent"}
    queues = open_queues(profile, {SLOT: prior})
    assert queues[SLOT] == QueueStats(quota=2, screen_failed=1)
    assert queues[SLOT].adjacent == 0


def test_daily_plan_spends_what_is_left_of_the_days_try_budget():
    queues = {
        "partly_used": QueueStats(quota=2, screened=1, screen_failed=1, extract_failed=1, cards=1),
        "exhausted": QueueStats(quota=1, screened=2, extract_failed=2),
        "filled": QueueStats(quota=1, screened=1, cards=1),
        "untouched": QueueStats(quota=3),
    }
    plan = plan_queues(queues, 3, extra=False)
    assert plan.targets == {"partly_used": 2, "exhausted": 1, "filled": 1, "untouched": 3}
    assert plan.remaining == {"partly_used": 3, "exhausted": 0, "filled": 0, "untouched": 9}


def test_extra_plan_asks_for_quota_more_cards_with_a_fresh_budget():
    queues = {
        "filled": QueueStats(quota=2, screened=4, screen_failed=3, extract_failed=2, cards=2),
        "short": QueueStats(quota=1, screened=3, cards=0),
    }
    plan = plan_queues(queues, 3, extra=True)
    assert plan == QueuePlan(
        targets={"filled": 4, "short": 1}, remaining={"filled": 6, "short": 3}, adjacent_caps={"filled": 2, "short": 1},
    )


def test_adjacent_cards_do_not_count_toward_the_daily_target_up_to_the_cap():
    queues = {
        "short": QueueStats(quota=2, screened=3, cards=2, adjacent=1),
        "filled": QueueStats(quota=2, screened=3, cards=3, adjacent=1),
        "capped": QueueStats(quota=2, screened=2, cards=2, adjacent=2),
        "explore": QueueStats(quota=1, screened=1, cards=0),
    }
    assert [entry.on_topic for entry in queues.values()] == [1, 2, 0, 0]
    plan = plan_queues(queues, 3, extra=False)
    assert plan.targets == {"short": 2, "filled": 2, "capped": 2, "explore": 1}
    assert plan.adjacent_caps == {"short": 2, "filled": 2, "capped": 2, "explore": 1}
    # An adjacent card keeps a slot open within `quota * try_factor` until the day has `quota` of them; a slot
    # at its adjacent cap gets no budget even though tries are left.
    assert plan.remaining == {"short": 3, "filled": 0, "capped": 0, "explore": 2}
    assert [plan.done(slot, entry) for slot, entry in queues.items()] == [False, True, True, False]


def test_extra_plan_asks_for_quota_more_on_topic_cards_and_allows_quota_more_adjacent():
    queues = {"mixed": QueueStats(quota=2, screened=4, cards=4, adjacent=3)}
    plan = plan_queues(queues, 3, extra=True)
    assert plan == QueuePlan(targets={"mixed": 3}, remaining={"mixed": 6}, adjacent_caps={"mixed": 5})
    assert not plan.done("mixed", queues["mixed"])


def test_run_stats_keep_the_stored_key_order():
    stats = RunStats.start("2026-11-21", ("arxiv",), {SLOT: QueueStats(quota=2)})
    assert list(stats.to_json()) == [
        "run_date", "feeds", "embedded", "embedding_cache_hits", "embedding_retries", "queues", "discovery", "llm",
    ]
    assert list(stats.to_json()["queues"][SLOT]) == [
        "candidates", "extracted", "extract_failed", "screened", "screen_failed", "rejected_negative",
        "rejected_low_quality", "cards", "permanent_extract_failed", "quota", "adjacent", "llm_unavailable",
    ]
    stats.research_map = {"status": "too_small"}
    assert stats.to_json()["discovery"] == {"map": {"status": "too_small"}}
    stats.regated = {"checked": 0, "carded": 0, "cards": []}
    stats.relabeled = {"t_new": 2}
    assert list(stats.to_json())[-2:] == ["regated", "relabeled"]

    outage_first = RunStats.start("2026-11-21", (), {})
    outage_first.count_usage(ScreeningError("Down", transient=True))
    outage_first.count_outage()
    outage_first.count_usage(ScreeningError("Invalid", calls=2, tokens=(9, 1, 3), first_usage=(4, 1, 2)))
    assert list(outage_first.to_json())[-2:] == ["llm_unavailable", "llm_first_call"]
    assert outage_first.to_json()["llm_first_call"] == {"tokens_in": 4, "tokens_cached": 1, "tokens_out": 2}

    call_first = RunStats.start("2026-11-21", (), {})
    call_first.count_usage(ScreeningError("Overloaded", calls=1, tokens=(5, 0, 0), transient=True))
    call_first.count_outage()
    assert list(call_first.to_json())[-2:] == ["llm_first_call", "llm_unavailable"]
    assert call_first.to_json()["llm"] == {"calls": 1, "tokens_in": 5, "tokens_cached": 0, "tokens_out": 0}


def _running(db, job, stats):
    """A run row left running by a process that died after storing `stats`."""
    run_id = db.start_run(job)
    if stats is not None:
        db.set_run_stats(run_id, json.dumps(stats))
    return run_id


def _runs(db):
    return [tuple(row) for row in db.conn.execute("SELECT id, job, status, error FROM runs ORDER BY id")]


def test_extra_round_before_the_daily_run_succeeds_opens_as_the_daily_run(inputs):
    settings, profile = inputs
    with Database(":memory:") as db:
        stale = _running(db, "daily", {"run_date": DAY.isoformat(), "queues": {}})
        run = open_run(db, settings, profile, DAY, force=False, extra=True)
        assert not run.extra
        db.finish_run(run.run_id, stats=run.stats.to_json())
        assert open_run(db, settings, profile, DAY, force=False, extra=False) is None
        assert _runs(db) == [
            (stale, "daily", "failed", "Interrupted daily run"), (run.run_id, "daily", "succeeded", None),
        ]


@pytest.mark.parametrize(("force", "extra"), [(True, False), (False, True)])
def test_opening_a_run_closes_every_interrupted_daily_and_extra_run(inputs, force, extra):
    settings, profile = inputs
    with Database(":memory:") as db:
        daily = db.start_run("daily")
        db.finish_run(daily, stats={"run_date": DAY.isoformat(), "queues": {}})
        killed_extra = _running(db, "extra", {
            "run_date": DAY.isoformat(), "feeds": {"arxiv": {"error": "arXiv: page — retry"}}, "queues": {},
        })
        killed_daily = _running(db, "daily", {"run_date": DAY.isoformat(), "queues": {}})
        yesterday = _running(db, "daily", {"run_date": "2026-11-20", "queues": {}})
        unrecorded = _running(db, "extra", None)
        ingest = db.start_run("ingest:jmlr")
        stored = {row["id"]: row["stats_json"] for row in db.conn.execute("SELECT id, stats_json FROM runs")}
        run = open_run(db, settings, profile, DAY, force=force, extra=extra)
        assert run.extra is extra
        assert _runs(db) == [
            (daily, "daily", "succeeded", None),
            (killed_extra, "extra", "failed", "Interrupted extra round"),
            (killed_daily, "daily", "failed", "Interrupted daily run"),
            (yesterday, "daily", "failed", "Interrupted daily run"),
            (unrecorded, "extra", "failed", "Interrupted extra round"),
            (ingest, "ingest:jmlr", "running", None),
            (run.run_id, "extra" if extra else "daily", "running", None),
        ]
        # Closing keeps each row's statistics exactly as its last checkpoint stored them.
        rows = db.conn.execute("SELECT id, stats_json, finished_at FROM runs WHERE status = 'failed'").fetchall()
        assert all(row["stats_json"] == stored[row["id"]] and row["finished_at"] for row in rows)


@pytest.mark.parametrize("queues", [
    None, [], {SLOT: None}, {SLOT: {"permanent_extract_failed": 1}},
    {SLOT: {"screen_failed": "2", "permanent_extract_failed": 1}},
])
def test_a_previous_run_without_usable_queue_counters_carries_nothing_over(inputs, caplog, queues):
    settings, profile = inputs
    with Database(":memory:") as db:
        _running(db, "daily", {"run_date": DAY.isoformat(), "queues": {
            SLOT: QueueStats(quota=2, screen_failed=1, permanent_extract_failed=1).to_json(),
        }})
        stats = {"run_date": DAY.isoformat()} if queues is None else {"run_date": DAY.isoformat(), "queues": queues}
        broken = _running(db, "daily", stats)
        run = open_run(db, settings, profile, DAY, force=False, extra=False)
    # Only the day's latest run carries over, so the valid counters of the earlier one are not used either.
    assert run.stats.queues == {SLOT: QueueStats(quota=2)}
    warnings = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert warnings == [f"Run {broken} stored no usable queue counters; nothing carries over from it"]


def _screen_loop(monkeypatch, inputs, db, titles, outcomes, *, target=2, adjacent_cap=2):
    """Run the shared loop with an Explore Slot and synthetic Screening outcomes."""
    settings, profile = inputs
    settings = replace(settings, select=replace(settings.select, tier_step=len(titles)))
    profile = replace(profile, paths={"interest": False, "explore": True}, quotas={"explore": {"jmlr": 2}})
    extracted = []

    def extract(db, _client, _settings, paper_id, **_):
        title = db.get_paper(paper_id).title
        extracted.append(title)
        if title.startswith("Permanent"):
            db.set_status(paper_id, Status.EXTRACT_FAILED, "PDF: HTTP 403")
            return None
        if title.startswith("Retryable"):
            return None
        return Extraction(paper_id=paper_id, method=ExtractionMethod.HTML, intro="Intro")

    def screen(paper, _extraction, active, _settings):
        outcome = outcomes.get(paper.title)
        if isinstance(outcome, Exception):
            raise outcome
        return Screening(paper_id=paper.id, llm_model="offline", profile_hash=active.hash, output=outcome or OUTPUT,
                         tokens_in=10, tokens_cached=2, tokens_out=1)

    monkeypatch.setattr("paperglean.daily.extract_paper", extract)
    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    run = open_run(db, settings, profile, DAY, force=False, extra=False)
    for title in titles:
        paper_id = db.upsert_paper(replace(_record(title), bucket=Bucket.JOURNAL, venue="JMLR"))
        db.save_embedding(paper_id, settings.embedding.space, np.ones(settings.embedding.dimensions))
        db.set_status(paper_id, Status.EMBEDDED)
    attributes = replace(load_attributes(settings), interest=ConstantInterest())
    ctx = RunContext(db, settings, profile, DAY)
    plan = QueuePlan(targets={EXPLORE: target}, remaining={EXPLORE: len(titles)},
                     adjacent_caps={EXPLORE: adjacent_cap})
    return run, extracted, lambda: screen_slots(run, attributes, ctx, plan)


def test_candidate_loop_counts_each_outcome_and_skips_full_slots(inputs, monkeypatch):
    titles = ["Permanent", "Retryable", "Invalid", "Good 1", "Good 2", "Spare"]
    with Database(":memory:") as db:
        run, extracted, loop = _screen_loop(
            monkeypatch, inputs, db, titles, {"Invalid": ScreeningError("Invalid JSON", calls=1, tokens=(7, 0, 3))},
        )
        loop()
        entry = run.stats.queues[EXPLORE]
        assert extracted == titles[:5]
        assert (entry.candidates, entry.extracted, entry.extract_failed, entry.permanent_extract_failed) == (5, 3, 2, 1)
        assert (entry.screen_failed, entry.screened, entry.cards) == (1, 2, 2)
        assert db.find_paper_by_title("Invalid").status == Status.SCREEN_FAILED
        assert db.find_paper_by_title("Retryable").status == Status.EMBEDDED
        assert run.stats.llm.to_json() == {"calls": 3, "tokens_in": 27, "tokens_cached": 4, "tokens_out": 5}
        assert run.stats.llm_first_call == {"tokens_in": 7, "tokens_cached": 0, "tokens_out": 3}
        assert _stored(db, run) == run.stats.to_json()


def test_candidate_loop_stops_after_three_outages_in_a_row(inputs, monkeypatch):
    def outage():
        return ScreeningError("Provider unreachable", transient=True)

    # An extraction failure between outages does not reset the count; a screened paper does.
    titles = ["Down 1", "Retryable", "Down 2", "Good", "Down 3", "Down 4", "Down 5", "Never"]
    outcomes = {title: outage() for title in titles if title.startswith("Down")}
    with Database(":memory:") as db:
        run, extracted, loop = _screen_loop(monkeypatch, inputs, db, titles, outcomes, target=5)
        with pytest.raises(RuntimeError, match="failed 3 times in a row"):
            loop()
        entry = run.stats.queues[EXPLORE]
        assert "Never" not in extracted
        assert run.stats.llm_unavailable == 5
        assert entry.llm_unavailable == 5
        assert (entry.screen_failed, entry.screened, entry.extract_failed) == (0, 1, 1)
        assert all(db.find_paper_by_title(f"Down {n}").status == Status.EMBEDDED for n in range(1, 6))
        assert _stored(db, run)["llm_unavailable"] == 5


def test_slots_round_robin_and_share_only_passed_cards(inputs, monkeypatch):
    settings, profile = inputs
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))
    profile = _set_interest(replace(profile, paths={"interest": True, "explore": True},
                                    quotas={"explore": {"jmlr": 1}}), {"arxiv": 3})
    order = []

    def screen(paper, *_):
        order.append(paper.title)
        output = {**OUTPUT, "negative_hits": ["outside scope"]} if paper.title == "Reject" else OUTPUT
        return Screening(paper_id=paper.id, llm_model="offline", profile_hash=profile.hash, output=output)

    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    monkeypatch.setattr("paperglean.daily.extract_paper", lambda _db, _http, _settings, pid, **_: Extraction(
        paper_id=pid, method=ExtractionMethod.HTML,
    ))
    with Database(":memory:") as db:
        ids = {}
        for title in ("Interest 1", "Interest 2", "Interest 3", "Reject", "Explore 1", "Explore spare"):
            record = _record(title)
            if not title.startswith("Interest"):
                record = replace(record, bucket=Bucket.JOURNAL, venue="JMLR")
            paper_id = ids[title] = db.upsert_paper(record)
            db.set_status(paper_id, Status.EMBEDDED)
            db.save_embedding(paper_id, settings.embedding.space, np.array([1.0, 0.0]))
        members = {ids[title]: 0.8 for title in ids if title.startswith("Interest")}
        run = open_run(db, settings, profile, DAY, force=False, extra=False)
        run.stats.topics["t_icl"] = TopicStats(members=len(members))
        attrs = replace(load_attributes(settings), interest=ConstantInterest())
        screen_slots(run, attrs, RunContext(db, settings, profile, DAY, {"t_icl": members}), plan_round(run))

        assert order == ["Interest 1", "Reject", "Interest 2", "Explore 1", "Interest 3"]
        records = {row["paper_id"]: row for row in db.conn.execute(
            "SELECT paper_id, passed, reject_reason, selection_json FROM screenings"
        )}
        assert (records[ids["Reject"]]["passed"], records[ids["Reject"]]["reject_reason"]) == (0, "negative")
        covered = {title: json.loads(records[ids[title]]["selection_json"])["covered"] for title in order}
        assert covered == {"Interest 1": 0, "Reject": 1, "Interest 2": 1, "Explore 1": 2, "Interest 3": 3}


def test_unvalidated_explore_uses_the_prior_and_records_the_drawn_window(inputs, monkeypatch):
    settings, profile = inputs
    settings = replace(settings, select=replace(settings.select, tier_draws=(1.0, 0.0, 0.0)))
    profile = replace(profile, paths={"interest": False, "explore": True}, quotas={"explore": {"jmlr": 12}})
    screened = []

    class OpposingScores(ConstantInterest):
        def scores(self, ctx, topic_id, paper_ids):
            return {
                paper_id: InterestScore(0.9, 0.3, 1.0) if paper_id <= 2 else InterestScore(0.1, 0.7, 1.0)
                for paper_id in paper_ids
            }

    def screen(paper, *_):
        screened.append(paper.id)
        return Screening(paper_id=paper.id, llm_model="offline", profile_hash=profile.hash, output=OUTPUT)

    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    monkeypatch.setattr("paperglean.daily.extract_paper", lambda _db, _http, _settings, pid, **_: Extraction(
        paper_id=pid, method=ExtractionMethod.HTML,
    ))
    with Database(":memory:") as db:
        ids = []
        for index in range(12):
            paper_id = db.upsert_paper(replace(_record(f"Paper {index}"), bucket=Bucket.JOURNAL, venue="JMLR"))
            ids.append(paper_id)
            db.set_status(paper_id, Status.EMBEDDED)
            db.save_embedding(paper_id, settings.embedding.space, np.ones(settings.embedding.dimensions))
        run = open_run(db, settings, profile, DAY, force=False, extra=False)
        attrs = replace(load_attributes(settings), interest=OpposingScores())
        screen_slots(run, attrs, RunContext(db, settings, profile, DAY), plan_round(run))

        # All ten higher-prior papers are screened before the two lower-prior papers with higher raw scores.
        assert set(screened[:10]) == set(ids[2:])
        assert screened[-2:] == ids[:2]
        records = [json.loads(row["selection_json"]) for row in db.conn.execute(
            "SELECT selection_json FROM screenings ORDER BY queue_pos"
        )]
        assert [item["tier"] for item in records] == ["high"] * 12
        assert [item["tier_size"] for item in records] == [5, 4, 3, 2, 1] + [0] * 7


def _placed(topic_id):
    """The matched screening output, placed under `topic_id` (None for outside the topics)."""
    return {**OUTPUT, "topic": {**OUTPUT["topic"], "topic_id": topic_id}}


def _insert(db, title, *, path="interest", queue_topic="t_icl", topic_id="t_icl", passed=True, selection=None):
    paper_id = db.upsert_paper(_record(title))
    db.insert_screening(
        paper_id=paper_id, run_date=DAY, path=path, queue=f"{path}.arxiv", queue_topic=queue_topic, queue_pos=1,
        gate_score=None, gate_topic_id=None, llm_model="offline", profile_hash="hash", output=OUTPUT, quality=4,
        score_capped=False, topic_id=topic_id, suggested_topic=None, passed=passed,
        reject_reason=None if passed else "low_quality", tokens_in=0, tokens_cached=0, tokens_out=0, selection=selection,
    )


def test_screening_counts_count_passed_interest_screenings_outside_the_queue_topic():
    with Database(":memory:") as db:
        _insert(db, "On topic")
        _insert(db, "Other topic", topic_id="t_inactive")
        _insert(db, "No topic", topic_id=None)
        _insert(db, "Rejected elsewhere", topic_id=None, passed=False)
        _insert(db, "Explore", path="explore", queue_topic=None, topic_id="t_icl")
        _insert(db, "Explore outside", path="explore", queue_topic=None, topic_id=None)
        # Membership decides for the cards the Interest loop (or Select before it) took: never adjacent.
        _insert(db, "Loop card elsewhere", topic_id=None, selection={"method": "coverage"})
        _insert(db, "Reserve card elsewhere", topic_id="t_inactive", selection={"method": "select"})
        counts = {row["queue"]: row for row in db.screening_counts(DAY)}
    assert (counts["interest.arxiv"]["cards"], counts["interest.arxiv"]["adjacent"]) == (5, 2)
    assert (counts["explore.arxiv"]["cards"], counts["explore.arxiv"]["adjacent"]) == (2, 0)


@pytest.mark.parametrize(("selected", "notice"), [(2, True), (1, False)])
def test_forced_run_on_a_done_day_points_to_an_extra_round(inputs, caplog, selected, notice):
    settings, profile = inputs
    with Database(":memory:") as db:
        run = open_run(db, settings, profile, DAY, force=True, extra=False)
        for index in range(selected):
            _insert(db, f"Card {index}", topic_id=None, selection={"method": "coverage"})
        _insert(db, "Rejected", passed=False, selection={"method": "coverage"})
        plan = plan_round(run)
    # An Interest slot counts the cards the Interest loop published in its queue today, whatever screening placed
    # them under.
    assert run.stats.queues[SLOT].cards == selected
    assert plan.done(SLOT, run.stats.queues[SLOT]) is notice
    assert any(record.getMessage() == FILLED_NOTICE for record in caplog.records) is notice


def _rejected(db, title, day, *, reason="low_quality", output=OUTPUT):
    paper_id = db.upsert_paper(_record(title))
    db.set_status(paper_id, Status.EMBEDDED)
    db.insert_screening(
        paper_id=paper_id, run_date=day, path="explore", queue="explore.jmlr", queue_topic=None, queue_pos=1,
        gate_score=None, gate_topic_id=None, llm_model="offline", profile_hash="hash", output=output, quality=2,
        score_capped=False, topic_id=None, suggested_topic=None, passed=reason is None, reject_reason=reason,
        tokens_in=0, tokens_cached=0, tokens_out=0, selection=None,
    )
    db.set_status(paper_id, Status.REJECTED if reason else Status.CARDED, reason)
    return paper_id


def test_regating_publishes_low_quality_rejections_of_the_window_that_pass_the_current_floor(inputs):
    settings, profile = inputs
    profile = replace(profile, tau_q=3.0)
    weak = {**OUTPUT, "quality": {
        **OUTPUT["quality"], "originality": {**OUTPUT["quality"]["originality"], "rating": 2},
        "significance": {**OUTPUT["quality"]["significance"], "rating": 2},
        "soundness": {**OUTPUT["quality"]["soundness"], "rating": "major_concerns"},
    }}
    earlier = DAY - timedelta(days=2)
    with Database(":memory:") as db:
        card = _rejected(db, "Earlier card", earlier, reason=None)
        db.set_card_number(card, 1)
        passes = _rejected(db, "Passes now", earlier)
        today = _rejected(db, "Passes today", DAY)
        still_weak = _rejected(db, "Still weak", earlier, output=weak)
        negative = _rejected(db, "Negative", earlier, reason="negative")
        too_old = _rejected(db, "Outside the window", DAY - timedelta(days=settings.select.window_days))
        run = open_run(db, settings, profile, DAY, force=False, extra=False)
        regate_rejections(run)
        assert run.stats.regated == {
            "checked": 3, "carded": 2, "cards": [f"{earlier.isoformat()}/2", f"{DAY.isoformat()}/1"],
        }
        assert _stored(db, run)["regated"] == run.stats.regated
        statuses = {paper_id: db.get_paper(paper_id).status for paper_id in (passes, today, still_weak, negative)}
        assert statuses == {passes: Status.CARDED, today: Status.CARDED, still_weak: Status.REJECTED,
                            negative: Status.REJECTED}
        assert db.get_paper(too_old).status == Status.REJECTED
        row = db.conn.execute("SELECT passed, reject_reason FROM screenings WHERE paper_id = ?", (passes,)).fetchone()
        assert tuple(row) == (1, None)
        # The new Cards cover the pool like any other Card.
        assert {passes, today} <= set(db.covering_cards(after=None, until=DAY))
        # Lowering the floor is the only way out of `rejected`.
        with pytest.raises(InvalidStatusTransition):
            db.set_status(still_weak, Status.CARDED)


def test_regating_never_unpublishes_a_card_when_the_floor_rises(inputs):
    settings, profile = inputs
    with Database(":memory:") as db:
        card = _rejected(db, "Card", DAY, reason=None)
        db.set_card_number(card, 1)
        run = open_run(db, settings, replace(profile, tau_q=5.0), DAY, force=False, extra=False)
        regate_rejections(run)
        assert run.stats.regated == {"checked": 0, "carded": 0, "cards": []}
        assert db.get_paper(card).status == Status.CARDED


def _screened(db, title, topic_id, *, passed=1, card_no=None, run_date=DAY - timedelta(days=3)):
    paper_id = db.upsert_paper(_record(title))
    db.conn.execute(
        """
        INSERT INTO screenings (paper_id, run_date, path, queue, queue_topic, llm_model, profile_hash, output_json,
                                quality, topic_id, passed, card_no)
        VALUES (?, ?, 'interest', 'interest.arxiv', 't_icl', 'm', 'h', '{}', 4, ?, ?, ?)
        """, (paper_id, run_date.isoformat(), topic_id, passed, card_no),
    )
    return paper_id


def test_a_topics_first_activation_moves_the_other_cards_its_membership_model_takes(tmp_path):
    with Database(tmp_path / "paperglean.sqlite3") as db:
        ids = {
            "other": _screened(db, "Other card", None, card_no=1),
            "inactive": _screened(db, "Card of a topic since deactivated", "t_old", card_no=2),
            "outside": _screened(db, "Other card no new topic takes", None, card_no=3),
            "placed": _screened(db, "Card placed under an active topic", "t_icl", card_no=4),
            "rejected": _screened(db, "Rejected Screening", None, passed=0),
            "newer": _screened(db, "Other card for the second new topic", None, card_no=5),
            "seed": _screened(db, "Other card now a seed of the new topic", None, card_no=6),
        }
        db.record_activation("t_icl", DAY - timedelta(days=30), 0)
        seeds = {"t_new": ("title: Other card now a seed of the new topic",)}

        def topic(key):
            return SimpleNamespace(id=key, seeds=seeds.get(key, ()))

        topics = [topic(key) for key in ("t_icl", "t_new", "t_newer")]
        run = SimpleNamespace(db=db, profile=SimpleNamespace(active_topics=topics), run_date=DAY,
                              stats=SimpleNamespace(relabeled=None))
        models = SimpleNamespace(topics=dict.fromkeys(("t_icl", "t_new", "t_newer")))
        # Each paper is a Member of one topic at most, the one Membership gives it; Seeds are nobody's Members.
        found = {
            "t_icl": {ids["outside"]: .9},
            "t_new": {ids["other"]: .8, ids["inactive"]: .7, ids["placed"]: .6, ids["rejected"]: .9},
            "t_newer": {ids["newer"]: .7},
        }

        def shown():
            return {row[0]: row[1] for row in db.conn.execute("SELECT paper_id, relabeled_topic FROM screenings")}

        relabel_other_cards(run, models, found)
        assert run.stats.relabeled == {"t_new": 3, "t_newer": 1}
        # Only Cards shown as Other move, to the topic whose Member or Seed they are: not a Card placed under an active
        # topic, nor a rejected Screening.
        assert shown() == {
            ids["other"]: "t_new", ids["inactive"]: "t_new", ids["outside"]: None, ids["placed"]: None,
            ids["rejected"]: None, ids["newer"]: "t_newer", ids["seed"]: "t_new",
        }
        # The Screening's own topic stays.
        screened = db.conn.execute("SELECT topic_id FROM screenings WHERE paper_id = ?", (ids["inactive"],))
        assert screened.fetchone()[0] == "t_old"
        activations = db.conn.execute("SELECT topic_id, activated_on, relabeled FROM topic_activations ORDER BY 1")
        assert [tuple(row) for row in activations] == [
            ("t_icl", str(DAY - timedelta(days=30)), 0), ("t_new", str(DAY), 3), ("t_newer", str(DAY), 1),
        ]

        # Once per topic: a later run moves nothing, even a Card the topic's Membership Model takes only now, and so
        # does a topic deactivated and activated again.
        before = shown()
        found["t_new"][ids["outside"]] = found["t_icl"].pop(ids["outside"])
        for active in (("t_icl", "t_newer"), ("t_icl", "t_new", "t_newer")):
            run.profile.active_topics = [topic(key) for key in active]
            run.stats.relabeled = None
            relabel_other_cards(run, models, found)
            assert run.stats.relabeled is None and shown() == before

        # A topic without a trained Membership Model waits for one; it is recorded once a run trains it.
        run.profile.active_topics.append(topic("t_unseeded"))
        relabel_other_cards(run, models, found)
        assert "t_unseeded" not in db.activated_topics()
        relabel_other_cards(run, SimpleNamespace(topics={**models.topics, "t_unseeded": None}), found)
        assert run.stats.relabeled == {"t_unseeded": 0} and "t_unseeded" in db.activated_topics()


def test_an_explore_set_picks_from_all_its_venues_and_records_each_papers_venue(inputs, monkeypatch):
    """`jmlr+natmi: 2` is one Slot whose pool holds both venues' papers; each pick names its own venue."""
    settings, profile = inputs
    settings = replace(settings, select=replace(settings.select, tier_step=4))
    profile = replace(profile, paths={"interest": False, "explore": True}, quotas={"explore": {"jmlr+natmi": 2}})
    queue = "explore.jmlr+natmi"
    monkeypatch.setattr("paperglean.daily.extract_paper", lambda _db, _client, _settings, paper_id, **_: Extraction(
        paper_id=paper_id, method=ExtractionMethod.HTML, intro="Intro"))
    monkeypatch.setattr("paperglean.daily.screen_paper", lambda paper, _extraction, active, _settings: Screening(
        paper_id=paper.id, llm_model="offline", profile_hash=active.hash, output=OUTPUT))
    with Database(":memory:") as db:
        run = open_run(db, settings, profile, DAY, force=False, extra=False)
        assert set(run.stats.queues) == {queue}
        for title, venue in (("A JMLR paper", "JMLR"), ("A Nature MI paper", "Nature Machine Intelligence")):
            paper_id = db.upsert_paper(replace(_record(title), bucket=Bucket.JOURNAL, venue=venue))
            db.save_embedding(paper_id, settings.embedding.space, np.ones(settings.embedding.dimensions))
            db.set_status(paper_id, Status.EMBEDDED)
        attributes = replace(load_attributes(settings), interest=ConstantInterest())
        plan = QueuePlan(targets={queue: 2}, remaining={queue: 2}, adjacent_caps={queue: 2})
        screen_slots(run, attributes, RunContext(db, settings, profile, DAY), plan)
        rows = db.conn.execute("SELECT queue, selection_json FROM screenings ORDER BY paper_id").fetchall()
    assert [row["queue"] for row in rows] == [queue, queue]
    assert {json.loads(row["selection_json"])["venue"] for row in rows} == {"jmlr", "natmi"}
    assert run.stats.queues[queue].cards == 2
