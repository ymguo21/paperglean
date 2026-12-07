"""Stages of the daily run tested on their own: opening a run, queue planning and the candidate loop."""

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from paperglean.config import load_settings
from paperglean.daily import (
    FILLED_NOTICE, DailyRun, open_run, plan_round, publish_cards, screen_candidates, update_topic_facets,
)
from paperglean.models import Bucket, Candidate, Extraction, ExtractionMethod, Screening, SourceRecord, Status
from paperglean.models import Path as QueuePath
from paperglean.pipeline.queues import QueuePlan, open_queues, plan_queues
from paperglean.pipeline.state import QueueStats, RunStats
from paperglean.profile import load_profile
from paperglean.screen.llm import ScreeningError
from paperglean.store.db import Database

DAY = date(2026, 11, 21)
ROOT = Path(__file__).resolve().parents[1]
SLOT = "interest.arxiv/t_icl"
OUTPUT = json.loads((ROOT / "tests/fixtures/screen/matched.json").read_text())


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = load_settings()
    loaded = load_profile(ROOT / "tests/fixtures/profile_with_seeds.yaml", settings.gate)
    profile = replace(
        loaded, topics=(loaded.active_topics[0],), paths={"interest": True, "explore": False},
        quotas={"interest": {"arxiv": 2}, "explore": {}},
    )
    return settings, profile


def _record(title):
    return SourceRecord(title=title, abstract="Abstract", authors=(), paper_date=DAY,
                        url="https://example.test/paper", bucket=Bucket.ARXIV, source="fixture", source_id=title)


def _candidates(db, titles):
    candidates = []
    for position, title in enumerate(titles, 1):
        paper_id = db.upsert_paper(_record(title))
        db.set_status(paper_id, Status.EMBEDDED)
        candidates.append(Candidate(
            paper_id=paper_id, run_date=DAY, path=QueuePath.INTEREST, queue="interest.arxiv", queue_topic="t_icl",
            queue_pos=position, gate_score=0.5, topic_scores={"t_icl": 0.5}, gate_model_version=None,
        ))
    return candidates


def _stored(db, run: DailyRun) -> dict:
    return json.loads(db.conn.execute("SELECT stats_json FROM runs WHERE id = ?", (run.run_id,)).fetchone()[0])


def test_open_queues_carries_failures_over_from_the_days_previous_run(inputs):
    _, profile = inputs
    profile = replace(profile, quotas={"interest": {"arxiv": 2, "jmlr": 1}, "explore": {}})
    prior = {
        SLOT: {**QueueStats(quota=2).to_json(), "screened": 3, "cards": 2, "candidates": 4,
               "screen_failed": 1, "permanent_extract_failed": 2, "extract_failed": 3},
        "interest.removed/t_icl": QueueStats(quota=1, screen_failed=5).to_json(),
    }
    queues = open_queues(profile, prior)
    assert list(queues) == [SLOT, "interest.jmlr/t_icl"]
    # Only failures carry over; screenings are counted again from the day's screenings.
    assert queues[SLOT] == QueueStats(quota=2, screen_failed=1, permanent_extract_failed=2, extract_failed=2)
    assert queues["interest.jmlr/t_icl"] == QueueStats(quota=1)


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
        "rejected_low_quality", "cards", "permanent_extract_failed", "quota", "adjacent", "out_of_members",
        "rejected_repeat",
    ]
    stats.research_map = {"status": "too_small"}
    assert stats.to_json()["discovery"] == {"map": {"status": "too_small"}}
    stats.llm_unavailable = 1
    stats.facets = {"t_icl": {"status": "current", "facets": 3, "members": 40}}
    assert list(stats.to_json())[-2:] == ["llm_unavailable", "facets"]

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
    """Run `screen_candidates` over papers named `titles`; `outcomes` maps a title to its screening result."""
    settings, profile = inputs
    extracted = []

    def extract(db, _client, _settings, paper_id):
        title = db.get_paper(paper_id).title
        extracted.append(title)
        if title.startswith("Permanent"):
            db.set_status(paper_id, Status.EXTRACT_FAILED, "PDF: HTTP 403")
            return None
        if title.startswith("Retryable"):
            return None
        return Extraction(paper_id=paper_id, method=ExtractionMethod.HTML, intro="Intro")

    def screen(paper, _extraction, active, _settings, **_insights):
        outcome = outcomes.get(paper.title)
        if isinstance(outcome, Exception):
            raise outcome
        return Screening(paper_id=paper.id, llm_model="offline", profile_hash=active.hash, output=outcome or OUTPUT,
                         tokens_in=10, tokens_cached=2, tokens_out=1)

    monkeypatch.setattr("paperglean.daily.extract_paper", extract)
    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    run = open_run(db, settings, profile, DAY, force=False, extra=False)
    candidates = _candidates(db, titles)
    plan = QueuePlan(targets={SLOT: target}, remaining={SLOT: len(titles)}, adjacent_caps={SLOT: adjacent_cap})
    return run, extracted, lambda plan=plan: screen_candidates(run, candidates, plan)


def test_candidate_loop_counts_each_outcome_and_skips_full_slots(inputs, monkeypatch):
    titles = ["Permanent", "Retryable", "Invalid", "Good 1", "Good 2", "Spare"]
    with Database(":memory:") as db:
        run, extracted, loop = _screen_loop(
            monkeypatch, inputs, db, titles, {"Invalid": ScreeningError("Invalid JSON", calls=1, tokens=(7, 0, 3))},
        )
        loop()
        entry = run.stats.queues[SLOT]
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
        entry = run.stats.queues[SLOT]
        assert "Never" not in extracted
        assert run.stats.llm_unavailable == 5
        assert (entry.screen_failed, entry.screened, entry.extract_failed) == (0, 1, 1)
        assert all(db.find_paper_by_title(f"Down {n}").status == Status.EMBEDDED for n in range(1, 6))
        assert _stored(db, run)["llm_unavailable"] == 5


def _placed(topic_id):
    """The matched screening output, placed under `topic_id` (None for outside the topics)."""
    return {**OUTPUT, "topic": {**OUTPUT["topic"], "topic_id": topic_id}}


def test_candidate_loop_keeps_screening_past_adjacent_cards_below_the_cap(inputs, monkeypatch):
    titles = ["Near 1", "Good 1", "Near 2", "Good 2", "Spare"]
    outcomes = {"Near 1": _placed(None), "Near 2": _placed("t_inactive")}
    with Database(":memory:") as db:
        run, extracted, loop = _screen_loop(monkeypatch, inputs, db, titles, outcomes, adjacent_cap=3)
        loop()
        entry = run.stats.queues[SLOT]
        # Both adjacent cards are published, and the slot stops only at its second on-topic card.
        assert extracted == titles[:4]
        assert (entry.screened, entry.cards, entry.adjacent, entry.on_topic) == (4, 4, 2, 2)
        assert _stored(db, run)["queues"][SLOT]["adjacent"] == 2


def _insert(db, title, *, path="interest", queue_topic="t_icl", topic_id="t_icl", passed=True):
    paper_id = db.upsert_paper(_record(title))
    db.insert_screening(
        paper_id=paper_id, run_date=DAY, path=path, queue=f"{path}.arxiv", queue_topic=queue_topic, queue_pos=1,
        gate_score=None, gate_topic_id=None, llm_model="offline", profile_hash="hash", output=OUTPUT, quality=4,
        score_capped=False, topic_id=topic_id, suggested_topic=None, passed=passed,
        reject_reason=None if passed else "low_quality", tokens_in=0, tokens_cached=0, tokens_out=0, selection=None,
    )


def test_screening_counts_count_passed_interest_screenings_outside_the_queue_topic():
    with Database(":memory:") as db:
        _insert(db, "On topic")
        _insert(db, "Other topic", topic_id="t_inactive")
        _insert(db, "No topic", topic_id=None)
        _insert(db, "Rejected elsewhere", topic_id=None, passed=False)
        _insert(db, "Explore", path="explore", queue_topic=None, topic_id="t_icl")
        _insert(db, "Explore outside", path="explore", queue_topic=None, topic_id=None)
        counts = {row["queue"]: row for row in db.screening_counts(DAY)}
    assert (counts["interest.arxiv"]["cards"], counts["interest.arxiv"]["adjacent"]) == (3, 2)
    assert (counts["explore.arxiv"]["cards"], counts["explore.arxiv"]["adjacent"]) == (2, 0)


@pytest.mark.parametrize(("placed", "adjacent", "notice"), [
    (("t_icl", "t_icl"), 0, True),  # filled with on-topic cards
    (("t_icl", None), 1, False),  # one on-topic and one adjacent card: still open
    ((None, "t_inactive"), 2, True),  # at the adjacent cap
])
def test_forced_run_on_a_done_day_points_to_an_extra_round(inputs, caplog, placed, adjacent, notice):
    settings, profile = inputs
    with Database(":memory:") as db:
        run = open_run(db, settings, profile, DAY, force=True, extra=False)
        _insert(db, "First", topic_id=placed[0])
        _insert(db, "Second", topic_id=placed[1])
        plan = plan_round(run)
    entry = run.stats.queues[SLOT]
    assert (entry.cards, entry.adjacent) == (2, adjacent)
    assert plan.remaining[SLOT] == (0 if notice else 4)
    assert any(record.getMessage() == FILLED_NOTICE for record in caplog.records) is notice


@pytest.mark.parametrize(("force", "extra"), [(True, False), (False, True)])
def test_a_slot_that_ran_out_of_member_papers_is_done_for_the_rest_of_the_day(inputs, caplog, force, extra):
    settings, profile = inputs
    with Database(":memory:") as db:
        first = open_run(db, settings, profile, DAY, force=False, extra=False)
        _insert(db, "Only member")
        first.stats.queues[SLOT].out_of_members = True
        db.finish_run(first.run_id, stats=first.stats.to_json())
        run = open_run(db, settings, profile, DAY, force=force, extra=extra)
        plan = plan_round(run)
    entry = run.stats.queues[SLOT]
    # One card of a quota of two, and no budget left: the venue holds no more papers of the topic.
    assert (entry.cards, entry.out_of_members) == (1, True)
    assert plan.done(SLOT, entry) and plan.remaining[SLOT] == 0
    assert any(record.getMessage() == FILLED_NOTICE for record in caplog.records) is force


@pytest.mark.parametrize("extra", [False, True])
def test_slot_stops_at_its_adjacent_cap_with_budget_left(inputs, monkeypatch, extra):
    titles = ["Near 1", "Near 2", "Good 1", "Spare"]
    outcomes = {"Near 1": _placed(None), "Near 2": _placed("t_inactive")}
    with Database(":memory:") as db:
        if extra:
            # The day's earlier round already gave the slot its quota (2) of adjacent cards.
            _insert(db, "Earlier 1", topic_id=None)
            _insert(db, "Earlier 2", topic_id=None)
        run, extracted, loop = _screen_loop(monkeypatch, inputs, db, titles, outcomes)
        run.extra = extra
        plan = plan_round(run)
        assert plan.adjacent_caps[SLOT] == (4 if extra else 2)
        assert plan.remaining[SLOT] == 6
        loop(plan)
        entry = run.stats.queues[SLOT]
    # The round stops at its second adjacent card, with four tries of its budget left and no on-topic card.
    assert extracted == ["Near 1", "Near 2"]
    assert (entry.candidates, entry.cards, entry.adjacent, entry.on_topic) == (2, 2 * (1 + extra), 2 * (1 + extra), 0)


def test_topic_facet_stage_records_its_statistics_and_survives_a_failure(inputs, monkeypatch, caplog):
    settings, profile = inputs
    with Database(":memory:") as db:
        run = open_run(db, settings, profile, DAY, force=False, extra=False)
        run.stats.research_map = {"status": "rebuilt"}
        calls = []

        def update(_db, _settings, _profile, models, today, *, rebuild):
            calls.append((models, today, rebuild))
            return {"t_icl": "facets"}, {"t_icl": {"status": "rebuilt", "facets": 2, "members": 30}}

        monkeypatch.setattr("paperglean.daily.update_facets", update)
        assert update_topic_facets(run, "models") == {"t_icl": "facets"}
        assert calls == [("models", DAY, True)]
        assert _stored(db, run)["facets"] == {"t_icl": {"status": "rebuilt", "facets": 2, "members": 30}}

        monkeypatch.setattr("paperglean.daily.coverage", lambda _db, _settings, facets: {"cards": 0, "of": facets})
        publish_cards(run, {"t_icl": "facets"})
        assert _stored(db, run)["facets"]["t_icl"]["recent"] == {"cards": 0, "of": "facets"}

        def broken(*_args, **_kwargs):
            raise ValueError("no vectors")

        monkeypatch.setattr("paperglean.daily.update_facets", broken)
        later = open_run(db, settings, profile, DAY, force=True, extra=False)
        assert update_topic_facets(later, None) == {}
        assert _stored(db, later)["facets"] == {"error": "no vectors"}
        assert "Topic facet update failed: no vectors" in caplog.text
