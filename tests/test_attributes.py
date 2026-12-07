"""The attribute interface: neutral defaults, the factors and the combination, the reading order, the settings."""

import json
from datetime import date

import pytest

from paperglean.attributes import (
    NEUTRAL_INTEREST,
    ConstantInterest,
    NoLabels,
    RunContext,
    ScreeningScore,
    load_attributes,
)
from paperglean.config import ConfigError, load_settings
from paperglean.models import Bucket, SourceRecord
from paperglean.pipeline import scoring
from paperglean.pipeline.reading import ReadCandidate, ReadSlot, read_order
from paperglean.store.db import Database

TODAY = date(2026, 11, 21)


def _context(db):
    return RunContext(db=db, settings=None, profile=None, run_date=TODAY)


def test_the_defaults_are_neutral():
    with Database(":memory:") as db:
        paper_id = db.upsert_paper(SourceRecord(
            title="A", abstract="B", authors=(), paper_date=TODAY, url="https://example.test/a",
            bucket=Bucket.ARXIV, source="fixture", source_id="a",
        ))
        db.insert_screening(
            paper_id=paper_id, run_date=TODAY, path="interest", queue="interest.arxiv", queue_topic="t", queue_pos=1,
            gate_score=None, gate_topic_id=None, llm_model="m", profile_hash="h", output={}, quality=4,
            score_capped=False, topic_id="t", suggested_topic=None, passed=True, reject_reason=None, tokens_in=0,
            tokens_cached=0, tokens_out=0, selection=None,
        )
        ctx = _context(db)
        assert NoLabels().labels(ctx, "t", [paper_id]) == {} and NoLabels().shown(ctx, "t") == {}
        assert ScreeningScore().values(ctx, "t", [paper_id, 999]) == {paper_id: 4.0}
        assert ConstantInterest().values(ctx, "t", [paper_id, 999]) == {paper_id: NEUTRAL_INTEREST, 999: 0.5}
        assert ConstantInterest().estimate(ctx, "t", [7]) == {7: NEUTRAL_INTEREST}
        assert NoLabels().estimate(ctx, "t", [7]) == {} and NoLabels().update(ctx) == {}
        assert json.dumps(ScreeningScore().update(ctx)) == "{}"


def test_load_attributes_names_each_module():
    attributes = load_attributes(load_settings(credentials=False))
    assert [item.name for item in attributes] == ["diversity", "quality", "interest"]


def test_the_factors_and_their_product():
    assert scoring.diversity_factor(0, 0.5) == 1 and scoring.diversity_factor(2, 0.5) == 0.25
    assert scoring.quality_factor(1, 0.5, 1.0) == 0.5 and scoring.quality_factor(5, 0.5, 1.0) == 1.0
    assert scoring.quality_factor(3, 0.5, 1.0) == pytest.approx(0.75)
    assert scoring.quality_factor(9, 0.5, 1.0) == 1.0
    # The probability as returned, mapped linearly: nothing is rescaled over the Reserve.
    assert scoring.interest_factor(0.0, 0.9, 1.0) == pytest.approx(0.9)
    assert scoring.interest_factor(0.4, 0.9, 1.0) == pytest.approx(0.94)
    assert scoring.interest_factor(1.0, 0.9, 1.0) == pytest.approx(1.0)
    # A neutral Interest (0.5 for every paper) puts every paper in the middle of the range.
    assert scoring.interest_factor(0.5, 0.9, 1.0) == pytest.approx(0.95)
    assert scoring.combine(scoring.Factors(0.5, 0.75, 0.9)) == pytest.approx(0.3375)


def _candidates(slot, *days, start=0):
    topic, venue = slot
    return [ReadCandidate(start + index, topic, venue, date(2026, 3, day)) for index, day in enumerate(days)]


def test_full_mode_reads_slot_by_slot_newest_first_whatever_the_estimates():
    a, b, c = ("t", "arxiv"), ("t", "iclr"), ("u", "arxiv")
    candidates = (_candidates(a, 1, 5, 3, start=10) + _candidates(b, 2, 9, start=20)
                  + _candidates(c, 4, start=30) + [ReadCandidate(40, "t", "jmlr", date(2026, 3, 30), {"quality": 5.0})])
    slots = [ReadSlot("t", "arxiv", 1, 0), ReadSlot("t", "iclr", 1, 0), ReadSlot("u", "arxiv", 1, 0),
             ReadSlot("u", "iclr", 1, 0)]
    order = [item.paper_id for item in read_order(candidates, slots)]
    # One turn per slot per round, each slot newest first; a slot with nothing unread (u/iclr) is skipped; a paper
    # whose slot is not in the round comes last.
    assert order == [11, 21, 30, 12, 20, 10, 40]


def test_slots_with_the_fewest_unshown_reserve_papers_go_first_and_quotas_give_turns():
    a, b, c = ("t", "arxiv"), ("t", "iclr"), ("u", "arxiv")
    candidates = _candidates(a, 1, 2, 3, start=10) + _candidates(b, 1, 2, 3, start=20) + _candidates(c, 1, 2, 3, start=30)
    slots = [ReadSlot("t", "arxiv", 2, 3), ReadSlot("t", "iclr", 1, 1), ReadSlot("u", "arxiv", 1, 1)]
    order = [item.paper_id for item in read_order(candidates, slots)]
    # Round 1: t/iclr and u/arxiv (1 waiting each; ties in profile order), then t/arxiv (3); t/arxiv takes its
    # second turn after every slot's first. Round 2: the counts include what round 1 read (2, 2, 5).
    assert order[:4] == [22, 32, 12, 11]
    assert order[4:6] == [21, 31]
    assert sorted(order) == sorted(item.paper_id for item in candidates)


def test_select_and_read_settings(isolated_home):
    settings = load_settings(credentials=False)
    assert (settings.select.diversity_step, settings.select.quality_range, settings.select.interest_range) == (
        0.5, (0.5, 1.0), (0.9, 1.0),
    )
    assert settings.read.max_per_run == 40
    for text, match in (
        ("select: {diversity_step: 2}", r"select\.diversity_step"),
        ("select: {quality_range: [1.0, 0.5]}", r"select\.quality_range must satisfy"),
        ("select: {interest_range: [0.9]}", r"select\.interest_range must be a list"),
        ("read: {max_per_run: -1}", r"read\.max_per_run"),
    ):
        (isolated_home / "alice" / "settings.yaml").write_text(text + "\n")
        with pytest.raises(ConfigError, match=match):
            load_settings(credentials=False)
