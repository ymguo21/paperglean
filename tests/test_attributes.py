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
from paperglean.pipeline.reading import ReadCandidate, read_order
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


def test_full_mode_reads_newest_first_whatever_the_estimates():
    old = ReadCandidate(1, "t", "arxiv", date(2026, 1, 1), {"quality": 5.0})
    new = ReadCandidate(2, "t", "iclr", date(2026, 3, 1))
    tie = ReadCandidate(0, "u", "iclr", date(2026, 3, 1))
    assert [item.paper_id for item in read_order([old, new, tie])] == [0, 2, 1]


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
