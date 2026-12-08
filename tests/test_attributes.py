"""The attribute interface: neutral defaults, the modules a run loads, the `select` settings."""

import json
from datetime import date

import pytest

from paperglean.attributes import (
    NEUTRAL_INTEREST,
    ConstantInterest,
    RunContext,
    ScreeningScore,
    load_attributes,
)
from paperglean.config import ConfigError, load_settings
from paperglean.models import Bucket, SourceRecord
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
        assert ScreeningScore().values(ctx, "t", [paper_id, 999]) == {paper_id: 4.0}
        assert ConstantInterest().values(ctx, "t", [paper_id, 999]) == {paper_id: NEUTRAL_INTEREST, 999: 0.5}
        # A constant Interest ranks nothing, so the Interest loop never draws tiers by it.
        assert ConstantInterest().within_topic_auc(ctx) is None
        assert json.dumps(ScreeningScore().update(ctx)) == "{}"


def test_load_attributes_names_each_module():
    attributes = load_attributes(load_settings(credentials=False))
    assert [item.name for item in attributes] == ["quality", "interest"]


def test_select_settings(isolated_home):
    settings = load_settings(credentials=False)
    select = settings.select
    assert (select.tau, select.window_days, select.min_interest_auc) == (0.55, 30, 0.65)
    assert select.tier_sizes == (0.2, 0.3) and select.tier_shares == (0.4, 0.35, 0.25)
    assert select.tier_fractions == pytest.approx((0.2, 0.3, 0.5))
    for text, match in (
        ("select: {tau: 0}", r"select\.tau"),
        ("select: {tau: 1.5}", r"select\.tau must be above 0 and at most 1"),
        ("select: {window_days: -1}", r"select\.window_days"),
        ("select: {min_interest_auc: 2}", r"select\.min_interest_auc must be between 0 and 1"),
        ("select: {tier_shares: {high: 0.1, medium: 0.3, low: 0.6}}", r"higher tier a higher chance"),
        ("select: {tier_sizes: {high: 0.6, medium: 0.6}}", r"select\.tier_sizes"),
    ):
        (isolated_home / "alice" / "settings.yaml").write_text(text + "\n")
        with pytest.raises(ConfigError, match=match):
            load_settings(credentials=False)


def test_retired_select_keys_and_sections_still_load_with_a_warning(isolated_home):
    (isolated_home / "alice" / "settings.yaml").write_text(
        "select: {diversity_step: 0.5}\nread: {max_per_run: 10}\ndiversity: {enabled: false}\n"
    )
    warnings = load_settings(credentials=False).warnings
    assert any(warning.startswith("select.diversity_step") and "select.tau" in warning for warning in warnings)
    assert any(warning.startswith("read is not a setting") for warning in warnings)
    assert any(warning.startswith("diversity is not a setting") for warning in warnings)
