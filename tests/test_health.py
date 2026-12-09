"""`paperglean health`: attention items, selection outcomes and rejection hotspots over the coverage window."""

import json
from dataclasses import replace
import shutil
from datetime import date, timedelta
from pathlib import Path

import pytest

from paperglean.cli import main
from paperglean.config import load_settings
from paperglean.health import _attention, health_report
from paperglean.models import Bucket, SourceRecord
from paperglean.paths import user_paths
from paperglean.profile import load_profile
from paperglean.review import tier_status
from paperglean.store.db import Database

DAY = date(2026, 12, 8)
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = json.loads((ROOT / "tests/fixtures/screen/matched.json").read_text())


def _screen(db, title, *, path="explore", venue="iclr", day=DAY, passed=True, reason=None, selection=None):
    paper_id = db.upsert_paper(SourceRecord(
        title=title, abstract="Abstract", authors=(), paper_date=day, url="https://example.test/paper",
        bucket=Bucket.CONFERENCE, source="fixture", source_id=title,
    ))
    db.insert_screening(
        paper_id=paper_id, run_date=day, path=path, queue=f"{path}.{venue}", queue_topic=None, queue_pos=1,
        gate_score=None, gate_topic_id=None, llm_model="offline", profile_hash="hash", output=OUTPUT, quality=4,
        score_capped=False, topic_id=None, suggested_topic=None, passed=passed,
        reject_reason=None if passed else reason or "low_quality", tokens_in=0, tokens_cached=0, tokens_out=0,
        selection=selection,
    )
    return paper_id


def _pick(tier, q, fallback=False):
    return {"method": "coverage", "tier": tier, "pre_quality": q, "fallback": fallback}


@pytest.fixture
def inputs():
    settings = load_settings(credentials=False)
    profile = load_profile(ROOT / "tests/fixtures/profile_with_seeds.yaml", settings.gate)
    return settings, profile


def test_health_reports_selection_rejections_and_what_needs_attention(inputs, tmp_path):
    settings, profile = inputs
    with Database(":memory:") as db:
        cards = [_screen(db, f"Card {index}", selection=_pick("high", 0.9 + index / 100)) for index in range(2)]
        rejected = [
            _screen(db, f"Rejected {index}", passed=False, selection=_pick("low", 0.5, fallback=index == 0))
            for index in range(3)
        ]
        negative = _screen(db, "Negative", passed=False, reason="negative", selection=_pick(None, 0.4))
        _screen(db, "Interest card", path="interest", venue="arxiv", selection=_pick(None, 0.5))
        _screen(db, "Too old", day=DAY - timedelta(days=settings.select.window_days), passed=False)
        db.replace_research_map(
            [(1, 0, 4, b"", ["shift", "robust"], "Robustness"), (2, 0, 3, b"", ["graphs"], None)],
            [(cards[0], 1), (cards[1], 2), (rejected[0], 1), (rejected[1], 1), (negative, 1), (rejected[2], 2)],
            built_on=DAY, embedding_model="offline", dim=2, papers=7,
        )
        report = health_report(db, settings, profile, DAY, gate_dir=tmp_path / "gate",
                               interest_path=tmp_path / "interest.json")
    assert report["window"] == {"days": 14, "after": "2026-11-24", "through": "2026-12-08"}
    explore = report["selection"]["explore"]
    assert {key: explore[key] for key in ("screened", "passed", "pass_rate", "rejected", "tries_per_card")} == {
        "screened": 6, "passed": 2, "pass_rate": 0.3333, "rejected": {"low_quality": 3, "negative": 1},
        "tries_per_card": 3.0,
    }
    assert explore["venues"]["iclr"]["screened"] == 6
    assert explore["tiers"] == {"high": {"draws": 2, "cards": 2}, "low": {"draws": 3, "cards": 0},
                                "untiered": {"draws": 1, "cards": 0}}
    assert explore["clusters"] == {"cards": 2, "placed": 2, "distinct": 2, "per_card": 1.0}
    assert explore["fallback"] == {"picks": 6, "fallback": 1, "rate": 0.1667}
    # Every Screening composes to the same Quality, so q cannot agree or disagree with it.
    assert explore["q_vs_quality"] == {"iclr": {"count": 6, "spearman": None}}
    assert report["selection"]["interest"]["passed"] == 1
    assert report["rejections"] == [{
        "cluster_id": 1, "label": "Robustness", "keywords": ["shift", "robust"], "rejected": 3,
        "reasons": {"low_quality": 2, "negative": 1}, "paths": {"explore": 3},
        "titles": ["Rejected 0", "Rejected 1", "Negative"],
    }]
    kinds = [item["kind"] for item in report["attention"]]
    assert kinds == ["rejection_rate", "interest_unranked", "interest_unranked", "tau_q_unsuggested",
                     "rejection_hotspots"]
    rate = report["attention"][0]
    assert rate["path"] == "explore" and "4 of 6" in rate["problem"] and "low_quality (3)" in rate["problem"]
    assert "select.explore_min_percentile" in rate["action"]
    assert all(item["action"] for item in report["attention"])
    assert set(report["topics"]) == {"membership_status", "explore_feedback", "discovery"}
    assert report["quality"]["tau_q"]["current"] == profile.tau_q


def test_health_command_and_retiring_commands(isolated_home, capsys):
    shutil.copyfile(ROOT / "tests/fixtures/profile_with_seeds.yaml", user_paths().profile)
    assert main(["health"]) == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert list(report) == ["window", "attention", "topics", "quality", "selection", "rejections"]
    assert captured.err == ""
    for command, section in (("gate-status", "topics"), ("quality-review", "quality")):
        assert main([command]) == 0
        captured = capsys.readouterr()
        assert json.loads(captured.out)
        assert f"`paperglean {command}` is retiring" in captured.err
        assert f"`{section}` section" in captured.err


def test_attention_names_each_topic_that_does_not_rank_by_interest():
    settings = load_settings(credentials=False)
    report = {
        "explore_state": "ready", "explore_cv_auc": 0.9, "cv_auc_within_topic": 0.62, "by_topic": {
            "t_ranked": {"examples": {"positive": 12, "weak_negative": 10, "negative": 2}, "cv_auc": 0.8,
                         "ranked": True, "reason": None},
            "t_poor": {"examples": {"positive": 11, "weak_negative": 20, "negative": 1}, "cv_auc": 0.41,
                       "ranked": False, "reason": None},
            "t_new": {"examples": {"positive": 0, "weak_negative": 3, "negative": 0}, "cv_auc": None,
                      "ranked": False, "reason": None},
        },
    }
    tiers = tier_status(settings, report)
    assert tiers["enabled"] is True and tiers["explore_enabled"] is True
    assert {topic: entry["ranked"] for topic, entry in tiers["topics"].items()} == {
        "t_ranked": True, "t_poor": False, "t_new": False,
    }
    assert tiers["note"].startswith("Interest tiers are on for t_ranked")
    quality = {"tau_q": {"suggested": 3.0, "negative_count": 1, "positive_count": 1}}
    items = [item for item in _attention({}, [], tiers, quality, [], "in the last 14 days")
             if item["kind"] == "interest_unranked"]
    assert [(item["path"], item["topic_id"], item["problem"]) for item in items] == [
        ("interest", "t_poor",
         "t_poor does not rank by Interest: it has a validation AUC of 0.410, under select.min_interest_auc 0.65"),
        ("interest", "t_new",
         "t_new does not rank by Interest: it needs 10 engaged and 10 not-engaged cards (has 0 and 3)"),
    ]
    # A stricter threshold applies at once, without a new validation.
    strict = replace(settings, select=replace(settings.select, min_interest_auc=0.85))
    assert tier_status(strict, report)["enabled"] is False

