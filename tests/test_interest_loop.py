"""The Interest loop: unread Members, coverage and its prior on quality, Interest tiers, and the loop in a daily run."""

import json
from dataclasses import replace
from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path
from random import Random

import numpy as np
import pytest

from paperglean import daily
from paperglean.attributes import Attributes, ConstantInterest, Interest
from paperglean.cards import read_cards
from paperglean.config import load_settings
from paperglean.discovery import TIERS
from paperglean.models import Bucket, Extraction, ExtractionMethod, Screening, SourceRecord, Status
from paperglean.models import Path as QueuePath
from paperglean.pipeline.coverage import (
    Coverage, Diversity, VenueFacts, best, centred, coverage_tau, diversity_scores, draw_tier, edition_bands,
    edition_percentiles, interest_ranks, pre_qualities, tier_candidates, tier_windows, Pick, window_ranks,
)
from paperglean.profile import InterestQuota, load_profile
from paperglean.quality import ScreenedQuality
from paperglean.health import selection_report
from paperglean.read import placed_topics, unread_members
from paperglean.screen.llm import ScreeningError
from paperglean.select import RoundQuota
from paperglean.store.db import Database

DAY = date(2026, 11, 21)
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = json.loads((ROOT / "tests/fixtures/screen/matched.json").read_text())
TOPIC = "t_icl"


# Coverage, the prior on quality and tiers (pure functions)


def test_centring_separates_papers_that_raw_cosine_cannot():
    members = np.array([[1.0, 0.1, 0.0], [1.0, -0.1, 0.0], [1.0, 0.0, 0.1]])
    raw = members / np.linalg.norm(members, axis=1, keepdims=True)
    assert (raw @ raw.T).min() > 0.98
    rows = centred(members, members)
    assert np.allclose(np.linalg.norm(rows, axis=1), 1)
    assert rows[0] @ rows[1] == pytest.approx(-0.8)
    # A row at the mean becomes zero: it covers nothing and nothing covers it.
    assert not centred(members[:1] * 3, members[[0, 0]]).any()


def test_the_gain_is_capped_weighted_by_membership_and_spent_once_covered():
    members = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]])
    coverage = Coverage(members, np.array([1.0, 0.5, 1.0]), tau=0.55)
    candidates = np.array([[1.0, 0.0], [0.0, 1.0]])
    # Each candidate covers itself up to tau, its neighbour at 0.8 up to tau too (weight 0.5), the far one not at all.
    assert coverage.gains(candidates) == pytest.approx([0.55 + 0.5 * 0.55, 0.5 * 0.55 + 0.55])
    coverage.add(7, np.array([1.0, 0.0]))
    assert coverage.covered == [7]
    # The first candidate gains nothing more; the second still covers the third Member.
    assert coverage.gains(candidates) == pytest.approx([0.0, 0.55])
    similarity, index = coverage.nearest(candidates)
    assert similarity == pytest.approx([1.0, 0.0]) and list(index) == [0, 0]


def test_diversity_uses_initial_max_then_normalises_novelty():
    rows = np.array([[1.0, 0.0], [0.0, 1.0]])
    coverage = Coverage(rows[[0, 1, 1]], np.ones(3), tau=0.55)
    initial = float(coverage.gains(coverage.universe).max())
    assert initial == pytest.approx(1.1)
    assert [score.value for score in diversity_scores(rows, coverage, initial)] == pytest.approx([0.5, 1.0])
    coverage.add(11, rows[1])
    assert [score.value for score in diversity_scores(rows, coverage, initial)] == pytest.approx([0.5, 0.0])
    coverage.add(10, rows[0])
    scores = diversity_scores(np.array([[0.6, 0.8], [0.8, 0.6], [1.0, 0.0]]), coverage, initial)
    assert [score.value for score in scores] == pytest.approx([1, 1, 0])
    assert [score.nearest for score in scores] == [11, 10, 10]
    assert all(score.fallback and score.gain == 0 for score in scores)


def test_tau_is_the_percentile_of_nearest_other_papers():
    rows = np.array([[1.0, 0.0], [0.8, 0.6], [-1.0, 0.0]])
    assert coverage_tau(rows, 90) == pytest.approx(0.8)
    assert coverage_tau(rows, 25) == pytest.approx(0.4)
    assert coverage_tau(rows[:1], 90) == 0.0


def _gains(*gains):
    return [Diversity(0.0, gain, False, None, 0.0) for gain in gains]


def test_window_ranks_are_mid_rank_percentiles():
    assert window_ranks([1.0, 1.0, 3.0]) == pytest.approx([1 / 3, 1 / 3, 5 / 6])
    assert window_ranks([0.7]) == [0.5]
    assert window_ranks([0.9, 0.9, 0.9]) == [0.5, 0.5, 0.5]
    assert window_ranks([]) == []


def test_pick_modes_rank_d_and_q_within_the_window():
    config = load_settings(credentials=False).select
    ids = [3, 2, 1]
    scores = _gains(3.0, 2.4, 0.0)
    quality = [0.2, 0.9, 1.0]
    # λ 0 takes the highest gain; λ 1 the highest q among papers that still gain coverage.
    assert tuple(best(ids, scores, quality, replace(config, mode="diversity"))) == pytest.approx((0, 5 / 6, 5 / 6, 1 / 6))
    assert tuple(best(ids, scores, quality, replace(config, mode="quality"))) == pytest.approx((1, 0.5, 0.5, 0.5))
    # Weighted mode with every score tied falls back to raw q, then the lower paper id.
    assert best(ids, scores, quality, config).index == 2
    assert best(ids[:2], _gains(1.0, 1.0), [0.5, 0.5], config).index == 1


def test_weighted_picks_prefer_a_balanced_candidate_over_one_sided_ones():
    config = load_settings(credentials=False).select
    ids = [1, 2, 3, 4]
    # Most gain with the lowest q, then a balanced paper, then the highest q with the least gain.
    scores, quality = _gains(10.0, 9.0, 0.5, 1.0), [0.1, 0.8, 0.9, 0.5]
    pick = best(ids, scores, quality, config)
    assert tuple(pick) == pytest.approx((1, 0.625, 0.625, 0.625))
    assert best(ids, scores, quality, replace(config, quality_weight=0.0)).index == 0
    assert best(ids, scores, quality, replace(config, quality_weight=1.0)).index == 2


def test_equal_q_leaves_the_pick_to_diversity_and_one_candidate_takes_the_middle():
    config = load_settings(credentials=False).select
    # A journal window: every paper has the venue's quality, so q ranks 0.5 everywhere.
    pick = best([1, 2, 3], _gains(0.2, 0.7, 0.4), [0.85] * 3, config)
    assert (pick.index, pick.score, pick.quality_rank) == (1, pytest.approx(0.5 * 5 / 6 + 0.25), 0.5)
    assert best([7], _gains(0.0), [0.3], config) == Pick(0, 0.5, 0.5, 0.5)
    # Tied gains in diversity mode go to the higher q.
    assert best([1, 2], _gains(1.0, 1.0), [0.2, 0.6], replace(config, mode="diversity")).index == 1


def test_a_novelty_fallback_ranks_by_distance_to_the_covered_set():
    config = load_settings(credentials=False).select
    fallback = [Diversity(0.0, 0.0, True, 5, similarity) for similarity in (0.9, 0.2, 0.5)]
    pick = best([1, 2, 3], fallback, [0.5, 0.5, 0.5], replace(config, mode="diversity"))
    assert (pick.index, pick.diversity_rank) == (1, pytest.approx(5 / 6))


def test_pre_read_quality_is_the_edition_percentile_with_decision_first():
    pool = [
        VenueFacts(1, "iclr", 2026, 3.0, "oral"),
        VenueFacts(2, "iclr", 2026, 4.0, "poster"),
        VenueFacts(3, "iclr", 2026, 4.0, "poster"),
        VenueFacts(4, "iclr", 2025, 4.0, "poster"),
        VenueFacts(5, "arxiv", None, None, None),
    ]
    priors = pre_qualities(pool, {1, 2, 3, 4, 5})
    # An oral ranks above every poster whatever its rating; tied posters share the mid-rank of the base band.
    assert priors == pytest.approx({1: 2 / 3 + 1 / 6, 2: 1 / 3, 3: 1 / 3, 4: 0.5, 5: 0.5})
    assert pre_qualities(pool, {2}) == {2: priors[2]}


def test_pre_read_quality_bands_stack_by_share_and_spread_ratings_by_mid_rank():
    pool = [
        *(VenueFacts(paper_id, "neurips", 2026, float(paper_id), "poster") for paper_id in range(1, 9)),
        VenueFacts(9, "neurips", 2026, None, "poster"),
        VenueFacts(10, "neurips", 2026, 1.0, "spotlight"),
        VenueFacts(11, "neurips", 2026, 2.0, "oral"),
        VenueFacts(12, "neurips", 2026, 1.0, "untiered"),
        VenueFacts(13, "neurips", 2026, None, None),
    ]
    (edition,) = edition_bands(pool)
    assert edition.signal
    assert {band: (round(entry.lower, 4), round(entry.upper, 4), entry.papers, entry.rated)
            for band, entry in edition.bands.items()} == {
        "base": (0.0, round(11 / 13, 4), 11, 9), "spotlight": (round(11 / 13, 4), round(12 / 13, 4), 1, 1),
        "oral": (round(12 / 13, 4), 1.0, 1, 1),
    }
    q = edition_percentiles(pool)
    width = 11 / 13
    # Rated base-band papers spread over [0, 11/13] by mid-rank (ties averaged); unrated ones take the midpoint.
    assert q[1] == pytest.approx(width * 1 / 9) and q[12] == pytest.approx(width * 1 / 9)
    assert q[8] == pytest.approx(width * 8.5 / 9)
    assert q[9] == q[13] == pytest.approx(width / 2)
    assert q[10] == pytest.approx(11.5 / 13) and q[11] == pytest.approx(12.5 / 13)


def test_pre_read_quality_without_ratings_uses_band_midpoints_and_without_signal_the_venue_quality():
    pool = [
        *(VenueFacts(paper_id, "icml", 2026, None, "poster") for paper_id in range(1, 10)),
        VenueFacts(10, "icml", 2026, None, "spotlight"),
        VenueFacts(11, "jmlr", None, None, None),
        VenueFacts(12, "colt", 2026, None, "untiered"),
        VenueFacts(13, "arxiv", None, None, None),
    ]
    venue_quality = {"jmlr": 0.85, "icml": 0.1}
    q = pre_qualities(pool, set(range(1, 14)), venue_quality)
    assert q[1] == pytest.approx(0.45) and q[10] == pytest.approx(0.95)
    # Venue quality applies only to editions without in-venue signal.
    assert (q[11], q[12], q[13]) == (0.85, 0.5, 0.5)
    assert set(edition_percentiles(pool)) == set(range(1, 11))


def test_interest_ranks_and_tier_draws():
    interest = {paper_id: paper_id / 10 for paper_id in range(1, 11)}
    assert list(interest_ranks(interest, Random(0))) == list(range(10, 0, -1))
    tied = dict.fromkeys(range(20), 0.5)
    assert interest_ranks(tied, Random(1)) == interest_ranks(tied, Random(1))
    assert interest_ranks(tied, Random(1)) != interest_ranks(tied, Random(2))
    rng = Random(0)
    draws = [draw_tier(rng, (0.5, 0.2, 0.3)) for _ in range(4000)]
    assert [draws.count(tier) / 4000 for tier in TIERS] == pytest.approx([0.5, 0.2, 0.3], abs=0.03)


@pytest.mark.parametrize(("count", "windows"), [
    (0, (0, 0, 0)), (1, (1, 1, 1)), (4, (4, 4, 4)), (5, (5, 5, 5)),
    (8, (5, 8, 8)), (12, (5, 10, 12)), (25, (5, 10, 25)), (50, (5, 15, 50)), (100, (10, 30, 100)),
])
def test_nested_tier_window_sizes(count, windows):
    config = load_settings(credentials=False).select
    assert tier_windows(count, config.tier_reach, config.tier_step) == dict(zip(TIERS, windows, strict=True))


def test_tier_reach_keeps_exact_products_at_their_integer_ceiling():
    assert tier_windows(100, (0.07, 0.14), 0) == {"high": 7, "medium": 14, "low": 100}


def test_higher_rank_never_has_lower_eligibility():
    config = load_settings(credentials=False).select
    for count in range(1, 61):
        windows = tier_windows(count, config.tier_reach, config.tier_step)
        eligibility = [
            sum(share / windows[tier] for tier, share in zip(TIERS, config.tier_draws, strict=True) if rank < windows[tier])
            for rank in range(count)
        ]
        assert all(higher >= lower > 0 for higher, lower in pairwise(eligibility))
        assert sum(eligibility) == pytest.approx(1)


def test_an_exhausted_tier_widens_to_the_first_available_window():
    ranks = {paper_id: paper_id for paper_id in range(12)}
    windows = tier_windows(12, (0.1, 0.3), 5)
    assert tier_candidates([4, 8, 11], ranks, windows, "high") == ([4], 1)
    assert tier_candidates([8, 11], ranks, windows, "high") == ([8], 0)
    assert tier_candidates([11], ranks, windows, "high") == ([11], 0)
    assert tier_candidates([11], ranks, windows, "medium") == ([11], 0)
    assert tier_candidates([4, 8, 11], ranks, windows, "low") == ([4, 8, 11], 3)


# Unread Members


def _paper(db, title, *, bucket=Bucket.ARXIV, venue=None, day=DAY):
    paper_id = db.upsert_paper(SourceRecord(
        title=title, abstract="A", authors=(), paper_date=day, url="https://example.test/p", bucket=bucket,
        source="fixture", source_id=title, venue=venue,
    ))
    db.set_status(paper_id, Status.EMBEDDED)
    return paper_id


def _set_interest(profile, counts):
    """The profile with every topic's `interest` set to `counts`."""
    interest = InterestQuota(counts=counts)
    return replace(profile, topics=tuple(replace(topic, interest=interest) for topic in profile.topics))


def test_unread_members_are_never_screened_members_at_quota_venues():
    settings = load_settings(credentials=False)
    loaded = load_profile(ROOT / "tests/fixtures/profile_with_seeds.yaml", settings.gate)
    profile = _set_interest(replace(loaded, topics=(loaded.active_topics[0],), quotas={"explore": {}}),
                            {"arxiv": 2, "jmlr": 1})
    with Database(":memory:") as db:
        newest = _paper(db, "Newest", day=DAY)
        older = _paper(db, "Older", day=DAY - timedelta(days=2))
        journal = _paper(db, "Journal", bucket=Bucket.JOURNAL, venue="JMLR", day=DAY - timedelta(days=30))
        no_slot = _paper(db, "No slot", bucket=Bucket.CONFERENCE, venue="ICLR")
        future = _paper(db, "Tomorrow", day=DAY + timedelta(days=1))
        screened = _paper(db, "Already screened")
        db.insert_screening(
            paper_id=screened, run_date=DAY, path="interest", queue="interest.arxiv", queue_topic=TOPIC, queue_pos=1,
            gate_score=0.8, gate_topic_id=TOPIC, llm_model="m", profile_hash="h", output=OUTPUT, quality=4,
            score_capped=False, topic_id=TOPIC, suggested_topic=None, passed=True, reject_reason=None, tokens_in=0,
            tokens_cached=0, tokens_out=0, selection=None,
        )
        failed = _paper(db, "Failed")
        db.set_status(failed, Status.SCREEN_FAILED, "Invalid JSON")
        members = {TOPIC: dict.fromkeys([newest, older, journal, no_slot, future, screened, failed], 0.9)}
        unread = unread_members(db, profile, members, DAY)
        assert sorted(paper.id for paper, _ in unread[TOPIC]) == sorted([newest, older, journal])
        assert dict((paper.id, venue) for paper, venue in unread[TOPIC])[journal] == "jmlr"
        # An extra round's one queue reads only its own venues and topic, even ones a count of 0 leaves out.
        quiet = _set_interest(profile, {"arxiv": 2, "jmlr+iclr": 0})
        default = unread_members(db, quiet, members, DAY)
        assert sorted(paper.id for paper, _ in default[TOPIC]) == sorted([newest, older])
        venue_set = RoundQuota(QueuePath.INTEREST, "jmlr+iclr", 1, TOPIC)
        only = unread_members(db, quiet, members, DAY, only=venue_set)
        assert sorted(paper.id for paper, _ in only[TOPIC]) == sorted([journal, no_slot])
        arxiv = unread_members(db, quiet, members, DAY, only=RoundQuota(QueuePath.INTEREST, "arxiv", 1, TOPIC))
        assert sorted(paper.id for paper, _ in arxiv[TOPIC]) == sorted([newest, older])
        assert unread_members(db, profile, members, DAY, only=RoundQuota(QueuePath.EXPLORE, "jmlr", 1)) == {TOPIC: []}


def test_a_screened_paper_belongs_to_the_topic_its_screening_placed_it_in():
    from paperglean.membership import choose_topic, group_members

    accepted = {1: {"t_a": 0.9, "t_b": 0.6}, 2: {"t_a": 0.9, "t_b": 0.6}, 3: {"t_a": 0.7}, 4: {"t_b": 0.55, "t_a": 0.55}}
    # Unread papers: the highest probability (ties to the topic id that sorts first).
    assert group_members(accepted, ["t_a", "t_b"]) == {"t_a": {1: 0.9, 2: 0.9, 3: 0.7, 4: 0.55}, "t_b": {}}
    # Screened papers: the Screening's topic when it accepts the paper, else as before.
    grouped = group_members(accepted, ["t_a", "t_b"], {1: "t_b", 3: "t_b", 4: None})
    assert grouped == {"t_a": {2: 0.9, 3: 0.7, 4: 0.55}, "t_b": {1: 0.6}}
    assert choose_topic({"t_a": 0.9}, "t_none") == "t_a"


# The loop in a daily run


class Clusters:
    """Seeds at [1, 0, 0]; "A ..." papers at [1, 0.5, 0] and "B ..." at [1, -0.5, 0], two clusters of Members of
    t_icl that raw cosine barely tells apart; "Background ..." at [-1, 0, 0], outside every topic."""

    def embed(self, texts):
        def vector(text):
            if text.startswith("Background"):
                return [-1.0, 0.0, 0.0]
            if text.startswith("A "):
                return [1.0, 0.5, 0.0]
            if text.startswith("B "):
                return [1.0, -0.5, 0.0]
            return [1.0, 0.0, 0.0]

        return np.array([vector(text) for text in texts])


class Ranked(Interest):
    """An Interest model that ranks papers by id (higher is better) and has validated the given Topics."""

    def __init__(self, topics):
        self.topics = frozenset(topics)

    def values(self, ctx, topic_id, paper_ids):
        return {paper_id: paper_id / 1000 for paper_id in paper_ids}

    def ranked_topics(self, ctx):
        return self.topics


@pytest.fixture
def loop(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=3))
    loaded = load_profile(ROOT / "tests/fixtures/profile_with_seeds.yaml", settings.gate)
    profile = replace(loaded, topics=(loaded.active_topics[0],), paths={"interest": True, "explore": False},
                      quotas={"explore": {}})
    profile = _set_interest(profile, {"arxiv": 2})

    def resolve(ref, **_kwargs):
        kind, _, title = ref.partition(":")
        return SourceRecord(title=title.strip(), abstract="Abstract", authors=(), paper_date=DAY - timedelta(days=400),
                            url="https://example.test/seed", bucket=Bucket.ARXIV, source="fixture",
                            source_id=title.strip(), arxiv_id=title.strip() if kind == "arxiv" else None)

    screened = []
    verdicts = {}

    def screen(paper, _extraction, active, _settings):
        screened.append(paper.title)
        verdict = verdicts.get(paper.title)
        if isinstance(verdict, Exception):
            raise verdict
        score = 1 if verdict == "low" else 4
        return Screening(paper_id=paper.id, llm_model="offline", profile_hash=active.hash,
                         output=_scored(OUTPUT, score))

    monkeypatch.setattr("paperglean.daily.resolve_seed", resolve)
    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    monkeypatch.setattr("paperglean.daily.extract_paper", lambda _db, _http, _settings, paper_id, **_: Extraction(
        paper_id=paper_id, method=ExtractionMethod.HTML, outline=("Intro",), intro="Intro", conclusion="End"))
    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    return settings, profile, screened, verdicts


def _pool(db, arxiv=(), jmlr=()):
    for title in arxiv:
        db.upsert_paper(SourceRecord(title=title, abstract="Abstract", authors=(), paper_date=DAY,
                                     url="https://example.test/p", bucket=Bucket.ARXIV, source="fixture",
                                     source_id=title))
    for title in jmlr:
        db.upsert_paper(SourceRecord(title=title, abstract="Abstract", authors=(), paper_date=DAY - timedelta(days=3),
                                     url="https://example.test/p", bucket=Bucket.JOURNAL, source="fixture",
                                     source_id=title, venue="JMLR"))
    for number in range(20):
        db.upsert_paper(SourceRecord(title=f"Background {number}", abstract="Abstract", authors=(), paper_date=DAY,
                                     url="https://example.test/p", bucket=Bucket.CONFERENCE, source="fixture",
                                     source_id=f"Background {number}", venue="Unlisted venue"))


def _interest_cards(db, profile, day=DAY):
    return [card for card in read_cards(db, profile, day)["cards"] if card["path"] == "interest"]


def test_the_loop_covers_both_clusters_before_repeating_one(loop, tmp_path):
    settings, profile, screened, _ = loop
    with Database(tmp_path / "db.sqlite") as db:
        _pool(db, arxiv=[f"A {n}" for n in range(5)] + ["B 0", "B 1"])
        stats = daily.run_daily(db, settings, profile, Clusters(), DAY, gate_dir=tmp_path / "gate")
        cards = _interest_cards(db, profile)
    # The bigger cluster first, then the other, though it has fewer and later papers; two calls for two cards.
    assert screened == ["A 0", "B 0"]
    assert sorted(card["title"] for card in cards) == ["A 0", "B 0"]
    topic = stats["topics"][TOPIC]
    assert (topic["unread"], topic["read"], topic["cards"], topic["covered"], topic["fallback"]) == (7, 2, 2, 0, 0)
    assert topic["tiered"] is False and topic["tiers"] == {} and topic["reserve"] == 0
    second = next(card["why"] for card in cards if card["title"] == "B 0")
    assert second["method"] == "coverage" and second["pool"] == 6
    coverage = second["coverage"]
    assert coverage["covered"] == 1 and coverage["tier"] is None and not coverage["fallback"]
    assert coverage["nearest_covered"] == {"title": "A 0", "similarity": 0.0}
    assert coverage["score"] == pytest.approx((coverage["diversity_rank"] + coverage["quality_rank"]) / 2, abs=1e-4)
    assert coverage["interest"] == 0.5 and 0.5 <= coverage["membership"] <= 1


def test_venue_set_cards_are_picked_together_and_separate_groups_keep_their_own_counts(loop, tmp_path):
    settings, profile, screened, _ = loop
    profile = _set_interest(profile, {"iclr+jmlr": 2, "colt": 1})
    with Database(tmp_path / "db.sqlite") as db:
        _pool(db, arxiv=["A 9"], jmlr=["A 0", "B 0"])
        iclr = db.upsert_paper(SourceRecord(title="A 1", abstract="Abstract", authors=(), paper_date=DAY,
                                            url="https://example.test/p", bucket=Bucket.CONFERENCE, source="fixture",
                                            source_id="A 1", venue="ICLR"))
        colt = db.upsert_paper(SourceRecord(title="B 1", abstract="Abstract", authors=(), paper_date=DAY,
                                            url="https://example.test/c", bucket=Bucket.CONFERENCE, source="fixture",
                                            source_id="B 1", venue="COLT"))
        stats = daily.run_daily(db, settings, profile, Clusters(), DAY, gate_dir=tmp_path / "gate")
        # The arXiv paper is a Member too, but no queue of the topic picks from arXiv.
        assert stats["topics"][TOPIC]["members"] == 5 and stats["topics"][TOPIC]["unread"] == 4
        # `iclr+jmlr` picks 2 together (no share per venue: JMLR wins both); `colt` keeps its own slot for 1.
        assert set(stats["queues"]) == {"interest.iclr+jmlr/t_icl", "interest.colt/t_icl"}
        assert stats["queues"]["interest.iclr+jmlr/t_icl"]["cards"] == 2
        assert stats["queues"]["interest.colt/t_icl"]["cards"] == 1
        assert screened == ["A 0", "B 1", "B 0"]
        assert db.get_paper(iclr).status == Status.EMBEDDED
        assert db.get_paper(colt).status == Status.CARDED
        rows = db.conn.execute(
            "SELECT queue, json_extract(selection_json, '$.venue') FROM screenings ORDER BY card_no"
        ).fetchall()
        assert [tuple(row) for row in rows] == [
            ("interest.colt", "colt"), ("interest.iclr+jmlr", "jmlr"), ("interest.iclr+jmlr", "jmlr"),
        ]
        assert [(card["why"]["coverage"]["queue"], card["why"]["coverage"]["venue"])
                for card in _interest_cards(db, profile)] == [
            ("colt", "colt"), ("iclr+jmlr", "jmlr"), ("iclr+jmlr", "jmlr"),
        ]
        # Statistics and topic placement go by each paper's own venue.
        report = selection_report(db, settings, db.window_screenings(after=None, until=DAY))
        assert sorted(report["interest"]["venues"]) == ["colt", "jmlr"]
        placed = {db.find_paper_by_title(title).id for title in ("A 0", "B 0", "B 1")}
        assert set(placed_topics(db, profile)) == placed
        assert placed_topics(db, _set_interest(profile, {"iclr": 2})) == {}


def test_the_covered_set_is_shared_across_venues_and_days(loop, tmp_path):
    settings, profile, screened, _ = loop
    profile = _set_interest(profile, {"arxiv": 1, "jmlr": 1})
    with Database(tmp_path / "db.sqlite") as db:
        _pool(db, arxiv=["A 0", "A 1", "A 2", "B 0"], jmlr=["A 3", "B 1"])
        daily.run_daily(db, settings, profile, Clusters(), DAY, gate_dir=tmp_path / "gate")
        # The arXiv slot picks first and covers cluster A, so the JMLR slot turns to cluster B.
        assert screened == ["A 0", "B 1"]
        # The next day both slots start from the covered set, which already holds both clusters: nothing gains.
        stats = daily.run_daily(db, settings, profile, Clusters(), DAY + timedelta(days=1), gate_dir=tmp_path / "gate")
        assert stats["topics"][TOPIC]["covered"] == 2 and stats["topics"][TOPIC]["fallback"] == 2
        later = _interest_cards(db, profile, DAY + timedelta(days=1))
        assert all(card["why"]["coverage"]["fallback"] for card in later)
        # Outside the window the old cards no longer cover the topic.
        far = DAY + timedelta(days=settings.select.window_days + 2)
        db.upsert_paper(SourceRecord(title="A 9", abstract="Abstract", authors=(), paper_date=far,
                                     url="https://example.test/p", bucket=Bucket.ARXIV, source="fixture",
                                     source_id="A 9"))
        stats = daily.run_daily(db, settings, profile, Clusters(), far, gate_dir=tmp_path / "gate")
        assert stats["topics"][TOPIC]["covered"] == 0 and stats["topics"][TOPIC]["fallback"] == 0


def test_rejected_and_failed_papers_do_not_join_the_covered_set(loop, tmp_path):
    settings, profile, screened, verdicts = loop
    verdicts.update({"A 0": "low", "A 1": ScreeningError("Invalid JSON")})
    with Database(tmp_path / "db.sqlite") as db:
        _pool(db, arxiv=[f"A {n}" for n in range(4)] + ["B 0"])
        stats = daily.run_daily(db, settings, profile, Clusters(), DAY, gate_dir=tmp_path / "gate")
        cards = _interest_cards(db, profile)
        assert db.find_paper_by_title("A 0").status == Status.REJECTED
        assert db.find_paper_by_title("A 1").status == Status.SCREEN_FAILED
    # Cluster A stays uncovered until a paper of it becomes a card; then B.
    assert screened == ["A 0", "A 1", "A 2", "B 0"]
    topic = stats["topics"][TOPIC]
    assert (topic["read"], topic["screen_failed"], topic["excluded"], topic["cards"]) == (3, 1, {"below_floor": 1}, 2)
    assert {card["title"]: card["why"]["coverage"]["covered"] for card in cards} == {"A 2": 0, "B 0": 1}
    assert stats["queues"]["interest.arxiv/t_icl"]["candidates"] == 4


def test_the_loop_stops_at_its_try_budget(loop, tmp_path):
    settings, profile, screened, verdicts = loop
    settings = replace(settings, try_factor=1)
    verdicts.update({"A 0": "low", "A 1": "low"})
    with Database(tmp_path / "db.sqlite") as db:
        _pool(db, arxiv=["A 0", "A 1", "B 0"])
        stats = daily.run_daily(db, settings, profile, Clusters(), DAY, gate_dir=tmp_path / "gate")
    assert screened == ["A 0", "A 1"]
    assert stats["topics"][TOPIC]["empty"] == {"interest.arxiv/t_icl": {"missing": 2, "reason": "tries_spent"}}


def test_a_provider_outage_leaves_the_paper_unread_and_three_in_a_row_stop_the_run(loop, tmp_path):
    settings, profile, screened, verdicts = loop
    outage = ScreeningError("503", transient=True)
    verdicts.update({"A 0": outage})
    with Database(tmp_path / "db.sqlite") as db:
        _pool(db, arxiv=["A 0", "A 1", "B 0"])
        stats = daily.run_daily(db, settings, profile, Clusters(), DAY, gate_dir=tmp_path / "gate")
        # One outage: the paper stays unread and the loop goes on.
        assert screened == ["A 0", "A 1", "B 0"] and stats["llm_unavailable"] == 1
        assert db.find_paper_by_title("A 0").status == Status.EMBEDDED
        verdicts.update({"A 0": outage, "A 2": outage, "A 3": outage})
        for title in ("A 2", "A 3"):
            db.upsert_paper(SourceRecord(title=title, abstract="Abstract", authors=(), paper_date=DAY,
                                         url="https://example.test/p", bucket=Bucket.ARXIV, source="fixture",
                                         source_id=title))
        with pytest.raises(RuntimeError, match="failed 3 times in a row"):
            daily.run_daily(db, settings, profile, Clusters(), DAY + timedelta(days=1), gate_dir=tmp_path / "gate")
        row = db.conn.execute("SELECT status, stats_json FROM runs ORDER BY id DESC").fetchone()
        assert row["status"] == "failed" and json.loads(row["stats_json"])["llm_unavailable"] == 3
        assert {db.find_paper_by_title(title).status for title in ("A 0", "A 2", "A 3")} == {Status.EMBEDDED}


@pytest.mark.parametrize(("ranked", "tiered"), [({TOPIC}, True), ({"t_other"}, False), (None, False)])
def test_picks_draw_interest_tiers_only_when_their_topic_ranks_by_interest(loop, tmp_path, monkeypatch, ranked, tiered):
    settings, profile, screened, _ = loop
    profile = _set_interest(profile, {"arxiv": 4})
    interest = Ranked(ranked) if ranked is not None else ConstantInterest()
    monkeypatch.setattr("paperglean.daily.load_attributes",
                        lambda _settings: Attributes(quality=ScreenedQuality(), interest=interest))
    with Database(tmp_path / "db.sqlite") as db:
        titles = [f"A {n}" for n in range(6)] + [f"B {n}" for n in range(4)]
        _pool(db, arxiv=titles)
        ids = [db.find_paper_by_title(title).id for title in titles]
        stats = daily.run_daily(db, settings, profile, Clusters(), DAY, gate_dir=tmp_path / "gate")
        cards = _interest_cards(db, profile)
    topic = stats["topics"][TOPIC]
    assert topic["tiered"] is tiered and len(cards) == 4
    assert sum(topic["tiers"].values()) == (4 if tiered else 0)
    assert all((card["why"]["coverage"]["tier"] in TIERS) is tiered for card in cards)
    ranks = {paper_id: rank for rank, paper_id in enumerate(reversed(ids))}
    windows = tier_windows(len(ids), settings.select.tier_reach, settings.select.tier_step)
    by_title = {card["title"]: card for card in cards}
    for title in screened:
        card = by_title[title]
        coverage = card["why"]["coverage"]
        if tiered:
            candidates, drawn_size = tier_candidates(ids, ranks, windows, coverage["tier"])
            assert card["paper_id"] in candidates
            assert coverage["tier_size"] == drawn_size
        else:
            assert coverage["tier_size"] is None
        ids.remove(card["paper_id"])


def _scored(output, score):
    """`output` with originality and significance both rated `score`, so its composed Quality is `score`."""
    quality = output["quality"]
    return {**output, "quality": {
        **quality, "originality": {**quality["originality"], "rating": score},
        "significance": {**quality["significance"], "rating": score},
    }}
