import re
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from paperglean.config import load_settings
from paperglean.models import Bucket, DecisionType, Path, PoolScore, SourceRecord, Status
from paperglean.profile import load_profile
from paperglean.select import RoundQuota, round_quota, select_candidates
from paperglean.store.db import Database

TODAY = date(2026, 11, 21)
VERSION = "2026-11-21T03:00:00Z"


def _record(title, bucket, age, *, venue=None, year=None, tier=None):
    defaults = {Bucket.JOURNAL: "JMLR", Bucket.CONFERENCE: "ICLR"}
    return SourceRecord(
        title=title, abstract="Abstract", authors=(), paper_date=TODAY - timedelta(days=age),
        bucket=bucket, source=bucket.value, source_id=title, url="https://example.org/paper",
        venue=venue if venue is not None else defaults.get(bucket), venue_year=year, decision_type=tier,
    )


def _add(db, title, bucket, age, score, *, year=None, tier=None):
    paper_id = db.upsert_paper(_record(title, bucket, age, year=year, tier=tier))
    db.set_status(paper_id, Status.EMBEDDED)
    return PoolScore(
        paper_id=paper_id, gate_score=score,
        topic_scores={"t_icl": score}, gate_model_version=VERSION,
    )


def _queue_titles(db, candidates, queue):
    return [db.get_paper(candidate.paper_id).title for candidate in candidates if candidate.queue == queue]


def _selection_fixture(db):
    return [
        _add(db, "Recent arXiv third", Bucket.ARXIV, 1, 0.2),
        _add(db, "Recent arXiv first", Bucket.ARXIV, 0, 0.8),
        _add(db, "Recent arXiv second", Bucket.ARXIV, 7, 0.6),
        _add(db, "Expired arXiv high score", Bucket.ARXIV, 8, 1.0),
        _add(db, "Future arXiv high score", Bucket.ARXIV, -1, 1.0),
        _add(db, "High-score older journal", Bucket.JOURNAL, 40, 0.8),
        _add(db, "High-score oldest journal", Bucket.JOURNAL, 90, 0.9),
        _add(db, "Newer journal", Bucket.JOURNAL, 2, 0.1),
        _add(db, "Older journal", Bucket.JOURNAL, 3, 0.4),
        _add(db, "Oldest journal", Bucket.JOURNAL, 4, 0.7),
        _add(db, "Interest poster", Bucket.CONFERENCE, 30, 0.95, year=2026, tier=DecisionType.POSTER),
        _add(db, "Interest oral", Bucket.CONFERENCE, 30, 0.9, year=2026, tier=DecisionType.ORAL),
        _add(db, "Explore oral", Bucket.CONFERENCE, 30, 0.1, year=2026, tier=DecisionType.ORAL),
        _add(db, "Explore untiered", Bucket.CONFERENCE, 30, 0.2, year=2026, tier=DecisionType.UNTIERED),
        _add(db, "Explore spotlight", Bucket.CONFERENCE, 30, 0.4, year=2026, tier=DecisionType.SPOTLIGHT),
        _add(db, "Explore second spotlight", Bucket.CONFERENCE, 30, 0.4, year=2026, tier=DecisionType.SPOTLIGHT),
        _add(db, "Explore older oral", Bucket.CONFERENCE, 300, 0.5, year=2025, tier=DecisionType.ORAL),
        _add(db, "Explore older spotlight", Bucket.CONFERENCE, 300, 0.1, year=2025, tier=DecisionType.SPOTLIGHT),
        _add(db, "Excluded poster", Bucket.CONFERENCE, 30, 0.7, year=2026, tier=DecisionType.POSTER),
    ]


def test_candidate_queues_apply_quota_ordering_and_deduplication():
    settings = replace(load_settings(), try_factor=2)
    profile = replace(
        load_profile("tests/fixtures/profile_with_seeds.yaml", settings.gate),
        quotas={"interest": {"arxiv": 1, "jmlr": 1, "iclr": 1},
                "explore": {"jmlr": 1, "iclr": 3}},
    )
    with Database(":memory:") as db, Database(":memory:") as other:
        scores = _selection_fixture(db)
        same_scores = _selection_fixture(other)
        candidates = select_candidates(db, settings, profile, scores, TODAY)

        assert _queue_titles(db, candidates, "interest.arxiv") == [
            "Recent arXiv first", "Recent arXiv second",
        ]
        assert _queue_titles(db, candidates, "interest.jmlr") == [
            "High-score oldest journal", "High-score older journal",
        ]
        assert _queue_titles(db, candidates, "interest.iclr") == ["Interest poster", "Interest oral"]
        assert _queue_titles(db, candidates, "explore.jmlr") == ["Newer journal", "Older journal"]
        conferences = _queue_titles(db, candidates, "explore.iclr")
        assert set(conferences[:2]) == {"Explore oral", "Explore untiered"}
        assert set(conferences[2:4]) == {"Explore spotlight", "Explore second spotlight"}
        assert conferences[4:] == ["Explore older oral", "Explore older spotlight"]
        assert len({candidate.paper_id for candidate in candidates}) == len(candidates) == 14
        assert select_candidates(other, settings, profile, list(reversed(same_scores)), TODAY) == candidates

        queues = list(dict.fromkeys(candidate.queue for candidate in candidates))
        assert queues == ["interest.arxiv", "interest.iclr", "interest.jmlr", "explore.iclr", "explore.jmlr"]
        for queue in queues:
            positions = [candidate.queue_pos for candidate in candidates if candidate.queue == queue]
            assert positions == list(range(1, len(positions) + 1))
        assert all(candidate.topic_scores == {"t_icl": candidate.gate_score} for candidate in candidates)
        assert all(candidate.gate_model_version == VERSION for candidate in candidates)
        db.set_status(candidates[0].paper_id, Status.REJECTED)
        assert candidates[0].paper_id not in {
            candidate.paper_id for candidate in select_candidates(db, settings, profile, scores, TODAY)
        }


def test_interest_topics_take_turns_using_their_own_scores():
    settings = replace(load_settings(), try_factor=2)
    profile = load_profile("tests/fixtures/gate/profile.yaml", settings.gate)
    profile = replace(profile, quotas={"interest": {"arxiv": 1}, "explore": {"jmlr": 0}})
    with Database(":memory:") as db:
        scores = []
        for title, alpha, beta in (
            ("Shared first", 0.96, 0.99),
            ("Alpha second", 0.95, 0.01),
            ("Beta second", 0.01, 0.97),
            ("Beta third", 0.01, 0.96),
            ("Alpha fourth", 0.79, 0.02),
        ):
            score = _add(db, title, Bucket.ARXIV, 0, max(alpha, beta))
            scores.append(replace(score, topic_scores={"t_alpha": alpha, "t_beta": beta}))
        db.conn.execute("UPDATE papers SET venue = 'ICLR' WHERE id = ?", (scores[0].paper_id,))
        _add(db, "Journal with zero quota", Bucket.JOURNAL, 0, 1.0)

        candidates = select_candidates(db, settings, profile, scores, TODAY)

        assert _queue_titles(db, candidates, "interest.arxiv") == [
            "Shared first", "Beta second", "Alpha second", "Beta third",
        ]
        assert [(candidate.queue_topic, candidate.queue_pos) for candidate in candidates] == [
            ("t_alpha", 1), ("t_beta", 2), ("t_alpha", 3), ("t_beta", 4),
        ]
        assert len({candidate.paper_id for candidate in candidates}) == len(candidates) == 4


@pytest.mark.parametrize("scored", [False, True])
def test_explore_only_keeps_eligible_papers_and_optional_scores(scored):
    settings = load_settings()
    profile = load_profile("tests/fixtures/gate/profile.yaml", settings.gate)
    profile = replace(
        profile, paths={"interest": False, "explore": True},
        topics=profile.topics if scored else (),
    )
    with Database(":memory:") as db:
        seed = _add(db, "Beta seed 1", Bucket.JOURNAL, 0, 0.7)
        journal = _add(db, "Eligible journal", Bucket.JOURNAL, 1, 0.4)
        screened = _add(db, "Screened journal", Bucket.JOURNAL, 2, 0.5)
        db.upsert_paper(_record("Ingested journal", Bucket.JOURNAL, 3))
        mismatched = db.upsert_paper(
            _record("ICLR listed as a journal", Bucket.JOURNAL, 0, venue="ICLR",
                    year=2026, tier=DecisionType.ORAL),
            seed_only=True,
        )
        db.set_status(mismatched, Status.EMBEDDED)
        profile = replace(profile, quotas={**profile.quotas, "explore": {"iclr": 1, "jmlr": 1}})
        db.conn.execute("""
            INSERT INTO screenings (paper_id, run_date, path, queue, queue_topic, llm_model, profile_hash,
                                    output_json, quality, passed)
            VALUES (?, ?, 'explore', 'explore.jmlr', NULL, 'model', 'hash', '{}', 4, 1)
        """, (screened.paper_id, TODAY.isoformat()))
        scores = [seed, journal, screened] if scored else []

        candidates = select_candidates(db, settings, profile, scores, TODAY)

        assert all(candidate.queue == "explore.jmlr" and candidate.queue_topic is None for candidate in candidates)
        assert [candidate.paper_id for candidate in candidates] == (
            [journal.paper_id] if scored else [seed.paper_id, journal.paper_id]
        )
        assert candidates[-1].gate_score == (0.4 if scored else None)
        assert candidates[-1].topic_scores == ({"t_icl": 0.4} if scored else {})
        assert candidates[-1].gate_model_version == (VERSION if scored else None)


def test_aged_out_arxiv_is_eligible_again_when_promoted_to_conference():
    settings = load_settings()
    settings = replace(
        settings,
        embedding=replace(settings.embedding, dimensions=2),
    )
    profile = load_profile("tests/fixtures/profile_with_seeds.yaml", settings.gate)
    profile = replace(profile, paths={"interest": False, "explore": True}, topics=())
    model_name = settings.embedding.model
    with Database(":memory:") as db:
        expired = _add(db, "Eventually a conference paper", Bucket.ARXIV, 8, 0.5)
        boundary = _add(db, "Boundary arXiv date", Bucket.ARXIV, 7, 0.5)
        journal = _add(db, "Journal archive", Bucket.JOURNAL, 100, 0.5)
        for score in (expired, boundary, journal):
            db.save_embedding(score.paper_id, model_name, np.array([1, 0]))
        db.save_embedding(expired.paper_id, "other-model", np.array([0, 1]))

        candidates = select_candidates(db, settings, profile, [], TODAY)
        assert [candidate.paper_id for candidate in candidates] == [journal.paper_id]
        assert db.get_paper(boundary.paper_id).status == Status.EMBEDDED
        assert db.get_paper(expired.paper_id).status == Status.AGED_OUT
        published = _record(
            "Eventually a conference paper", Bucket.CONFERENCE, 8,
            year=2026, tier=DecisionType.ORAL,
        )
        assert db.upsert_paper(published) == expired.paper_id
        assert db.get_paper(expired.paper_id).status == Status.EMBEDDED
        candidates = select_candidates(db, settings, profile, [], TODAY)
        assert _queue_titles(db, candidates, "explore.iclr") == ["Eventually a conference paper"]


def test_round_quota_reads_one_queue_and_rejects_the_rest():
    settings = load_settings()
    profile = load_profile("tests/fixtures/profile_with_seeds.yaml", settings.gate)
    topic = profile.active_topics[0].id
    assert round_quota("interest.jmlr=3", topic, profile) == RoundQuota(Path.INTEREST, "jmlr", 3, topic)
    assert round_quota("explore.iclr=2", None, profile) == RoundQuota(Path.EXPLORE, "iclr", 2)
    for value, topic_id, message in [
        ("jmlr=3", None, "interest.<venue>=N"),
        ("interest.jmlr=0", None, "N >= 1"),
        ("interest.nowhere=1", None, "Unknown venue"),
        ("explore.arxiv=1", None, "daily feed"),
        ("explore.jmlr=1", topic, "only to an interest quota"),
        ("interest.jmlr=1", "t_missing", "not an active topic"),
    ]:
        with pytest.raises(ValueError, match=re.escape(message)):
            round_quota(value, topic_id, profile)


def test_round_quota_replaces_the_profile_queues():
    settings = replace(load_settings(), try_factor=1)
    profile = replace(
        load_profile("tests/fixtures/profile_with_seeds.yaml", settings.gate),
        paths={"interest": True, "explore": False},
        quotas={"interest": {"arxiv": 1, "jmlr": 1}, "explore": {}},
    )
    with Database(":memory:") as db:
        scores = _selection_fixture(db)
        interest = select_candidates(db, settings, profile, scores, TODAY,
                                     only=RoundQuota(Path.INTEREST, "jmlr", 2))
        assert {(candidate.queue, candidate.queue_topic) for candidate in interest} == {("interest.jmlr", "t_icl")}
        assert _queue_titles(db, interest, "interest.jmlr") == ["High-score oldest journal", "High-score older journal"]
        # An Explore round runs even when the profile's Explore path is off.
        explore = select_candidates(db, settings, profile, scores, TODAY, only=RoundQuota(Path.EXPLORE, "jmlr", 1))
        assert [(candidate.queue, candidate.path) for candidate in explore] == [("explore.jmlr", Path.EXPLORE)]
        assert _queue_titles(db, explore, "explore.jmlr") == ["Newer journal"]
