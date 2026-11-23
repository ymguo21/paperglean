from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from paperglean.config import load_settings
from paperglean.models import Bucket, DecisionType, PoolScore, Queue, SourceRecord, Status
from paperglean.profile import load_profile
from paperglean.select import select_candidates
from paperglean.store.db import Database

TODAY = date(2026, 11, 21)
VERSION = "2026-11-21T03:00:00Z"


def _record(title, bucket, age, *, year=None, tier=None):
    return SourceRecord(
        title=title, abstract="Abstract", authors=(), paper_date=TODAY - timedelta(days=age),
        bucket=bucket, source=bucket.value, source_id=title, url="https://example.org/paper",
        venue_year=year, decision_type=tier,
    )


def _add(db, title, bucket, age, score, *, year=None, tier=None):
    paper_id = db.upsert_paper(_record(title, bucket, age, year=year, tier=tier))
    db.set_status(paper_id, Status.EMBEDDED)
    return PoolScore(
        paper_id=paper_id, gate_score=score,
        topic_scores={"some_topic": score}, gate_model_version=VERSION,
    )


def _queue_titles(db, candidates, queue):
    return [db.get_paper(candidate.paper_id).title for candidate in candidates if candidate.queue == queue]


def _selection_fixture(db):
    return [
        _add(db, "Recent arXiv third", Bucket.ARXIV, 1, 0.2),
        _add(db, "Recent arXiv first", Bucket.ARXIV, 0, 0.8),
        _add(db, "Recent arXiv second", Bucket.ARXIV, 7, 0.6),
        _add(db, "Old arXiv high score", Bucket.ARXIV, 8, 1.0),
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
        quotas={"interest": {"arxiv": 1, "journal": 1, "conference": 1},
                "explore": {"journal": 1, "conference": 3}},
    )
    with Database(":memory:") as db, Database(":memory:") as other:
        scores = _selection_fixture(db)
        same_scores = _selection_fixture(other)
        candidates = select_candidates(db, settings, profile, scores, TODAY)

        assert _queue_titles(db, candidates, Queue.INTEREST_ARXIV) == [
            "Recent arXiv first", "Recent arXiv second",
        ]
        assert _queue_titles(db, candidates, Queue.INTEREST_JOURNAL) == [
            "High-score oldest journal", "High-score older journal",
        ]
        assert _queue_titles(db, candidates, Queue.INTEREST_CONFERENCE) == ["Interest poster", "Interest oral"]
        assert _queue_titles(db, candidates, Queue.EXPLORE_JOURNAL) == ["Newer journal", "Older journal"]
        conferences = _queue_titles(db, candidates, Queue.EXPLORE_CONFERENCE)
        assert set(conferences[:2]) == {"Explore oral", "Explore untiered"}
        assert set(conferences[2:4]) == {"Explore spotlight", "Explore second spotlight"}
        assert conferences[4:] == ["Explore older oral", "Explore older spotlight"]
        assert len({candidate.paper_id for candidate in candidates}) == len(candidates) == 14
        assert select_candidates(other, settings, profile, list(reversed(same_scores)), TODAY) == candidates

        for queue in Queue:
            positions = [candidate.queue_pos for candidate in candidates if candidate.queue == queue]
            assert positions == list(range(1, len(positions) + 1))
        assert all(candidate.topic_scores == {"some_topic": candidate.gate_score} for candidate in candidates)
        assert all(candidate.gate_model_version == VERSION for candidate in candidates)
        db.set_status(candidates[0].paper_id, Status.REJECTED)
        assert candidates[0].paper_id not in {
            candidate.paper_id for candidate in select_candidates(db, settings, profile, scores, TODAY)
        }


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
        db.conn.execute("""
            INSERT INTO screenings (paper_id, run_date, path, queue, llm_model, profile_hash,
                                    output_json, quality, passed)
            VALUES (?, ?, 'explore', 'explore.journal', 'model', 'hash', '{}', 4, 1)
        """, (screened.paper_id, TODAY.isoformat()))
        scores = [seed, journal, screened] if scored else []

        candidates = select_candidates(db, settings, profile, scores, TODAY)

        assert all(candidate.queue == Queue.EXPLORE_JOURNAL for candidate in candidates)
        assert [candidate.paper_id for candidate in candidates] == (
            [journal.paper_id] if scored else [seed.paper_id, journal.paper_id]
        )
        assert candidates[-1].gate_score == (0.4 if scored else None)
        assert candidates[-1].topic_scores == ({"some_topic": 0.4} if scored else {})
        assert candidates[-1].gate_model_version == (VERSION if scored else None)


def test_aged_out_arxiv_is_eligible_again_when_promoted_to_conference():
    settings = load_settings()
    settings = replace(
        settings,
        embedding={**settings.embedding, "dimensions": 2},
    )
    profile = load_profile("tests/fixtures/profile_with_seeds.yaml", settings.gate)
    profile = replace(profile, paths={"interest": False, "explore": True}, topics=())
    model_name = settings.embedding["model"]
    with Database(":memory:") as db:
        old = _add(db, "Eventually a conference paper", Bucket.ARXIV, 8, 0.5)
        boundary = _add(db, "Boundary arXiv date", Bucket.ARXIV, 7, 0.5)
        journal = _add(db, "Old journal", Bucket.JOURNAL, 100, 0.5)
        for score in (old, boundary, journal):
            db.save_embedding(score.paper_id, model_name, np.array([1, 0]))
        db.save_embedding(old.paper_id, "previous-model", np.array([0, 1]))

        candidates = select_candidates(db, settings, profile, [], TODAY)
        assert [candidate.paper_id for candidate in candidates] == [journal.paper_id]
        assert db.get_paper(boundary.paper_id).status == Status.EMBEDDED
        assert db.get_paper(old.paper_id).status == Status.AGED_OUT
        published = _record(
            "Eventually a conference paper", Bucket.CONFERENCE, 8,
            year=2026, tier=DecisionType.ORAL,
        )
        assert db.upsert_paper(published) == old.paper_id
        assert db.get_paper(old.paper_id).status == Status.EMBEDDED
        candidates = select_candidates(db, settings, profile, [], TODAY)
        assert _queue_titles(db, candidates, Queue.EXPLORE_CONFERENCE) == ["Eventually a conference paper"]
