import re
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from paperglean.config import load_settings
from paperglean.membership import MembershipModels, _TopicModel
from paperglean.models import Bucket, DecisionType, Path, SourceRecord, Status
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


class _Added(int):
    @property
    def paper_id(self):
        return int(self)


def _add(db, title, bucket, age, score, *, year=None, tier=None):
    """An embedded paper whose vector a `_models()` topic scores at `score`."""
    paper_id = db.upsert_paper(_record(title, bucket, age, year=year, tier=tier))
    logit = float(np.log(score / (1 - score))) if 0 < score < 1 else (9.0 if score >= 1 else -9.0)
    db.save_embedding(paper_id, load_settings().embedding.space, np.array([logit, 0.0], dtype=np.float32))
    db.set_status(paper_id, Status.EMBEDDED)
    return _Added(paper_id)


def _settings(**changes):
    settings = load_settings()
    return replace(settings, embedding=replace(settings.embedding, dimensions=2), **changes)


def _models():
    return MembershipModels(
        model_version=VERSION, embedding_model=load_settings().embedding.space,
        topics={"t_icl": _TopicModel(np.array([1.0, 0.0]), 0.0)},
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


def test_explore_queues_apply_quota_ordering_and_deduplication():
    settings = _settings(try_factor=2)
    profile = replace(
        load_profile("tests/fixtures/profile_with_seeds.yaml", settings.gate),
        quotas={"interest": {"arxiv": 1, "jmlr": 1, "iclr": 1}, "explore": {"jmlr": 1, "iclr": 3}},
    )
    with Database(":memory:") as db, Database(":memory:") as other:
        _selection_fixture(db)
        _selection_fixture(other)
        candidates = select_candidates(db, settings, profile, TODAY, models=_models())

        # The Interest path picks no candidates: it reads its Members and selects from the Reserve.
        assert {candidate.path for candidate in candidates} == {Path.EXPLORE}
        assert _queue_titles(db, candidates, "explore.jmlr") == ["Newer journal", "Older journal"]
        conferences = _queue_titles(db, candidates, "explore.iclr")
        assert set(conferences[:3]) == {"Interest oral", "Explore oral", "Explore untiered"}
        assert set(conferences[3:5]) == {"Explore spotlight", "Explore second spotlight"}
        assert conferences[5:] == ["Explore older oral"]
        assert len({candidate.paper_id for candidate in candidates}) == len(candidates) == 8
        assert select_candidates(other, settings, profile, TODAY, models=_models()) == candidates
        for queue in ("explore.iclr", "explore.jmlr"):
            positions = [candidate.queue_pos for candidate in candidates if candidate.queue == queue]
            assert positions == list(range(1, len(positions) + 1))
        # Each candidate carries its topics' membership probabilities.
        assert all(candidate.topic_scores.keys() == {"t_icl"} for candidate in candidates)
        assert all(candidate.gate_score == candidate.topic_scores["t_icl"] for candidate in candidates)
        assert all(candidate.gate_model_version == VERSION for candidate in candidates)
        newer = candidates[[c.queue for c in candidates].index("explore.jmlr")]
        assert newer.gate_score == pytest.approx(0.1, abs=1e-3)
        # Members belong to the Interest path, and rejected papers are not eligible again.
        db.set_status(candidates[0].paper_id, Status.REJECTED)
        again = select_candidates(db, settings, profile, TODAY, members=frozenset({newer.paper_id}))
        assert not {candidates[0].paper_id, newer.paper_id} & {candidate.paper_id for candidate in again}


@pytest.mark.parametrize("scored", [False, True])
def test_explore_only_keeps_eligible_papers_and_optional_scores(scored):
    settings = _settings()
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
        candidates = select_candidates(db, settings, profile, TODAY, models=_models() if scored else None)

        assert all(candidate.queue == "explore.jmlr" and candidate.queue_topic is None for candidate in candidates)
        # A resolved seed is excluded only while its topic is in the profile.
        assert [candidate.paper_id for candidate in candidates] == (
            [journal.paper_id] if scored else [seed.paper_id, journal.paper_id]
        )
        assert candidates[-1].gate_score == (pytest.approx(0.4, abs=1e-3) if scored else None)
        assert candidates[-1].topic_scores == ({"t_icl": pytest.approx(0.4, abs=1e-3)} if scored else {})
        assert candidates[-1].gate_model_version == (VERSION if scored else None)


def test_aged_out_arxiv_is_eligible_again_when_promoted_to_conference():
    settings = _settings()
    profile = load_profile("tests/fixtures/profile_with_seeds.yaml", settings.gate)
    profile = replace(profile, paths={"interest": False, "explore": True}, topics=())
    with Database(":memory:") as db:
        expired = _add(db, "Eventually a conference paper", Bucket.ARXIV, 8, 0.5)
        boundary = _add(db, "Boundary arXiv date", Bucket.ARXIV, 7, 0.5)
        journal = _add(db, "Journal archive", Bucket.JOURNAL, 100, 0.5)
        db.save_embedding(expired.paper_id, "other-model", np.array([0, 1]))

        candidates = select_candidates(db, settings, profile, TODAY)
        assert [candidate.paper_id for candidate in candidates] == [journal.paper_id]
        assert db.get_paper(boundary.paper_id).status == Status.EMBEDDED
        assert db.get_paper(expired.paper_id).status == Status.AGED_OUT
        published = _record(
            "Eventually a conference paper", Bucket.CONFERENCE, 8,
            year=2026, tier=DecisionType.ORAL,
        )
        assert db.upsert_paper(published) == expired.paper_id
        assert db.get_paper(expired.paper_id).status == Status.EMBEDDED
        candidates = select_candidates(db, settings, profile, TODAY)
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
    settings = _settings(try_factor=1)
    profile = replace(
        load_profile("tests/fixtures/profile_with_seeds.yaml", settings.gate),
        paths={"interest": True, "explore": False},
        quotas={"interest": {"arxiv": 1, "jmlr": 1}, "explore": {}},
    )
    with Database(":memory:") as db:
        _selection_fixture(db)
        # An Interest round picks no candidates; an Explore round runs even when the profile's Explore path is off.
        assert select_candidates(db, settings, profile, TODAY, only=RoundQuota(Path.INTEREST, "jmlr", 2)) == []
        explore = select_candidates(db, settings, profile, TODAY, only=RoundQuota(Path.EXPLORE, "jmlr", 1))
        assert [(candidate.queue, candidate.path) for candidate in explore] == [("explore.jmlr", Path.EXPLORE)]
        assert _queue_titles(db, explore, "explore.jmlr") == ["Newer journal"]
