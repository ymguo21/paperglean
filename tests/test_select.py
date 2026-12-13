import re
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from paperglean.attributes import RunContext
from paperglean.config import load_settings
from paperglean.membership import profile_seed_ids
from paperglean.models import Bucket, DecisionType, Path, SourceRecord, Status
from paperglean.pipeline.selection import SelectionDiversity, paper_scores
from paperglean.profile import InterestQuota, load_profile
from paperglean.read import InterestQueue, age_out_feed_papers, interest_queues
from paperglean.read import screened_venue
from paperglean.select import (
    RoundQuota, explore_candidates, explore_venue_ids, explore_venues, profile_venues, quota_queues, round_quota,
)
from paperglean.store.db import Database

TODAY = date(2026, 11, 21)


def _record(title, bucket, age, *, year=None, tier=None):
    venues = {Bucket.JOURNAL: "JMLR", Bucket.CONFERENCE: "ICLR"}
    return SourceRecord(
        title=title, abstract="Abstract", authors=(), paper_date=TODAY - timedelta(days=age),
        bucket=bucket, source=bucket.value, source_id=title, url="https://example.org/paper",
        venue=venues.get(bucket), venue_year=year, decision_type=tier,
    )


def _add(db, settings, title, bucket, age, *, year=None, tier=None):
    paper_id = db.upsert_paper(_record(title, bucket, age, year=year, tier=tier))
    db.save_embedding(paper_id, settings.embedding.space, np.array([1.0, 0.0], dtype=np.float32))
    db.set_status(paper_id, Status.EMBEDDED)
    return paper_id


def test_explore_eligibility_excludes_members_seeds_and_screenings():
    settings = load_settings()
    profile = load_profile("tests/fixtures/gate/profile.yaml", settings.gate)
    with Database(":memory:") as db:
        _add(db, settings, "Beta seed 1", Bucket.JOURNAL, 0)
        screened = _add(db, settings, "Screened journal", Bucket.JOURNAL, 4)
        member = _add(db, settings, "Member oral", Bucket.CONFERENCE, 4, tier=DecisionType.ORAL)
        journal = _add(db, settings, "Eligible journal", Bucket.JOURNAL, 30)
        oral = _add(db, settings, "Older oral", Bucket.CONFERENCE, 300, tier=DecisionType.ORAL)
        spotlight = _add(db, settings, "Spotlight", Bucket.CONFERENCE, 30, tier=DecisionType.SPOTLIGHT)
        _add(db, settings, "Untiered", Bucket.CONFERENCE, 30, tier=DecisionType.UNTIERED)
        _add(db, settings, "Poster", Bucket.CONFERENCE, 1, tier=DecisionType.POSTER)
        _add(db, settings, "Preprint", Bucket.ARXIV, 0)
        db.upsert_paper(_record("Ingested journal", Bucket.JOURNAL, 3))
        db.conn.execute("""
            INSERT INTO screenings (paper_id, run_date, path, queue, queue_topic, llm_model, profile_hash,
                                    output_json, quality, passed)
            VALUES (?, ?, 'explore', 'explore.jmlr', NULL, 'model', 'hash', '{}', 4, 1)
        """, (screened, TODAY.isoformat()))

        excluded = {member} | profile_seed_ids(db, profile)
        # The edition stacks untiered and poster [0, 0.4], spotlight [0.4, 0.6] and the orals [0.6, 1].
        pools = explore_candidates(db, {"iclr", "jmlr"}, excluded=excluded, min_percentile=0.5)
        assert pools == {"jmlr": [journal], "iclr": [oral, spotlight]}
        assert explore_candidates(db, {"iclr", "jmlr"}, excluded=excluded, min_percentile=0.9) == {"jmlr": [journal]}


def test_explore_eligibility_admits_every_paper_of_an_edition_without_signal():
    settings = load_settings()
    with Database(":memory:") as db:
        papers = [
            _add(db, settings, f"Untiered {index}", Bucket.CONFERENCE, 30, year=2026, tier=DecisionType.UNTIERED)
            for index in range(3)
        ]
        rated = _add(db, settings, "Rated poster", Bucket.CONFERENCE, 30, year=2025, tier=DecisionType.POSTER)
        other = _add(db, settings, "Other poster", Bucket.CONFERENCE, 30, year=2025, tier=DecisionType.POSTER)
        db.conn.execute("UPDATE papers SET rating_mean = 6 WHERE id = ?", (rated,))
        db.conn.execute("UPDATE papers SET rating_mean = 4 WHERE id = ?", (other,))
        # The 2026 edition has neither bands nor ratings; in 2025 the ratings rank the two posters at 0.25 and 0.75.
        assert explore_candidates(db, {"iclr"}, excluded=set(), min_percentile=0.7) == {"iclr": [*papers, rated]}


def test_aged_out_arxiv_is_eligible_again_when_promoted_to_conference():
    settings = load_settings()
    with Database(":memory:") as db:
        expired = _add(db, settings, "Eventually a conference paper", Bucket.ARXIV, 8)
        boundary = _add(db, settings, "Boundary arXiv date", Bucket.ARXIV, 7)
        age_out_feed_papers(db, settings, TODAY, skip=set())
        assert db.get_paper(boundary).status == Status.EMBEDDED
        assert db.get_paper(expired).status == Status.AGED_OUT
        published = _record("Eventually a conference paper", Bucket.CONFERENCE, 8,
                            year=2026, tier=DecisionType.ORAL)
        assert db.upsert_paper(published) == expired
        assert db.get_paper(expired).status == Status.EMBEDDED
        assert explore_candidates(db, {"iclr"}, excluded=set(), min_percentile=0.9) == {"iclr": [expired]}


def test_paper_scores_include_read_members_and_posters_in_their_universes():
    settings = load_settings(credentials=False)
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))
    profile = load_profile("tests/fixtures/profile_with_seeds.yaml", settings.gate)
    profile = replace(profile, quotas={"explore": {"iclr": 1}})
    with Database(":memory:") as db:
        member = _add(db, settings, "Member", Bucket.JOURNAL, 1)
        poster = _add(db, settings, "Poster", Bucket.CONFERENCE, 8, tier=DecisionType.POSTER)
        earlier_card = _add(db, settings, "Earlier oral", Bucket.CONFERENCE, 8, tier=DecisionType.ORAL)
        boundary_card = _add(db, settings, "Boundary oral", Bucket.CONFERENCE, 35, tier=DecisionType.ORAL)
        for paper_id, age in ((earlier_card, 13), (boundary_card, 14), (member, -1)):
            db.insert_screening(
                paper_id=paper_id, run_date=TODAY - timedelta(days=age), path="explore", queue="explore.iclr",
                queue_topic=None, queue_pos=1, gate_score=None, gate_topic_id=None, llm_model="m", profile_hash="h",
                output={}, quality=4, score_capped=False, topic_id=None, suggested_topic=None, passed=True,
                reject_reason=None, tokens_in=0, tokens_cached=0, tokens_out=0, selection=None,
            )
        topic = profile.active_topics[0].id
        ctx = RunContext(db, settings, profile, TODAY, {topic: {member: 0.9}})
        geometry = SelectionDiversity(ctx)
        assert len(geometry.universe(topic).coverage.universe) == 1
        assert len(geometry.universe(None).coverage.universe) == 3
        assert geometry.initial == [earlier_card]
        scores = paper_scores(ctx, [member, poster])
        assert scores[member].interest.prior == 0.5
        assert scores[poster].interest.prior == pytest.approx(1 / 3)
        # The poster's base band is the edition's bottom third, two orals above it, and it takes its midpoint.
        assert scores[poster].pre_quality == pytest.approx(1 / 6)
        assert scores[member].diversity.nearest == scores[poster].diversity.nearest == earlier_card


def test_round_quota_reads_one_queue_and_rejects_the_rest():
    settings = load_settings()
    profile = load_profile("tests/fixtures/profile_with_seeds.yaml", settings.gate)
    topic = profile.active_topics[0].id
    assert round_quota("interest.jmlr=3", topic, profile) == RoundQuota(Path.INTEREST, "jmlr", 3, topic)
    assert round_quota("interest.icml+colt=5", topic, profile) == RoundQuota(Path.INTEREST, "icml+colt", 5, topic)
    assert round_quota("interest.arxiv=2", None, profile) == RoundQuota(Path.INTEREST, "arxiv", 2)
    assert round_quota("explore.iclr=2", None, profile) == RoundQuota(Path.EXPLORE, "iclr", 2)
    for value, topic_id, message in [
        ("jmlr=3", None, "interest.<venue>[+<venue>...]=N"),
        ("interest.jmlr=0", None, "N >= 1"),
        ("interest.published=1", None, "interest.published is replaced"),
        ("interest.nowhere=1", None, "Unknown venue or feed"),
        ("interest.jmlr+jmlr=1", None, "lists a venue twice"),
        ("interest.arxiv+icml=1", None, "daily feed"),
        ("interest.arxiv+biorxiv=1", None, "daily feed"),
        ("explore.nowhere=1", None, "Unknown venue"),
        ("explore.arxiv=1", None, "daily feed"),
        ("explore.jmlr=1", topic, "only to an interest quota"),
        ("interest.jmlr=1", "t_missing", "not an active topic"),
    ]:
        with pytest.raises(ValueError, match=re.escape(message)):
            round_quota(value, topic_id, profile)


def test_interest_queues_and_extra_rounds_support_venue_sets():
    settings = load_settings()
    profile = load_profile("tests/fixtures/profile_with_seeds.yaml", settings.gate)
    topic = profile.active_topics[0]
    grouped = replace(topic, id="t_grouped", interest=InterestQuota(counts={"jmlr": 3, "icml+colt": 5}))
    arxiv_only = replace(topic, id="t_arxiv", interest=InterestQuota(counts={"arxiv": 2}))
    profile = replace(profile, topics=(topic, grouped, arxiv_only))
    extra_set = round_quota("interest.icml+colt=2", None, profile)
    assert list(quota_queues(profile, extra_set)) == [
        (Path.INTEREST, "icml+colt", "interest.icml+colt", {"t_icl": 2, "t_grouped": 2, "t_arxiv": 2}),
    ]
    assert interest_queues(profile, "t_arxiv", extra_set) == {"icml+colt": InterestQueue(2, frozenset({"icml", "colt"}))}
    one_topic = round_quota("interest.jmlr=1", "t_grouped", profile)
    assert interest_queues(profile, "t_grouped", one_topic) == {"jmlr": InterestQueue(1, frozenset({"jmlr"}))}
    assert interest_queues(profile, "t_arxiv", one_topic) == {}
    # The profile's own queues follow profile order across active topics.
    assert list(quota_queues(profile))[:4] == [
        (Path.INTEREST, "arxiv", "interest.arxiv", {"t_icl": 3, "t_arxiv": 2}),
        (Path.INTEREST, "iclr+neurips+jmlr", "interest.iclr+neurips+jmlr", {"t_icl": 3}),
        (Path.INTEREST, "jmlr", "interest.jmlr", {"t_grouped": 3}),
        (Path.INTEREST, "icml+colt", "interest.icml+colt", {"t_grouped": 5}),
    ]
    assert interest_queues(profile, "t_grouped") == {
        "jmlr": InterestQueue(3, frozenset({"jmlr"})),
        "icml+colt": InterestQueue(5, frozenset({"icml", "colt"})),
    }
    assert profile_venues(profile) == {"iclr", "neurips", "jmlr", "icml", "colt"}


def test_explore_venues_respect_profile_order_and_override():
    settings = load_settings()
    profile = load_profile("tests/fixtures/profile_with_seeds.yaml", settings.gate)
    profile = replace(profile, paths={"interest": False, "explore": True}, quotas={"explore": {"jmlr": 1, "iclr": 3}})
    assert list(explore_venues(profile)) == ["jmlr", "iclr"]
    assert explore_venues(profile, RoundQuota(Path.INTEREST, "jmlr", 2)) == {}
    assert explore_venues(profile, RoundQuota(Path.EXPLORE, "neurips", 2)) == {"neurips": 2}


def test_an_extra_round_may_fill_an_explore_set_and_its_papers_keep_their_own_venue():
    settings = load_settings()
    profile = load_profile("tests/fixtures/profile_with_seeds.yaml", settings.gate)
    assert round_quota("explore.jmlr+icml=4", None, profile) == RoundQuota(Path.EXPLORE, "jmlr+icml", 4)
    assert explore_venue_ids(profile, RoundQuota(Path.EXPLORE, "jmlr+icml", 4)) == ["jmlr", "icml"]
    for value, message in (("explore.jmlr+jmlr=1", "lists a venue twice"), ("explore.jmlr+arxiv=1", "daily feed"),
                           ("explore.jmlr+nope=1", "Unknown venue")):
        with pytest.raises(ValueError, match=message):
            round_quota(value, None, profile)
    assert screened_venue("explore.jmlr+icml", "conference", "ICML") == "icml"
    assert screened_venue("explore.jmlr", "conference", "ICML") == "jmlr"
    assert screened_venue("interest.icml+colt", "conference", "COLT") == "colt"
    assert screened_venue("interest.jmlr", "journal", "JMLR") == "jmlr"
    assert screened_venue("interest.published", "conference", "ICLR") == "iclr"
