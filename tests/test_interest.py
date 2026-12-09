"""The Interest attribute: feedback, nearest Cards, priors and the validation report."""

import json
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from paperglean.attributes import RunContext, load_attributes
from paperglean.attributes.interest import (
    Example, InterestEvidence, InterestModel, Outcome, ReaderInterest, card_outcome, interest_status,
)
from paperglean.config import load_settings
from paperglean.models import Bucket, Path, SourceRecord, Status
from paperglean.store.db import Database, utc_now

TODAY = date(2026, 11, 21)
DIMENSIONS = 8


@pytest.fixture
def settings(isolated_home):
    (isolated_home / "alice" / "settings.yaml").write_text(
        f"embedding: {{dimensions: {DIMENSIONS}}}\ninterest: {{min_examples: 4}}\n"
    )
    return load_settings(credentials=False)


class Pool:
    """A database with synthetic unit vectors and Interest-path cards."""

    def __init__(self, db, settings):
        self.db, self.settings, self.count = db, settings, 0
        self.rng = np.random.default_rng(0)

    def paper(self, vector=None):
        self.count += 1
        paper_id = self.db.upsert_paper(SourceRecord(
            title=f"Paper {self.count}", abstract="Abstract", authors=(), paper_date=TODAY, bucket=Bucket.ARXIV,
            source="fixture", source_id=str(self.count), url=f"https://example.test/{self.count}",
        ))
        if vector is not None:
            vector = np.asarray(vector, dtype=np.float32)
            self.db.save_embedding(paper_id, self.settings.embedding.space, vector / np.linalg.norm(vector))
            self.db.set_status(paper_id, Status.EMBEDDED)
        return paper_id

    def direction(self, engaged, topic_offset=0.0, noise=0.3):
        vector = self.rng.normal(0, noise, DIMENSIONS)
        vector[0] += 1.0 if engaged else -1.0
        vector[1] += topic_offset
        vector[2] += 2.0  # keep vectors away from the origin, so normalising keeps the directions
        return vector

    def card(self, vector, *, topic="t1", read=True, interest=None, deep=False, path="interest", screened_as=None):
        paper_id = self.paper(vector)
        card_no = self.db.conn.execute("SELECT COUNT(*) + 1 FROM screenings").fetchone()[0]
        self.db.conn.execute(
            """
            INSERT INTO screenings (paper_id, run_date, path, queue, queue_topic, llm_model, profile_hash,
                                    output_json, quality, topic_id, passed, card_no)
            VALUES (?, ?, ?, ?, ?, 'model', 'hash', '{}', 4, ?, 1, ?)
            """,
            (paper_id, TODAY.isoformat(), path, f"{path}.arxiv", topic if path == "interest" else None,
             screened_as or topic, card_no),
        )
        if read or interest is not None or deep:
            self.db.conn.execute(
                "INSERT INTO feedback (paper_id, interest, read, deep_marked_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (paper_id, interest, int(read), utc_now() if deep else None, utc_now()),
            )
        return paper_id

    def background(self, count=40):
        return [self.paper(self.rng.normal(0, 1, DIMENSIONS)) for _ in range(count)]

    def reading(self, per_kind=6, topics=("t1", "t2")):
        """Engaged cards lie towards +e0, the others towards -e0, in every topic."""
        for topic in topics:
            for _ in range(per_kind):
                self.card(self.direction(True), topic=topic, deep=True)
                self.card(self.direction(True), topic=topic, interest=5)
                self.card(self.direction(False), topic=topic)
                self.card(self.direction(False), topic=topic, interest=1)


def _context(db, settings):
    return RunContext(db=db, settings=settings, profile=None, run_date=TODAY)


@pytest.mark.parametrize(("read", "interest", "deep", "outcome"), [
    (True, 5, False, Outcome.POSITIVE),
    (True, 4, False, Outcome.POSITIVE),
    (False, 4, False, Outcome.POSITIVE),
    (True, None, True, Outcome.POSITIVE),
    (False, None, True, Outcome.POSITIVE),
    (True, None, False, Outcome.WEAK_NEGATIVE),
    (True, 2, False, Outcome.NEGATIVE),
    (True, 1, True, Outcome.NEGATIVE),  # an explicit rating wins over a deep mark
    (True, 3, False, None),
    (True, 3, True, None),
    (False, None, False, None),
])
def test_card_outcomes(read, interest, deep, outcome):
    assert card_outcome(read=read, interest=interest, deep_marked=deep) == outcome


def test_topic_interest_uses_the_ten_most_similar_cards_from_either_path():
    pos = [Example(i, Path.EXPLORE, "far", Outcome.POSITIVE, 1.0) for i in range(9)]
    neg = Example(9, Path.INTEREST, "topic", Outcome.WEAK_NEGATIVE, 0.5)
    eleventh = Example(10, Path.INTEREST, "topic", Outcome.NEGATIVE, 1.0)
    evidence = InterestEvidence([*pos, neg, eleventh])
    score, = evidence.predict(np.array([[0.8] * 9 + [0.7, 0.6]]), Path.INTEREST, "topic")
    assert score.prior == pytest.approx(1 / 3.5)
    assert score.evidence_weight == pytest.approx(9 * 0.8**2 + 0.5 * 0.7**2)
    assert score.value == pytest.approx((2 * score.prior + 9 * 0.8**2) / (2 + score.evidence_weight))


def test_explore_uses_two_priors_and_caps_interest_evidence():
    pos = [Example(i, Path.INTEREST, "topic", Outcome.POSITIVE, 1.0) for i in range(11)]
    cards = [
        Example(11, Path.EXPLORE, "near", Outcome.POSITIVE, 1.0),
        Example(12, Path.EXPLORE, "near", Outcome.WEAK_NEGATIVE, 0.5),
        Example(13, Path.EXPLORE, "far", Outcome.NEGATIVE, 1.0),
    ]
    evidence = InterestEvidence([*pos, *cards])
    similarities = np.array([[1.0] * 11 + [0.5, 0.5, -0.9]])
    near, = evidence.predict(similarities, Path.EXPLORE, "near")
    far, = evidence.predict(similarities, Path.EXPLORE, "far")
    assert near.prior == pytest.approx(3 / 5.5)
    assert far.prior == pytest.approx(1 / 4)
    assert near.evidence_weight == far.evidence_weight == pytest.approx(4 + 0.25 + 0.125)
    assert near.value == pytest.approx((2 * near.prior + 4 + 0.25) / (2 + near.evidence_weight))
    assert far.value == pytest.approx((2 * far.prior + 4 + 0.25) / (2 + far.evidence_weight))
    no_sim, = evidence.predict(np.zeros_like(similarities), Path.EXPLORE, "far")
    assert (no_sim.value, no_sim.evidence_weight) == (no_sim.prior, 0)


def test_validation_is_per_path_and_requires_enough_examples(settings):
    with Database(":memory:") as db:
        pool = Pool(db, settings)
        pool.background()
        pool.reading()
        for engaged in (False, True):
            for _ in range(3):
                pool.card(pool.direction(engaged), path="explore", interest=5 if engaged else 1)
        ctx = _context(db, settings)
        model = InterestModel.from_context(ctx)
        report = model.report(ctx)
        assert report == model.report(ctx)
        assert report["cv_auc_within_topic"] > 0.65
        assert report["explore_cv_auc"] is not None
        assert {topic: entry["ranked"] for topic, entry in report["by_topic"].items()} == {"t1": True, "t2": True}
        assert report["by_topic"]["t1"]["examples"] == {"positive": 12, "weak_negative": 6, "negative": 6}
        assert report["explore_validated"] is False
        assert report["explore_examples"]["negative"] == 3
        assert report["examples"]["weak_negative"] == 12
        disabled = replace(settings, interest=replace(settings.interest, enabled=False))
        assert {entry["reason"] for entry in model.report(_context(db, disabled))["by_topic"].values()} == {
            "is not ranked while interest.enabled is false",
        }
        strict = replace(settings, select=replace(settings.select, min_interest_auc=1.0))
        below = model.report(_context(db, strict))
        assert all(entry["ranked"] is (entry["cv_auc"] == 1.0) for entry in below["by_topic"].values())


def test_each_topic_is_validated_on_the_cards_its_slots_picked(settings, tmp_path):
    with Database(":memory:") as db:
        pool = Pool(db, settings)
        pool.background()
        pool.reading(topics=("t1",))
        # t2's ratings run against what every other Card teaches, so Interest from similar Cards ranks them poorly.
        for _ in range(6):
            pool.card(pool.direction(False), topic="t2", deep=True)
            pool.card(pool.direction(False), topic="t2", interest=5)
            pool.card(pool.direction(True), topic="t2")
            pool.card(pool.direction(True), topic="t2", interest=1)
        # t3 has too few Cards of either kind.
        pool.card(pool.direction(True), topic="t3", interest=5)
        pool.card(pool.direction(False), topic="t3")
        ctx = _context(db, settings)
        need = settings.interest.min_examples
        reader = ReaderInterest(tmp_path / "interest.json")
        by_topic = reader.update(ctx)["by_topic"]
        assert by_topic["t1"]["ranked"] is True and by_topic["t1"]["cv_auc"] >= 0.65
        assert by_topic["t2"]["ranked"] is False and by_topic["t2"]["cv_auc"] < 0.65
        assert by_topic["t2"]["reason"] == (
            f"has a validation AUC of {by_topic['t2']['cv_auc']:.3f}, under select.min_interest_auc 0.65"
        )
        assert by_topic["t3"] == {
            "examples": {"positive": 1, "weak_negative": 1, "negative": 0}, "cv_auc": None, "ranked": False,
            "reason": f"needs {need} engaged and {need} not-engaged cards (has 1 and 1)",
        }
        assert reader.ranked_topics(ctx) == {"t1"}
        # Only the run that validated may use the result.
        assert reader.ranked_topics(_context(db, settings)) == frozenset()
        assert interest_status(tmp_path / "interest.json")["by_topic"]["t1"]["ranked"] is True


def test_scores_and_report_use_feedback_and_old_stored_models_are_ignored(settings, tmp_path):
    path = tmp_path / "interest.json"
    path.write_text(json.dumps({"version": 1, "report": {"cv_auc": 1.0}}))
    assert interest_status(path) is None
    with Database(":memory:") as db:
        pool = Pool(db, settings)
        likes = pool.card(np.eye(DIMENSIONS)[0], topic="t1", deep=True)
        misses = pool.card(-np.eye(DIMENSIONS)[0], path="explore")
        neither = pool.card(np.eye(DIMENSIONS)[1], topic="t1", interest=3)
        unembedded = pool.paper()
        ctx = _context(db, settings)
        reader = ReaderInterest(path)
        report = reader.update(ctx)
        assert report["state"] == "prior" and report["explore_state"] == "prior"
        assert report["examples"]["positive"] == report["explore_examples"]["weak_negative"] == 1
        assert sum(report["examples"].values()) == 1
        scores = reader.scores(ctx, "t1", [likes, misses, neither, unembedded])
        assert scores[likes].value > scores[misses].value
        assert scores[unembedded].value == scores[unembedded].prior == pytest.approx(2 / 3)
        assert scores[unembedded].evidence_weight == 0
        assert reader.ranked_topics(ctx) == frozenset() and reader.explore_auc(ctx) is None
        assert "trained_at" not in report
        assert interest_status(path)["cv_auc_within_topic"] is None
        assert isinstance(load_attributes(settings).interest, ReaderInterest)
