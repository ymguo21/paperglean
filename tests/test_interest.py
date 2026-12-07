"""The Interest attribute: its examples, the neutral state, the trained model, its storage and its wiring."""

import json
from datetime import date

import numpy as np
import pytest

from paperglean.attributes import ConstantInterest, RunContext, load_attributes
from paperglean.attributes.interest import (
    NEUTRAL,
    Outcome,
    ReaderInterest,
    card_outcome,
    examples,
    interest_status,
    load_model,
    save_model,
    train_interest,
)
from paperglean.config import ConfigError, load_settings
from paperglean.interest_settings import InterestSettings
from paperglean.models import Bucket, SourceRecord, Status
from paperglean.review import status_report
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


def test_examples_carry_the_weights_of_their_kind():
    weights = InterestSettings(enabled=True, min_examples=2, positive=2.0, weak_negative=0.25, negative=1.5)
    cards = [
        {"paper_id": 1, "topic": "t", "read": True, "interest": 5, "deep_marked": False},
        {"paper_id": 2, "topic": "t", "read": True, "interest": None, "deep_marked": False},
        {"paper_id": 3, "topic": "u", "read": True, "interest": 2, "deep_marked": False},
        {"paper_id": 4, "topic": "u", "read": True, "interest": 3, "deep_marked": False},
        {"paper_id": 5, "topic": "u", "read": False, "interest": None, "deep_marked": False},
    ]
    assert [(item.paper_id, item.outcome, item.weight, item.label) for item in examples(cards, weights)] == [
        (1, Outcome.POSITIVE, 2.0, 1), (2, Outcome.WEAK_NEGATIVE, 0.25, 0), (3, Outcome.NEGATIVE, 1.5, 0),
    ]


def test_too_few_examples_leave_interest_neutral(settings):
    with Database(":memory:") as db:
        pool = Pool(db, settings)
        unread = pool.background()
        for _ in range(4):
            pool.card(pool.direction(True), deep=True)
        for _ in range(3):  # one short of min_examples
            pool.card(pool.direction(False))
        pool.card(pool.direction(False), interest=3)
        model = train_interest(db, settings)
        assert model.neutral and model.report["state"] == "neutral"
        assert model.report["examples"] == {"positive": 4, "weak_negative": 3, "negative": 0, "without_vector": 0}
        assert "has 4 and 3" in model.report["reason"] and model.report["cv_auc"] is None
        assert set(model.scores(db, unread).values()) == {NEUTRAL}


def test_a_new_reader_without_cards_or_vectors_is_neutral(settings):
    with Database(":memory:") as db:
        model = train_interest(db, settings)
        assert model.neutral and model.report["topics"] == 0
        assert model.scores(db, [1, 2]) == {1: NEUTRAL, 2: NEUTRAL}


def test_trained_model_prefers_what_the_reader_engaged_with(settings):
    with Database(":memory:") as db:
        pool = Pool(db, settings)
        pool.background()
        pool.reading()
        model = train_interest(db, settings)
        assert model.report["state"] == "trained"
        assert model.report["examples"] == {"positive": 24, "weak_negative": 12, "negative": 12, "without_vector": 0}
        assert model.report["topics"] == 2 and model.report["cv_auc"] > 0.9
        assert model.report["cv_auc_within_topic"] > 0.9
        liked, disliked = pool.paper(pool.direction(True)), pool.paper(pool.direction(False))
        scores = model.scores(db, [liked, disliked])
        assert 0 < scores[disliked] < 0.5 < scores[liked] < 1


def test_unread_cards_ratings_of_three_and_explore_cards_teach_nothing(settings):
    with Database(":memory:") as db:
        pool = Pool(db, settings)
        pool.background()
        pool.reading()
        ignored = []
        for _ in range(5):
            ignored.append(pool.card(pool.direction(False), read=False))
            ignored.append(pool.card(pool.direction(False), interest=3))
            ignored.append(pool.card(pool.direction(False), interest=3, deep=True))
            ignored.append(pool.card(pool.direction(True), path="explore", deep=True))
        with_them = train_interest(db, settings)
        # Without those cards; their papers stay in the pool the projection is fitted on.
        for table in ("feedback", "screenings"):
            db.conn.execute(f"DELETE FROM {table} WHERE paper_id IN ({', '.join('?' * len(ignored))})", ignored)
        without = train_interest(db, settings)
        assert with_them.report["examples"] == without.report["examples"]
        np.testing.assert_array_equal(with_them.coefficients, without.coefficients)


def test_training_is_deterministic(settings):
    with Database(":memory:") as db:
        pool = Pool(db, settings)
        pool.background()
        pool.reading()
        first, second = train_interest(db, settings), train_interest(db, settings)
        np.testing.assert_array_equal(first.coefficients, second.coefficients)
        assert first.intercept == second.intercept and first.report["cv_auc"] == second.report["cv_auc"]


def test_weights_change_the_model(settings, isolated_home):
    with Database(":memory:") as db:
        pool = Pool(db, settings)
        pool.background()
        pool.reading()
        default = train_interest(db, settings)
        (isolated_home / "alice" / "settings.yaml").write_text(
            f"embedding: {{dimensions: {DIMENSIONS}}}\n"
            "interest: {min_examples: 4, weights: {weak_negative: 4.0}}\n"
        )
        heavier = train_interest(db, load_settings(credentials=False))
        assert heavier.report["weights"] == {"positive": 1.0, "weak_negative": 4.0, "negative": 1.0}
        # Read-only cards weigh more, so an average paper looks less likely to be engaged with.
        middle = pool.paper(pool.direction(True) * 0 + np.eye(DIMENSIONS)[2])
        assert heavier.scores(db, [middle])[middle] < default.scores(db, [middle])[middle]


def test_a_paper_without_a_vector_gets_the_neutral_value(settings):
    with Database(":memory:") as db:
        pool = Pool(db, settings)
        pool.background()
        pool.reading()
        pool.card(None, deep=True)  # a card whose paper has no vector is no example either
        model = train_interest(db, settings)
        assert model.report["examples"]["without_vector"] == 1
        bare, vectored = pool.paper(), pool.paper(pool.direction(True))
        scores = model.scores(db, [bare, vectored])
        assert scores[bare] == NEUTRAL and scores[vectored] != NEUTRAL


def test_membership_is_not_touched(settings, isolated_home):
    """The model reads no seeds, profile or screening topic, and answers alike for every topic."""
    with Database(":memory:") as db:
        pool = Pool(db, settings)
        pool.background()
        pool.reading()
        before = train_interest(db, settings)
        db.conn.execute("UPDATE screenings SET topic_id = 'elsewhere'")
        after = train_interest(db, settings)
        np.testing.assert_array_equal(after.coefficients, before.coefficients)
        module, papers = ReaderInterest(isolated_home / "interest.json"), pool.background(5)
        ctx = _context(db, settings)
        module.update(ctx)
        assert module.values(ctx, "t1", papers) == module.values(ctx, "t2", papers) == module.values(ctx, "x", papers)
        assert set(module.values(ctx, "t1", papers)) == set(papers)
        assert sorted(path.name for path in isolated_home.rglob("*") if path.is_file()) == [
            "interest.json", "settings.yaml",
        ]


def test_the_stored_model_and_its_report(settings, tmp_path):
    path = tmp_path / "data" / "interest.json"
    assert interest_status(path) is None and load_model(path, settings) is None
    with Database(":memory:") as db:
        pool = Pool(db, settings)
        pool.background()
        pool.reading()
        model = train_interest(db, settings, trained_at="2026-11-21T06:00:00Z")
        save_model(model, path)
        loaded = load_model(path, settings)
        papers = pool.background(5)
        assert loaded.scores(db, papers) == pytest.approx(model.scores(db, papers))
        report = interest_status(path)
        assert report["trained_at"] == "2026-11-21T06:00:00Z" and report["state"] == "trained"
        assert set(report) >= {"examples", "cv_auc", "cv_auc_within_topic", "min_examples", "weights"}
        stored = json.loads(path.read_text())
        stored["embedding_model"] = "another-space"
        path.write_text(json.dumps(stored))
        assert load_model(path, settings) is None


def test_the_attribute_trains_in_update_and_estimates_before_reading(settings, isolated_home):
    with Database(":memory:") as db:
        pool = Pool(db, settings)
        pool.background()
        pool.reading()
        ctx = _context(db, settings)
        attribute = load_attributes(settings).interest
        assert isinstance(attribute, ReaderInterest)
        unread = pool.background(4)
        assert set(attribute.values(ctx, "t1", unread).values()) == {NEUTRAL}  # nothing trained yet
        report = attribute.update(ctx)
        assert json.loads(json.dumps(report))["state"] == "trained"
        values = attribute.values(ctx, "t1", unread)
        assert len(set(values.values())) == 4 and all(0 < value < 1 for value in values.values())
        assert attribute.estimate(ctx, "t1", unread) == values
        # A later process reads the stored model.
        assert load_attributes(settings).interest.values(ctx, "t1", unread) == pytest.approx(values)
        assert (isolated_home / "alice" / "data" / "interest.json").exists()
        assert status_report(db, TODAY)["interest"]["examples"] == report["examples"]


def test_interest_settings(settings, isolated_home):
    assert settings.interest == InterestSettings(
        enabled=True, min_examples=4, positive=1.0, weak_negative=0.5, negative=1.0,
    )
    (isolated_home / "alice" / "settings.yaml").write_text("interest: {enabled: false}\n")
    assert isinstance(load_attributes(load_settings(credentials=False)).interest, ConstantInterest)
    for text, match in (
        ("interest: {min_examples: 1}", r"interest\.min_examples"),
        ("interest: {weights: {positive: 0}}", r"interest\.weights\.positive"),
        ("interest: {weights: {strong: 1}}", r"interest\.weights contains unknown parameters: strong"),
        ("interest: {enabled: 1}", r"interest\.enabled"),
    ):
        (isolated_home / "alice" / "settings.yaml").write_text(text + "\n")
        with pytest.raises(ConfigError, match=match):
            load_settings(credentials=False)
