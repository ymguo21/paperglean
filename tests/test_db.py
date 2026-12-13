import json
import sqlite3
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from paperglean.cards import assign_card_numbers
from paperglean.models import Bucket, DecisionType, SourceRecord, Status
from paperglean.store.db import (
    Database,
    InvalidStatusTransition,
    decode_vector,
    encode_vector,
    normalize_title,
)


@pytest.fixture
def db():
    with Database(":memory:") as database:
        yield database


@pytest.fixture
def preprint():
    return SourceRecord(
        source="arxiv",
        source_id="2611.99999",
        title="Ｆake Paper: Learning!",
        abstract="A test abstract.",
        authors=("Test Author",),
        paper_date=date(2026, 11, 1),
        bucket=Bucket.ARXIV,
        url="https://example.test/preprint",
        pdf_url="https://example.test/paper.pdf",
        arxiv_id="2611.99999",
        venue="arXiv",
    )


@pytest.fixture
def conference(preprint):
    return replace(
        preprint,
        source="openreview",
        source_id="fake-forum",
        title=r"\textbf{Fake paper} — $x = y$ Learning",
        paper_date=date(2026, 11, 21),
        bucket=Bucket.CONFERENCE,
        url="https://example.test/conference",
        pdf_url=None,
        arxiv_id=None,
        openreview_id="fake-forum",
        venue="ICLR 2026",
        venue_year=2026,
        decision_raw="ICLR 2026 Oral",
        decision_type=DecisionType.ORAL,
        rating_mean=8.0,
        raw={"reviews": [{"rating": 8}]},
    )


def test_normalize_title():
    assert normalize_title(r"Ｆoo—\textbf{Café} $$x + 1$$ $y$ 東京 ₂") == "foocafé東京2"


def test_status_machine(db, preprint):
    paper_id = db.upsert_paper(preprint)
    with pytest.raises(InvalidStatusTransition, match="ingested -> carded"):
        db.set_status(paper_id, Status.CARDED)
    db.set_status(paper_id, Status.EMBEDDED)
    db.set_status(paper_id, Status.CARDED)
    db.set_status(paper_id, Status.CARDED)
    with pytest.raises(InvalidStatusTransition, match="carded -> embedded"):
        db.set_status(paper_id, Status.EMBEDDED)
    assert db.get_paper(paper_id).status == Status.CARDED


def test_nested_transaction_rolls_back_status(db, preprint):
    paper_id = db.upsert_paper(preprint)
    with pytest.raises(RuntimeError):
        with db.transaction():
            db.set_status(paper_id, Status.EMBEDDED)
            raise RuntimeError("interrupted stage")
    assert db.get_paper(paper_id).status == Status.INGESTED


def test_dedup_promotion_and_source_metadata(db, preprint, conference):
    paper_id = db.upsert_paper(preprint)
    db.set_status(paper_id, Status.EMBEDDED)
    db.set_status(paper_id, Status.AGED_OUT, "window")
    with pytest.raises(InvalidStatusTransition):
        db.set_status(paper_id, Status.EMBEDDED)

    assert db.upsert_paper(conference) == paper_id
    assert db.upsert_paper(preprint) == paper_id
    paper = db.find_paper_by_title("Fake Paper Learning")
    assert paper.id == paper_id
    assert paper.bucket == Bucket.CONFERENCE
    assert paper.status == Status.EMBEDDED
    assert paper.decision_type == DecisionType.ORAL
    assert paper.rating_mean == 8.0
    assert paper.url == conference.url
    assert paper.arxiv_id == preprint.arxiv_id
    assert paper.pdf_url == preprint.pdf_url

    assert paper.status_detail == "new journal or conference source"


def test_tables_and_wal(tmp_path):
    with Database(tmp_path / "test.sqlite3") as db:
        assert {row[0] for row in db.conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")} == {
            "papers", "embeddings", "extractions", "screenings", "feedback", "runs",
            "research_map", "clusters", "paper_clusters", "reserve", "deep_read_scores",
            "quality_calibration",
            "diversity_labels", "diversity_papers", "diversity_checks", "topic_activations",
        }
        assert db.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert db.conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000


def test_opening_an_older_database_adds_the_selection_column(tmp_path):
    path = tmp_path / "old.sqlite3"
    with Database(path) as db:
        # A database from before versioning has neither column; later steps add the topic a Card was moved to.
        db.conn.execute("ALTER TABLE screenings DROP COLUMN selection_json")
        db.conn.execute("ALTER TABLE screenings DROP COLUMN relabeled_topic")
        for index in ("papers_doi", "papers_preprint_doi", "papers_pmid", "papers_openreview_id"):
            db.conn.execute(f"DROP INDEX {index}")  # and version 8 the paper identifiers
        for column in ("pmid", "pmcid", "preprint_doi"):
            db.conn.execute(f"ALTER TABLE papers DROP COLUMN {column}")
        db.conn.execute("PRAGMA user_version = 0")
    with Database(path) as db, Database(path) as again:
        columns = [row["name"] for row in again.conn.execute("PRAGMA table_info(screenings)")]
        assert columns.count("selection_json") == 1
        assert db.conn.execute("SELECT selection_json FROM screenings").fetchall() == []


@pytest.mark.parametrize(("passed", "card_no", "allowed"), [
    (0, None, True), (1, None, True), (1, 1, True), (0, 1, False), (1, 0, False),
])
def test_only_passed_screenings_can_have_a_card_number(db, preprint, passed, card_no, allowed):
    paper_id = db.upsert_paper(preprint)

    def insert():
        db.conn.execute(
            """
            INSERT INTO screenings (paper_id, run_date, path, queue, queue_topic, llm_model, profile_hash,
                                    output_json, quality, passed, card_no)
            VALUES (?, '2026-11-23', 'interest', 'interest.arxiv', 't_icl', 'm', 'h', '{}', 3, ?, ?)
            """, (paper_id, passed, card_no),
        )

    if allowed:
        insert()
    else:
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            insert()


def test_card_numbers_follow_path_quality_venue_and_queue_position(db, preprint):
    day = date(2026, 11, 23)
    for paper_id, path, queue, position, quality in (
        (1, "explore", "explore.jmlr", 1, 5),
        (2, "interest", "interest.jmlr", 1, 4),
        (3, "interest", "interest.iclr", 2, 4),
        (4, "interest", "interest.arxiv", 1, 3),
        (5, "interest", "interest.iclr", 1, 4),
        (6, "interest", "interest.arxiv", 1, 4),
        (7, "explore", "explore.iclr", 1, 3),
        (8, "interest", "interest.iclr", 2, 4),
    ):
        db.upsert_paper(replace(preprint, arxiv_id=None, title=f"Paper {paper_id}", source_id=str(paper_id)))
        db.set_status(paper_id, Status.EMBEDDED)
        db.conn.execute("""
            INSERT INTO screenings (paper_id, run_date, path, queue, queue_topic, queue_pos,
                                    llm_model, profile_hash, output_json, quality, passed)
            VALUES (?, ?, ?, ?, ?, ?, 'm', 'h', '{}', ?, 1)
        """, (paper_id, day.isoformat(), path, queue, "t_icl" if path == "interest" else None, position, quality))

    assign_card_numbers(db, day)

    assert [row[0] for row in db.conn.execute("SELECT paper_id FROM screenings ORDER BY card_no")] == [
        6, 5, 3, 8, 2, 4, 7, 1,
    ]


def test_new_sources_keep_rejected_papers_out_of_pool(db, preprint, conference):
    paper_id = db.upsert_paper(preprint)
    db.set_status(paper_id, Status.EMBEDDED)
    db.set_status(paper_id, Status.REJECTED, "low_quality")
    assert db.upsert_paper(conference) == paper_id
    assert db.get_paper(paper_id).status == Status.REJECTED
    assert list(db.iter_papers(status=Status.EMBEDDED)) == []


def test_vector_round_trip_and_model_isolation(db, preprint):
    paper_id = db.upsert_paper(preprint)
    vector = np.array([0.125, -0.625, 0.25], dtype=np.float32)
    blob = encode_vector(vector)
    assert len(blob) == 6
    assert decode_vector(blob, 3).dtype == np.float32
    np.testing.assert_array_equal(decode_vector(blob, 3), vector)
    with pytest.raises(ValueError, match="dimension"):
        decode_vector(blob, 4)

    db.save_embedding(paper_id, "model-a", vector)
    db.save_embedding(paper_id, "model-b", -vector)
    assert db.get_embedding(paper_id, "unknown-model") is None
    np.testing.assert_array_equal(db.get_embedding(paper_id, "model-a"), vector)
    np.testing.assert_array_equal(db.get_embedding(paper_id, "model-b"), -vector)


def test_runs_track_successful_backfill(db):
    job = "collect:iclr-2026"
    failed = db.start_run(job)
    db.finish_run(failed, error="mock error")
    assert db.last_successful_run(job) is None
    succeeded = db.start_run(job)
    db.finish_run(succeeded, stats={"papers": 5})
    row = db.last_successful_run(job)
    assert row["id"] == succeeded
    assert json.loads(row["stats_json"]) == {"papers": 5}
