"""The query layer: how the store's mixins compose and what the newer query methods return."""

import sqlite3
from datetime import date

import numpy as np
import pytest

from paperglean.models import Bucket, SourceRecord, Status
from paperglean.store.base import StoreBase
from paperglean.store.db import Database
from paperglean.store.records import Feedback, ResearchMap


@pytest.fixture
def db():
    with Database(":memory:") as database:
        yield database


def _paper(db: Database, number: int) -> int:
    return db.upsert_paper(SourceRecord(
        source="arxiv", source_id=f"2611.{number:05d}", title=f"Paper {number}", abstract="A.", authors=("A",),
        paper_date=date(2026, 11, 1), bucket=Bucket.FEED, url=f"https://example.test/{number}",
    ))


def _card(db: Database, paper_id: int, card_no: int, run_date: str = "2026-11-21") -> None:
    db.conn.execute(
        """
        INSERT INTO screenings (paper_id, run_date, path, queue, llm_model, profile_hash, output_json,
                                quality, passed, card_no)
        VALUES (?, ?, 'interest', 'interest.arxiv', 'llm', 'h', '{}', 4, 1, ?)
        """, (paper_id, run_date, card_no),
    )


def test_query_mixins_do_not_shadow_each_other():
    owners = {}
    for mixin in Database.__mro__[1:]:
        if issubclass(mixin, StoreBase) and mixin is not StoreBase:
            for name in vars(mixin):
                if not name.startswith("__"):
                    assert name not in owners, f"{mixin.__name__}.{name} shadows {owners[name]}.{name}"
                    owners[name] = mixin.__name__


def test_feedback_upsert_keeps_first_marks_and_touches_only_ratings(db):
    paper_id = _paper(db, 1)
    _card(db, paper_id, 1)
    first = db.upsert_feedback(paper_id, {"read": 1, "read_at": "t1"}, now="t1", keep_first={"read_at"}, touch=False)
    assert first == Feedback(read=True, read_at="t1")
    again = db.upsert_feedback(paper_id, {"read": 1, "read_at": "t2"}, now="t2", keep_first={"read_at"}, touch=False)
    assert again.read_at == "t1"
    assert db.conn.execute("SELECT updated_at FROM feedback").fetchone()[0] == "t1"
    rated = db.upsert_feedback(paper_id, {"interest": 5}, now="t3", touch=True)
    assert (rated.interest, rated.read_at) == (5, "t1")
    assert db.conn.execute("SELECT updated_at FROM feedback").fetchone()[0] == "t3"
    assert db.set_deep_done(paper_id, "t4") is None
    marked = db.upsert_feedback(paper_id, {"deep_marked_at": "t5"}, now="t5", touch=False)
    assert db.set_deep_done(paper_id, "t6") == Feedback(
        interest=5, read=True, read_at="t1", deep_marked_at=marked.deep_marked_at, deep_done_at="t6",
    )


def test_card_references_resolve_to_published_cards(db):
    paper_id = _paper(db, 1)
    _card(db, paper_id, 3)
    assert db.card_paper_id("2026-11-21/3") == db.card_paper_id(str(paper_id)) == paper_id
    with pytest.raises(ValueError, match="No card matches 2026-11-21/4"):
        db.card_paper_id("2026-11-21/4")
    with pytest.raises(ValueError, match="YYYY-MM-DD/number"):
        db.card_paper_id("card 3")


def test_lookups_by_many_ids_span_several_chunks(db):
    ids = [_paper(db, number) for number in range(1, 1203)]
    for paper_id in ids:
        db.save_embedding(paper_id, "space", np.array([paper_id, 1.0]))
    assert db.paper_titles(ids[::-1]) == {paper_id: f"Paper {paper_id}" for paper_id in ids[::-1]}
    vectors = db.embedding_vectors_for(ids, "space", 2)
    assert list(vectors) == ids
    assert vectors[ids[-1]].tolist() == pytest.approx([1202.0, 1.0], rel=1e-3)
    assert list(db.embedding_vectors("space", 2)) == ids
    assert db.embedding_vectors("space", 3) == {}


def test_research_map_replacement_is_atomic(db):
    first, second = _paper(db, 1), _paper(db, 2)
    centroid = np.array([1.0, 0.0], dtype=np.float16).tobytes()
    db.replace_research_map(
        [(1, 0, 2, centroid, ["graphs"], None)], [(first, 1), (second, 1)],
        built_on=date(2026, 11, 20), embedding_model="space", dim=2, papers=2,
    )
    with pytest.raises(sqlite3.IntegrityError):
        db.replace_research_map(
            [(7, 0, 1, centroid, ["trees"], "Trees")], [(first, 7), (first, 7)],
            built_on=date(2026, 11, 21), embedding_model="space", dim=2, papers=2,
        )
    assert db.paper_clusters() == {first: 1, second: 1}
    assert db.cluster_keywords() == {1: ["graphs"]}
    meta = db.research_map()
    assert isinstance(meta, ResearchMap) and (meta.built_on, meta.papers) == ("2026-11-20", 2)

    third = _paper(db, 3)
    db.add_cluster_members([third], [1])
    assert db.clusters_by_id([1])[1].size == 3
    assert db.clustered_paper_ids() == {first, second, third}


def test_runs_report_completion_by_run_date(db):
    run_id = db.start_run("daily")
    assert not db.daily_completed(date(2026, 11, 21))
    db.finish_run(run_id, stats={"run_date": "2026-11-21"})
    assert db.daily_completed(date(2026, 11, 21))
    assert not db.daily_completed(date(2026, 11, 22))
    last = db.last_successful_run("daily")
    assert isinstance(last, dict) and last["id"] == run_id
    assert [run["id"] for run in db.daily_runs()] == [run_id]


def test_closing_an_interrupted_run_keeps_its_statistics(db):
    finished = db.start_run("extra")
    db.finish_run(finished, stats={"run_date": "2026-11-21"})
    interrupted = db.start_run("extra")
    db.set_run_stats(interrupted, '{"run_date": "2026-11-21", "queues": {}}')
    db.start_run("ingest:jmlr")
    assert db.running_daily_runs() == [{"id": interrupted, "job": "extra"}]
    db.close_interrupted_run(interrupted, "Interrupted extra round")
    db.close_interrupted_run(finished, "Interrupted extra round")
    assert db.running_daily_runs() == []
    rows = {run["id"]: run for run in db.daily_runs()}
    assert (rows[interrupted]["status"], rows[interrupted]["error"]) == ("failed", "Interrupted extra round")
    assert rows[interrupted]["stats_json"] == '{"run_date": "2026-11-21", "queues": {}}'
    assert (rows[finished]["status"], rows[finished]["error"]) == ("succeeded", None)


def test_card_numbers_follow_the_screening_order(db):
    papers = [_paper(db, number) for number in range(1, 4)]
    for paper_id in papers:
        db.set_status(paper_id, Status.EMBEDDED)
    for position, paper_id in enumerate(reversed(papers), start=1):
        db.conn.execute(
            """
            INSERT INTO screenings (paper_id, run_date, path, queue, queue_pos, llm_model, profile_hash,
                                    output_json, quality, passed)
            VALUES (?, '2026-11-21', 'interest', 'interest.arxiv', ?, 'llm', 'h', '{}', 4, 1)
            """, (paper_id, position),
        )
    day = date(2026, 11, 21)
    assert db.next_card_number(day) == 1
    assert db.unnumbered_cards(day) == papers[::-1]
    db.set_card_number(papers[2], 1)
    assert db.next_card_number(day) == 2
    assert db.unnumbered_cards(day) == papers[1::-1]
