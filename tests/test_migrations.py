import hashlib
import importlib.util
import json
import re
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pytest

from paperglean.store.db import Database
from paperglean.store.migrations import (
    Migration,
    Schema,
    SchemaTooNewError,
    backup_path,
    migrate,
    schema_snapshot,
    schema_version,
)
from paperglean.store.migrations.database import CARD_TEXT_VERSION, DATABASE, RESERVE_VERSION


@pytest.fixture(autouse=True)
def migrate_old_screenings(monkeypatch):
    """These tests follow historical databases through every step, Screenings included.

    `Database` refuses a database holding Screenings from before 1.7.0 (tests/test_rebuild.py); the steps
    themselves still run for one without them, and are tested here with that refusal set aside.
    """
    monkeypatch.setattr("paperglean.store.db.refuse_old_screenings", lambda conn, path: None)

ROOT = Path(__file__).parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "db"
# The last code before schema versions ran the version-1 schema on every open.
CURRENT = (ROOT / "paperglean" / "store" / "migrations" / "baseline_v1.sql").read_text(encoding="utf-8")
# What the last code before versioning wrote: version 1, frozen. Later steps add columns it never had.
VERSION_1 = (ROOT / "paperglean" / "store" / "migrations" / "baseline_v1.sql").read_text(encoding="utf-8")


def _schema(commit: str) -> str:
    """schema.sql as of a historical commit."""
    return (FIXTURES / f"schema-{commit}.sql").read_text(encoding="utf-8")


def _table(script: str, name: str) -> str:
    return re.search(rf"CREATE TABLE IF NOT EXISTS {name} \(.*?\n\);", script, re.DOTALL)[0]


def _open(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, autocommit=True)
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def _create(conn: sqlite3.Connection, script: str) -> None:
    """What every pre-version Database.__init__ did first."""
    conn.executescript(script)


def _alter(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    if column not in {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def _rebuild_screenings(conn: sqlite3.Connection, script: str, *, venue_quotas: bool = False) -> None:
    """Replay oneoff/fix_screenings_check.py or the old oneoff/venue_quotas.py rebuild."""
    columns = [row[1] for row in conn.execute("PRAGMA table_info(screenings)")]
    conn.execute(_table(script, "screenings").replace("IF NOT EXISTS screenings", "screenings_new", 1))
    if venue_quotas:
        values = ", ".join(
            "CASE WHEN queue = 'interest.conference' THEN 'interest.iclr' ELSE queue END" if column == "queue"
            else column for column in columns
        )
        conn.execute(f"""
            INSERT INTO screenings_new ({', '.join(columns)}, queue_topic)
            SELECT {values}, CASE WHEN path = 'interest' THEN gate_topic_id END FROM screenings
        """)
    else:
        conn.execute(f"INSERT INTO screenings_new ({', '.join(columns)}) SELECT {', '.join(columns)} FROM screenings")
    conn.execute("DROP TABLE screenings")
    conn.execute("ALTER TABLE screenings_new RENAME TO screenings")


def _pre_v1(conn: sqlite3.Connection) -> None:
    _create(conn, _schema("08dc77a").replace(
        "    seed_only INTEGER NOT NULL DEFAULT 0 CHECK (seed_only IN (0, 1)),\n", ""
    ))
    # PaperFlow v1 added seed_only to databases from before it.
    _alter(conn, "papers", "seed_only", "INTEGER NOT NULL DEFAULT 0 CHECK (seed_only IN (0, 1))")


def _evolved_to_2e7d76a(conn: sqlite3.Connection) -> None:
    _pre_v1(conn)
    _alter(conn, "feedback", "read", "INTEGER NOT NULL DEFAULT 0 CHECK (read IN (0, 1))")  # 8fdff72
    for commit in ("b15d5c7", "a9281d6", "2e7d76a"):  # no ALTER for the deep-read marks
        _create(conn, _schema(commit))
    _alter(conn, "feedback", "read_at", "TEXT")  # 2e7d76a


def _evolved_with_scripts(conn: sqlite3.Connection) -> None:
    _evolved_to_2e7d76a(conn)
    _create(conn, _schema("15c9c61"))
    _rebuild_screenings(conn, _schema("15c9c61"))
    _create(conn, _schema("3784ce8"))
    _rebuild_screenings(conn, _schema("3784ce8"), venue_quotas=True)
    _create(conn, CURRENT)
    _alter(conn, "screenings", "selection_json", "TEXT")  # 72a94bc


def _fresh(commit: str):
    def build(conn: sqlite3.Connection) -> None:
        _create(conn, _schema(commit))
    return build


def _then_current_code(build):
    def evolved(conn: sqlite3.Connection) -> None:
        build(conn)
        _create(conn, CURRENT)
        _alter(conn, "screenings", "selection_json", "TEXT")
    return evolved


def _fixed_card_check(conn: sqlite3.Connection) -> None:
    _create(conn, _schema("2e7d76a"))
    _rebuild_screenings(conn, _schema("15c9c61"))


# Every shape a pre-version database can have, and whether opening it rebuilds a table.
SHAPES = {
    "pre-v1 with seed_only appended": (_pre_v1, True),
    "fresh 08dc77a (v1)": (_fresh("08dc77a"), True),
    "fresh 8fdff72 (read)": (_fresh("8fdff72"), True),
    "fresh b15d5c7 (deep-read marks)": (_fresh("b15d5c7"), True),
    "fresh a9281d6 (nullable gate score)": (_fresh("a9281d6"), True),
    "fresh 2e7d76a (read_at)": (_fresh("2e7d76a"), True),
    "v1 evolved to 2e7d76a by ALTER": (_evolved_to_2e7d76a, True),
    "2e7d76a repaired by fix_screenings_check": (_fixed_card_check, True),
    "fresh 15c9c61 (card-number fix)": (_fresh("15c9c61"), True),
    "fresh 15c9c61 opened by 72a94bc, no script": (_then_current_code(_fresh("15c9c61")), True),
    "fresh 3784ce8 (per-venue queues)": (_fresh("3784ce8"), True),
    "fresh 3784ce8 opened by 72a94bc": (_then_current_code(_fresh("3784ce8")), False),
    "evolved through every script": (_evolved_with_scripts, True),
    "unversioned version 1": (lambda conn: _create(conn, VERSION_1), False),
}


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _insert(conn: sqlite3.Connection, table: str, values: dict) -> None:
    values = {key: value for key, value in values.items() if key in _columns(conn, table)}
    conn.execute(
        f"INSERT INTO {table} ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})", tuple(values.values())
    )


def _populate(conn: sqlite3.Connection) -> None:
    for paper_id, bucket, venue in ((1, "conference", "ICLR"), (2, "arxiv", "arXiv")):
        _insert(conn, "papers", {
            "id": paper_id, "norm_title": f"paper{paper_id}", "title": f"Paper {paper_id}", "abstract": "A",
            "authors_json": "[]", "paper_date": "2026-11-20", "first_seen_at": "t", "bucket": bucket,
            "url": "https://example.test", "venue": venue, "status": "carded", "updated_at": "t",
        })
    _insert(conn, "embeddings", {"paper_id": 1, "model": "m", "dim": 1, "vector": b"\x00\x3c"})
    _insert(conn, "extractions", {"paper_id": 1, "method": "pdf", "intro": "Intro"})
    screening = {
        "run_date": "2026-11-21", "path": "interest", "queue": "interest.conference", "gate_score": 0.9,
        "gate_topic_id": "topic-a", "llm_model": "llm", "profile_hash": "h", "output_json": "{}",
        "quality": 4, "passed": 1,
    }
    if "queue_topic" in _columns(conn, "screenings"):
        screening.update(queue="interest.iclr", queue_topic="topic-a")
    _insert(conn, "screenings", {**screening, "paper_id": 1, "card_no": 1})
    _insert(conn, "screenings", {**screening, "paper_id": 2, "card_no": 2, "queue": "interest.arxiv"})
    _insert(conn, "feedback", {"paper_id": 1, "interest": 5, "note": "keep", "updated_at": "t"})
    _insert(conn, "runs", {"id": 1, "job": "daily", "started_at": "t", "status": "succeeded"})


@pytest.fixture
def fresh_snapshot(tmp_path):
    with Database(tmp_path / "fresh.sqlite3") as db:
        return schema_snapshot(db.conn)


def _build(path: Path, shape) -> None:
    with closing(_open(path)) as conn:
        shape(conn)
        _populate(conn)
        assert schema_version(conn) == 0


def test_version_6_records_every_topic_a_screening_names_as_activated(tmp_path, fresh_snapshot):
    path = tmp_path / "paperglean.sqlite3"
    with Database(path) as db:
        db.conn.execute("ALTER TABLE screenings DROP COLUMN relabeled_topic")
        db.conn.execute("DROP TABLE topic_activations")
        db.conn.execute("PRAGMA user_version = 5")
        rows = [  # paper, run date, Screening's topic, the queue's topic, the gate's best topic
            (1, "2026-11-22", "t_placed", "t_queue", None), (2, "2026-11-20", None, "t_queue", "t_gate"),
            (3, "2026-11-21", "t_placed", None, None), (4, "2026-11-19", None, None, None),
        ]
        for paper_id, run_date, topic_id, queue_topic, gate_topic in rows:
            _insert(db.conn, "papers", {
                "id": paper_id, "norm_title": f"paper{paper_id}", "title": f"Paper {paper_id}", "abstract": "A",
                "authors_json": "[]", "paper_date": "2026-11-18", "first_seen_at": "t", "bucket": "arxiv",
                "url": "https://example.test", "status": "carded", "updated_at": "t",
            })
            path_name = "interest" if queue_topic else "explore"
            _insert(db.conn, "screenings", {
                "paper_id": paper_id, "run_date": run_date, "path": path_name, "queue": f"{path_name}.arxiv",
                "queue_topic": queue_topic, "gate_topic_id": gate_topic, "topic_id": topic_id, "llm_model": "m",
                "profile_hash": "h", "output_json": "{}", "quality": 4, "passed": 1,
            })
    with Database(path) as db:
        assert db.schema_version == DATABASE.latest
        assert schema_snapshot(db.conn) == fresh_snapshot
        activations = db.conn.execute("SELECT topic_id, activated_on, relabeled FROM topic_activations ORDER BY 1")
        # Each topic on the date of the first Screening that names it, in any of the three roles.
        assert [tuple(row) for row in activations] == [
            ("t_gate", "2026-11-20", 0), ("t_placed", "2026-11-21", 0), ("t_queue", "2026-11-20", 0),
        ]
        assert db.activated_topics() == {"t_gate", "t_placed", "t_queue"}
        assert [tuple(row) for row in db.conn.execute("SELECT DISTINCT relabeled_topic FROM screenings")] == [(None,)]
    assert not list(tmp_path.glob("*.bak"))  # Nothing is rewritten, so nothing is backed up.


def test_version_7_renames_the_card_text_and_keeps_every_text(tmp_path, fresh_snapshot):
    path = tmp_path / "paperglean.sqlite3"
    old = {
        "classification": "Method",
        "summary": {"contribution": "Ein Ergebnis — 结果", "gist": "Der Kern", "idea": "Die Idee", "problem": "Das Problem"},
        "quality": {"reason": "problem and contribution stay as words here"},
    }
    new = {"classification": "Method", "summary": {"background": "B", "idea": "I", "result": "R", "gist": "G"}}
    outputs = {1: old, 2: new, 3: {**old, "summary": {**old["summary"], "gist": "Abgelehnt"}}, 4: {}}
    with Database(path) as db:
        for paper_id, output in outputs.items():
            _insert(db.conn, "papers", {
                "id": paper_id, "norm_title": f"paper{paper_id}", "title": f"Paper {paper_id}", "abstract": "A",
                "authors_json": "[]", "paper_date": "2026-11-18", "first_seen_at": "t", "bucket": "arxiv",
                "url": "https://example.test", "status": "carded", "updated_at": "t",
            })
            _insert(db.conn, "screenings", {
                "paper_id": paper_id, "run_date": "2026-11-20", "path": "explore", "queue": "explore.arxiv",
                "llm_model": "m", "profile_hash": "h", "output_json": json.dumps(output, ensure_ascii=False),
                "quality": 4, "passed": int(paper_id != 3), "card_no": paper_id if paper_id != 3 else None,
            })
        db.conn.execute(f"PRAGMA user_version = {CARD_TEXT_VERSION - 1}")

    def stored(db: Database) -> dict[int, str]:
        return dict(db.conn.execute("SELECT paper_id, output_json FROM screenings").fetchall())

    with Database(path) as db:
        assert db.schema_version == DATABASE.latest
        assert schema_snapshot(db.conn) == fresh_snapshot
        upgraded = stored(db)
    renamed = {"problem": "background", "contribution": "result"}
    for paper_id in (1, 3):  # Cards and rejected Screenings alike, each key in its place and every text as it was.
        expected = json.loads(json.dumps(outputs[paper_id]))
        expected["summary"] = {renamed.get(key, key): value for key, value in expected["summary"].items()}
        assert upgraded[paper_id] == json.dumps(expected, ensure_ascii=False)
    assert upgraded[2] == json.dumps(new, ensure_ascii=False) and upgraded[4] == "{}"
    assert backup_path(path, CARD_TEXT_VERSION - 1).exists()

    # Running the step again changes nothing and, with nothing to rewrite, takes no backup.
    backup_path(path, CARD_TEXT_VERSION - 1).unlink()
    with Database(path) as db:
        db.conn.execute(f"PRAGMA user_version = {CARD_TEXT_VERSION - 1}")
    with Database(path) as db:
        assert db.schema_version == DATABASE.latest and stored(db) == upgraded
    assert not backup_path(path, CARD_TEXT_VERSION - 1).exists()


def test_a_fresh_database_starts_at_the_latest_version(tmp_path):
    with Database(tmp_path / "fresh.sqlite3") as db:
        assert db.schema_version == DATABASE.latest
    assert not list(tmp_path.glob("*.bak"))


@pytest.mark.parametrize("name", SHAPES)
def test_every_historical_shape_migrates_to_the_fresh_schema(tmp_path, fresh_snapshot, name):
    shape, rebuilds = SHAPES[name]
    path = tmp_path / "paperglean.sqlite3"
    _build(path, shape)
    with closing(_open(path)) as conn:
        before = conn.execute("SELECT id, title, venue FROM papers ORDER BY id").fetchall()

    with Database(path) as db:
        assert db.schema_version == DATABASE.latest
        assert schema_snapshot(db.conn) == fresh_snapshot
        conn = db.conn
        conn.row_factory = None
        assert conn.execute("SELECT id, title, venue FROM papers ORDER BY id").fetchall() == before
        assert conn.execute("SELECT seed_only FROM papers").fetchall() == [(0,), (0,)]
        assert tuple(conn.execute("SELECT model, dim, vector FROM embeddings").fetchone()) == ("m", 1, b"\x00\x3c")
        assert conn.execute("SELECT intro FROM extractions").fetchone()[0] == "Intro"
        feedback = conn.execute("SELECT interest, note, read, read_at, deep_marked_at FROM feedback").fetchone()
        assert tuple(feedback) == (5, "keep", 0, None, None)
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
        # Interest screenings from before per-venue queues record their topic.
        screenings = conn.execute("SELECT paper_id, card_no, queue_topic FROM screenings ORDER BY paper_id")
        assert [tuple(row) for row in screenings] == [(1, 1, "topic-a"), (2, 2, "topic-a")]
        # The topic the Screenings name was active before topics were recorded; no Card was moved.
        activations = conn.execute("SELECT topic_id, activated_on, relabeled FROM topic_activations").fetchall()
        assert [tuple(row) for row in activations] == [("topic-a", "2026-11-21", 0)]
        assert conn.execute("SELECT DISTINCT relabeled_topic FROM screenings").fetchall() == [(None,)]
        # The repaired constraints accept a rejected screening without a gate score.
        conn.execute("""
            INSERT INTO papers (id, norm_title, title, abstract, authors_json, paper_date, first_seen_at,
                                bucket, url, status, updated_at)
            VALUES (3, 'paper3', 'Paper 3', 'A', '[]', '2026-11-20', 't', 'journal', 'u', 'rejected', 't')
        """)
        conn.execute("""
            INSERT INTO screenings (paper_id, run_date, path, queue, llm_model, profile_hash, output_json,
                                    quality, passed, reject_reason, selection_json)
            VALUES (3, '2026-11-22', 'explore', 'explore.jmlr', 'llm', 'h', '{}', 2, 0, 'low_quality', '{}')
        """)
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    backup = backup_path(path, 0)
    assert backup.exists() == rebuilds
    if rebuilds:
        with closing(sqlite3.connect(backup)) as copy:
            assert schema_version(copy) == 0
            assert copy.execute("SELECT COUNT(*) FROM screenings").fetchone()[0] == 2
    with Database(path) as db:  # opening again changes nothing
        assert schema_snapshot(db.conn) == fresh_snapshot


def test_a_newer_database_is_refused_without_changes(tmp_path):
    path = tmp_path / "data" / "paperglean.sqlite3"
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE future (x)")
        conn.execute(f"PRAGMA user_version = {DATABASE.latest + 1}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    with pytest.raises(SchemaTooNewError, match=rf"version {DATABASE.latest + 1}.*up to {DATABASE.latest}.*Update"):
        Database(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert sorted(p.name for p in path.parent.iterdir()) == ["paperglean.sqlite3"]


@pytest.mark.parametrize("name", SHAPES)
def test_a_read_only_open_reads_an_older_schema_as_it_is(tmp_path, name):
    path = tmp_path / "paperglean.sqlite3"
    _build(path, SHAPES[name][0])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    with Database.read_only(path) as db:
        assert db.schema_version == 0
        assert db.card_paper_id("2026-11-21/2") == 2
        links = db.paper_links(1)
        assert (links.title, links.arxiv_id, links.pdf_url) == ("Paper 1", None, None)
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.conn.execute("DELETE FROM runs")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert not backup_path(path, 0).exists()


def test_card_lookup_reads_the_database_without_migrating_it(isolated_home):
    from paperglean.papers.refs import Ref
    from paperglean.paper_tools import card_lookup
    from paperglean.paths import user_paths

    path = user_paths("alice").db
    path.parent.mkdir(parents=True)
    _build(path, SHAPES["fresh 2e7d76a (read_at)"][0])
    with closing(_open(path)) as conn:
        conn.execute("UPDATE papers SET doi = '10.1/x', pdf_url = 'https://example.test/1.pdf' WHERE id = 1")

    assert card_lookup(Ref("card", "2026-11-21/1"), "alice") == (
        Ref("doi", "10.1/x"), {"doi": "10.1/x"}, "https://example.test/1.pdf",
    )
    with closing(_open(path)) as conn:
        assert schema_version(conn) == 0


def test_a_read_only_open_refuses_a_newer_schema(tmp_path):
    path = tmp_path / "paperglean.sqlite3"
    Database(path).close()
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(f"PRAGMA user_version = {DATABASE.latest + 1}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    with pytest.raises(SchemaTooNewError, match=rf"version {DATABASE.latest + 1}.*up to {DATABASE.latest}"):
        Database.read_only(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def _counting_schema(calls: list[int], *, fail_at: int | None = None, rewrites=(False, True, True)) -> Schema:
    def step(version: int):
        def apply(conn: sqlite3.Connection) -> None:
            calls.append(version)
            conn.execute(f"CREATE TABLE t{version} (x)")
            if version == fail_at:
                raise RuntimeError("step failed")
        return apply

    steps = [Migration(v, f"step {v}", step(v), rewrites_data=rewrites[v - 1]) for v in (1, 2, 3)]
    return Schema("test database", "CREATE TABLE t1 (x); CREATE TABLE t2 (x); CREATE TABLE t3 (x);", steps)


def _labeled_database(path: Path, labels: dict[int, str | None]) -> None:
    """A version 1 database whose research map has clusters with these labels."""
    with closing(_open(path)) as conn:
        migrate(conn, DATABASE, path, target=1)
        conn.executemany(
            "INSERT INTO clusters (id, area, size, centroid, label) VALUES (?, 0, 1, x'00', ?)", labels.items()
        )


def test_chinese_cluster_labels_are_cleared_for_english_relabeling(tmp_path, fresh_snapshot):
    path = tmp_path / "paperglean.sqlite3"
    _labeled_database(path, {
        1: "LLM 安全对齐与越狱攻防", 2: "Speculative decoding for LLM inference", 3: None,
        4: "Model merging（模型合并）", 5: "Bayesian optimization – théorie",
    })
    with Database(path) as db:
        assert db.schema_version == DATABASE.latest
        assert schema_snapshot(db.conn) == fresh_snapshot
        labels = dict(db.conn.execute("SELECT id, label FROM clusters").fetchall())
    assert labels == {
        1: None, 2: "Speculative decoding for LLM inference", 3: None, 4: None, 5: "Bayesian optimization – théorie",
    }
    assert backup_path(path, 1).exists()


def test_english_cluster_labels_migrate_without_a_backup(tmp_path):
    path = tmp_path / "paperglean.sqlite3"
    _labeled_database(path, {1: "In-context learning theory", 2: None})
    with Database(path) as db:
        assert dict(db.conn.execute("SELECT id, label FROM clusters").fetchall()) == {
            1: "In-context learning theory", 2: None,
        }
    assert not list(tmp_path.glob("*.bak"))


def test_backup_before_the_first_rewriting_step_only(tmp_path):
    path = tmp_path / "data.sqlite3"
    with closing(_open(path)) as conn:
        conn.execute("CREATE TABLE legacy (x)")
        calls = []
        assert migrate(conn, _counting_schema(calls), path) == 3
        assert calls == [1, 2, 3]
    # Step 1 is additive, so the copy is taken at version 1, before step 2, and only once.
    assert sorted(p.name for p in tmp_path.glob("*.bak")) == ["data.sqlite3.v1.bak"]
    with closing(sqlite3.connect(backup_path(path, 1))) as copy:
        assert schema_version(copy) == 1
        assert {row[0] for row in copy.execute("SELECT name FROM sqlite_master")} == {"legacy", "t1"}


def test_migrate_stops_at_a_target_version(tmp_path):
    path = tmp_path / "data.sqlite3"
    with closing(_open(path)) as conn:
        calls = []
        assert migrate(conn, _counting_schema(calls), path, target=2) == 2
        assert migrate(conn, _counting_schema(calls), path, target=1) == 2
        assert migrate(conn, _counting_schema(calls), path) == 3
        assert calls == [1, 2, 3]
    with closing(_open(tmp_path / "baseline.sqlite3")) as conn:
        assert migrate(conn, DATABASE, target=1) == 1
        migrate(conn, DATABASE)
        with closing(_open(tmp_path / "fresh.sqlite3")) as fresh:
            migrate(fresh, DATABASE)
            assert schema_snapshot(conn) == schema_snapshot(fresh)


def test_a_failed_step_rolls_back_with_its_version(tmp_path):
    path = tmp_path / "data.sqlite3"
    with closing(_open(path)) as conn:
        conn.execute("CREATE TABLE legacy (x)")
        with pytest.raises(RuntimeError, match="step failed"):
            migrate(conn, _counting_schema([], fail_at=2), path)
        assert schema_version(conn) == 1
        assert {row[0] for row in conn.execute("SELECT name FROM sqlite_master")} == {"legacy", "t1"}
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 0
        calls = []
        assert migrate(conn, _counting_schema(calls), path) == 3
        assert calls == [2, 3]


def test_concurrent_openers_wait_and_never_repeat_a_step(tmp_path):
    path = tmp_path / "data.sqlite3"
    with closing(_open(path)) as conn:
        conn.execute("CREATE TABLE legacy (x)")
    calls, started, release = [], threading.Event(), threading.Event()

    def slow(conn: sqlite3.Connection) -> None:
        calls.append(1)
        started.set()
        assert release.wait(10)
        conn.execute("CREATE TABLE t1 (x)")

    schema = Schema("test database", "CREATE TABLE t1 (x);", [Migration(1, "slow", slow)])
    results = {}

    def open_and_migrate(name: str) -> None:
        with closing(sqlite3.connect(path, autocommit=True)) as conn:
            conn.execute("PRAGMA busy_timeout = 100")
            results[name] = migrate(conn, schema, path)

    first = threading.Thread(target=open_and_migrate, args=("first",))
    first.start()
    assert started.wait(10)
    second = threading.Thread(target=open_and_migrate, args=("second",))
    second.start()
    second.join(0.5)
    assert second.is_alive(), "the second opener must wait for the migration lock"
    release.set()
    first.join(10)
    second.join(10)
    assert results == {"first": 1, "second": 1}
    assert calls == [1]


def test_concurrent_databases_migrate_an_old_file_once(tmp_path):
    path = tmp_path / "paperglean.sqlite3"
    _build(path, _evolved_with_scripts)
    errors = []

    def open_database() -> None:
        try:
            with Database(path) as db:
                assert db.schema_version == DATABASE.latest
        except Exception as exc:  # noqa: BLE001  (reported below)
            errors.append(exc)

    threads = [threading.Thread(target=open_database) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert errors == []
    with Database(path) as db:
        assert db.conn.execute("SELECT COUNT(*) FROM screenings").fetchone()[0] == 2


def test_the_embedding_cache_is_versioned(isolated_home):
    from paperglean.embed.service import _embedding_cache
    from paperglean.store.embedding_cache import EMBEDDING_CACHE
    from paperglean.paths import shared_paths

    path = shared_paths().embeddings
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            "CREATE TABLE embeddings (model TEXT NOT NULL, dim INTEGER NOT NULL, text_sha256 TEXT NOT NULL, "
            "vector BLOB NOT NULL, PRIMARY KEY (model, dim, text_sha256))"
        )
        conn.execute("INSERT INTO embeddings VALUES ('m', 1, 'abc', x'003c')")
        conn.commit()
    with _embedding_cache() as cache:
        assert cache.schema_version == EMBEDDING_CACHE.latest == 1
        assert cache.conn.execute("SELECT text_sha256 FROM embeddings").fetchall() == [("abc",)]
        cache.conn.execute("PRAGMA user_version = 2")
    with pytest.raises(SchemaTooNewError, match="shared embedding cache"), _embedding_cache():
        pass


def test_fresh_embedding_cache_starts_at_the_latest_version(isolated_home):
    from paperglean.embed.service import _embedding_cache
    from paperglean.store.embedding_cache import EMBEDDING_CACHE

    with _embedding_cache() as cache:
        assert cache.schema_version == EMBEDDING_CACHE.latest
        assert cache.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_venue_quotas_script_renames_generic_queues_after_the_migration(tmp_path):
    spec = importlib.util.spec_from_file_location("venue_quotas", ROOT / "oneoff" / "venue_quotas.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    path = tmp_path / "paperglean.sqlite3"
    _build(path, _fresh("15c9c61"))

    with closing(sqlite3.connect(path, autocommit=True)) as conn:
        assert script._migrate(conn, apply=False) == "1 generic queues, 1 rewritten, 0 retained (dry run; pass --apply)"
    Database(path).close()
    with closing(sqlite3.connect(path, autocommit=True)) as conn:
        assert script._migrate(conn, apply=True).endswith("(migrated)")
        rows = conn.execute("SELECT queue, queue_topic FROM screenings ORDER BY paper_id").fetchall()
        assert rows == [("interest.iclr", "topic-a"), ("interest.arxiv", "topic-a")]
        assert script._migrate(conn, apply=True) == "no generic queues; nothing to do"


def test_version_2_gains_the_empty_reserve_without_a_backup(tmp_path):
    path = tmp_path / "data.sqlite3"
    with closing(_open(path)) as conn:
        migrate(conn, DATABASE, path, target=RESERVE_VERSION - 1)
        conn.execute("INSERT INTO runs (job, started_at, status) VALUES ('daily', '2026-11-21', 'succeeded')")
    with Database(path) as db:
        assert db.schema_version == DATABASE.latest
        assert db.conn.execute("SELECT COUNT(*) FROM reserve").fetchone()[0] == 0
        assert db.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
    assert not list(tmp_path.glob("*.bak"))
