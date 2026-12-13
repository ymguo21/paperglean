"""PaperGlean 1.6.0 reads no data from earlier versions: a database holding their Screenings is refused."""

import json
import sqlite3
from contextlib import closing

import pytest

from paperglean.quality import load_calibration
from paperglean.quality.calibrate import NO_CALIBRATION
from paperglean.store.db import Database
from paperglean.store.migrations import migrate, schema_version
from paperglean.store.migrations.database import DATABASE, REBUILD_VERSION, OldScreeningsError


def _at_version_8(path, *, screening: bool) -> None:
    with closing(sqlite3.connect(path, autocommit=True)) as conn:
        migrate(conn, DATABASE, path, target=REBUILD_VERSION - 1)
        conn.execute("INSERT INTO quality_calibration (id, fitted_at, model_json) VALUES (1, 't', ?)",
                     (json.dumps({"method": "linear_shrinkage", "offset": 0.3, "slope": 1.0}),))
        if screening:
            conn.execute("""
                INSERT INTO papers (id, norm_title, title, abstract, authors_json, paper_date, first_seen_at, bucket,
                                    url, status, updated_at)
                VALUES (1, 'p', 'P', 'A', '[]', '2026-11-20', 't', 'arxiv', 'u', 'carded', 't')
            """)
            conn.execute("""
                INSERT INTO screenings (paper_id, run_date, path, queue, llm_model, profile_hash, output_json, quality,
                                        passed)
                VALUES (1, '2026-11-21', 'explore', 'explore.jmlr', 'm', 'h', '{"summary": {}}', 4, 1)
            """)


def test_a_database_with_screenings_from_before_1_6_0_is_refused_unchanged(tmp_path):
    path = tmp_path / "paperglean.sqlite3"
    _at_version_8(path, screening=True)
    with pytest.raises(OldScreeningsError, match="set the user up again"):
        Database(path)
    with closing(sqlite3.connect(path)) as conn:
        assert schema_version(conn) == REBUILD_VERSION - 1
        assert conn.execute("SELECT COUNT(*) FROM quality_calibration").fetchone()[0] == 1


def test_a_database_without_screenings_is_upgraded_and_drops_its_calibration(tmp_path):
    path = tmp_path / "paperglean.sqlite3"
    _at_version_8(path, screening=False)
    with Database(path) as db:
        assert db.schema_version == DATABASE.latest == REBUILD_VERSION
        assert load_calibration(db) == NO_CALIBRATION
