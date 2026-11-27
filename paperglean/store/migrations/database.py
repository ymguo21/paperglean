"""Schema versions of the per-user PaperGlean database (`user/<user_id>/data/paperglean.sqlite3`).

Version 0 is any database written before versioning. Add new steps to the end of `MIGRATIONS` and
update `paperglean/resources/schema.sql` to match; see docs/development/database.md.
"""

import sqlite3
from pathlib import Path

from paperglean.paths import RESOURCES
from paperglean.store.migrations.engine import (
    Migration,
    Schema,
    normalize_sql,
    objects,
    rebuild_table,
    stored_sql,
)

_BASELINE = objects((Path(__file__).with_name("baseline_v1.sql")).read_text(encoding="utf-8"))

# Values for columns that an older table lacks, used when the baseline rebuilds it. Databases
# from before per-venue queues record the Interest topic only as the gate topic.
_BASELINE_FILL = {"screenings": {"queue_topic": "CASE WHEN path = 'interest' THEN gate_topic_id END"}}


def _outdated_tables(conn: sqlite3.Connection) -> list[str]:
    """Existing tables whose definition differs from version 1."""
    outdated = []
    for name, (kind, create) in _BASELINE.items():
        current = stored_sql(conn, name)
        if kind == "table" and current is not None and normalize_sql(current) != normalize_sql(create):
            outdated.append(name)
    return outdated


def _baseline(conn: sqlite3.Connection) -> None:
    """Bring any unversioned database to version 1 by inspecting each table and index.

    Historical databases differ in missing columns (seed_only, read, read_at, deep-read marks,
    queue_topic, selection_json), column order from ALTER TABLE, and old screenings constraints
    (gate_score NOT NULL, the card-number check, the fixed queue list). A table whose definition
    differs is rebuilt from version 1 with its rows copied; missing tables and indexes are created.
    """
    for name in _outdated_tables(conn):
        rebuild_table(conn, name, _BASELINE[name][1], fill=_BASELINE_FILL.get(name))
    for name, (kind, create) in _BASELINE.items():
        current = stored_sql(conn, name)
        if current is not None and normalize_sql(current) == normalize_sql(create):
            continue
        if kind == "index" and current is not None:
            conn.execute(f'DROP INDEX "{name}"')
        conn.execute(create)


MIGRATIONS = (
    Migration(1, "Adopt unversioned databases", _baseline, rewrites_data=lambda conn: bool(_outdated_tables(conn))),
)

DATABASE = Schema(
    name="PaperGlean database",
    create=(RESOURCES / "schema.sql").read_text(encoding="utf-8"),
    migrations=MIGRATIONS,
)
