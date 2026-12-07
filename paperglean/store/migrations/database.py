"""Schema versions of the per-user PaperGlean database (`user/<user_id>/data/paperglean.sqlite3`).

Version 0 is any database written before versioning. Add new steps to the end of `MIGRATIONS` and
update `paperglean/resources/schema.sql` to match; see docs/development/database.md.
"""

import re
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


# Chinese and fullwidth characters: CJK punctuation, ideographs, compatibility ideographs and fullwidth forms.
_CJK = re.compile("[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")


def _chinese_labels(conn: sqlite3.Connection) -> list[int]:
    """Clusters whose label was written in Chinese, when labels followed the profile's output language."""
    rows = conn.execute("SELECT id, label FROM clusters WHERE label IS NOT NULL").fetchall()
    return [cluster_id for cluster_id, label in rows if _CJK.search(label)]


def _clear_chinese_labels(conn: sqlite3.Connection) -> None:
    """Clear Chinese cluster labels so the next report names those clusters again, in English."""
    conn.executemany("UPDATE clusters SET label = NULL WHERE id = ?", [(cluster_id,) for cluster_id in _chinese_labels(conn)])


_TOPIC_FACETS_V3 = (
    """
    CREATE TABLE IF NOT EXISTS topic_facets (
        id INTEGER PRIMARY KEY,
        topic_id TEXT NOT NULL,
        source TEXT NOT NULL DEFAULT 'discovered' CHECK (source IN ('discovered', 'declared')),
        centroid BLOB NOT NULL,
        members INTEGER NOT NULL,
        keywords_json TEXT NOT NULL DEFAULT '[]',
        label TEXT,
        created_on TEXT NOT NULL,
        retired_on TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS topic_facet_builds (
        topic_id TEXT PRIMARY KEY,
        built_on TEXT NOT NULL,
        embedding_model TEXT NOT NULL,
        dim INTEGER NOT NULL CHECK (dim > 0),
        members INTEGER NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS topic_facets_topic ON topic_facets(topic_id, retired_on)",
)


def _add_topic_facets(conn: sqlite3.Connection) -> None:
    """Add the tables that hold each topic's facets and when they were built."""
    for statement in _TOPIC_FACETS_V3:
        conn.execute(statement)


def _add_declared_facets(conn: sqlite3.Connection) -> None:
    """Record which declared facet of the profile a facet is, and the declared facets a build used.

    An unversioned database adopted by step 1 may already have these tables in their latest form.
    """
    for table, column in (("topic_facets", "declared_id"), ("topic_facet_builds", "declared")):
        if column not in {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")


MIGRATIONS = (
    Migration(1, "Adopt unversioned databases", _baseline, rewrites_data=lambda conn: bool(_outdated_tables(conn))),
    Migration(
        2, "Clear Chinese cluster labels", _clear_chinese_labels, rewrites_data=lambda conn: bool(_chinese_labels(conn)),
    ),
    Migration(3, "Add topic facets", _add_topic_facets),
    Migration(4, "Add declared facets", _add_declared_facets),
)

DATABASE = Schema(
    name="PaperGlean database",
    create=(RESOURCES / "schema.sql").read_text(encoding="utf-8"),
    migrations=MIGRATIONS,
)
