"""Schema versions of the per-user PaperGlean database (`user/<user_id>/data/paperglean.sqlite3`).

Version 0 is any database written before versioning. Add new steps to the end of `MIGRATIONS` and
update `paperglean/resources/schema.sql` to match; see docs/development/database.md.
"""

import json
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
    run_script,
    schema_version,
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


# Version 3: the Reserve, the screened Members of each topic and when each was shown as a card.
RESERVE_VERSION = 3
_RESERVE = (
    """
    CREATE TABLE IF NOT EXISTS reserve (
        paper_id INTEGER PRIMARY KEY REFERENCES papers(id),
        topic_id TEXT NOT NULL,
        venue TEXT NOT NULL,
        membership REAL NOT NULL CHECK (membership BETWEEN 0 AND 1),
        read_on TEXT NOT NULL,
        shown_on TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS reserve_topic ON reserve(topic_id, shown_on)",
)


def _add_reserve(conn: sqlite3.Connection) -> None:
    """Create the Reserve. It starts empty: the read stage fills it with the Members it screens."""
    for statement in _RESERVE:
        conn.execute(statement)


# The Quality module's tables (paperglean/quality): deep-read scores and the stored calibration. Written out here,
# not read from schema.sql, so the step stays as it was when later versions change the tables.
_QUALITY_TABLES = """
CREATE TABLE IF NOT EXISTS deep_read_scores (
    paper_id INTEGER PRIMARY KEY REFERENCES papers(id),
    score INTEGER NOT NULL CHECK (score BETWEEN 1 AND 5),
    source TEXT NOT NULL CHECK (source IN ('agent', 'reader')),
    reason TEXT,
    recorded_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS quality_calibration (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    fitted_at TEXT NOT NULL,
    model_json TEXT NOT NULL
);
"""
QUALITY_VERSION = 4


def _quality_tables(conn: sqlite3.Connection) -> None:
    run_script(conn, _QUALITY_TABLES)


# Version 5: each topic's Diversity labels.
DIVERSITY_VERSION = 5
_DIVERSITY_LABELS = (
    """
    CREATE TABLE IF NOT EXISTS diversity_labels (
        id INTEGER PRIMARY KEY,
        topic_id TEXT NOT NULL,
        statement TEXT NOT NULL,
        criterion TEXT NOT NULL,
        example TEXT NOT NULL,
        example_paper_id INTEGER NOT NULL REFERENCES papers(id),
        created_on TEXT NOT NULL,
        merged_into INTEGER REFERENCES diversity_labels(id),
        merged_on TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS diversity_papers (
        topic_id TEXT NOT NULL,
        paper_id INTEGER NOT NULL REFERENCES papers(id),
        label_id INTEGER NOT NULL REFERENCES diversity_labels(id),
        how TEXT NOT NULL CHECK (how IN ('first_table', 'assigned', 'new')),
        assigned_on TEXT NOT NULL,
        PRIMARY KEY (topic_id, paper_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS diversity_checks (
        id INTEGER PRIMARY KEY,
        topic_id TEXT NOT NULL,
        kind TEXT NOT NULL CHECK (kind IN ('upkeep', 'audit')),
        run_on TEXT NOT NULL,
        labels INTEGER NOT NULL,
        sample INTEGER NOT NULL DEFAULT 0,
        same INTEGER NOT NULL DEFAULT 0,
        merges INTEGER NOT NULL DEFAULT 0,
        detail_json TEXT NOT NULL DEFAULT '{}',
        calls INTEGER NOT NULL DEFAULT 0,
        tokens_in INTEGER NOT NULL DEFAULT 0,
        tokens_cached INTEGER NOT NULL DEFAULT 0,
        tokens_out INTEGER NOT NULL DEFAULT 0
    )
    """,
    "CREATE INDEX IF NOT EXISTS diversity_labels_topic ON diversity_labels(topic_id, merged_into)",
    "CREATE INDEX IF NOT EXISTS diversity_papers_label ON diversity_papers(label_id)",
    "CREATE INDEX IF NOT EXISTS diversity_checks_topic ON diversity_checks(topic_id, kind, run_on)",
)


def _add_diversity_labels(conn: sqlite3.Connection) -> None:
    """Add each topic's Diversity labels, the papers labelled with them, and the record of upkeep and audits."""
    for statement in _DIVERSITY_LABELS:
        conn.execute(statement)


# Version 6: the topic a Card shown as Other was moved to when that topic was first activated, and each topic's
# first activation. Every topic a Screening names (placed under, queued for or scored best by the gate) was active
# before this step, so it is recorded as activated on its first Screening's date, and never moves Cards.
TOPIC_ACTIVATIONS_VERSION = 6
_TOPIC_ACTIVATIONS = (
    "ALTER TABLE screenings ADD COLUMN relabeled_topic TEXT",
    """
    CREATE TABLE IF NOT EXISTS topic_activations (
        topic_id TEXT PRIMARY KEY,
        activated_on TEXT NOT NULL,
        relabeled INTEGER NOT NULL DEFAULT 0 CHECK (relabeled >= 0)
    )
    """,
    """
    INSERT INTO topic_activations (topic_id, activated_on)
    SELECT topic_id, MIN(run_date) FROM (
        SELECT topic_id, run_date FROM screenings WHERE topic_id IS NOT NULL
        UNION ALL SELECT queue_topic, run_date FROM screenings WHERE queue_topic IS NOT NULL
        UNION ALL SELECT gate_topic_id, run_date FROM screenings WHERE gate_topic_id IS NOT NULL
    ) GROUP BY topic_id
    """,
)


def _add_topic_activations(conn: sqlite3.Connection) -> None:
    """Add the topic a Card was moved to, and record every topic the Screenings name as already activated."""
    for statement in _TOPIC_ACTIVATIONS:
        conn.execute(statement)


# Version 7: the card text is renamed. A Screening's `summary.problem` becomes `summary.background` and
# `summary.contribution` becomes `summary.result`, each in its place and with its text untouched; `idea` and `gist`
# keep their names. Outputs are stored as `json.dumps(output, ensure_ascii=False)`, so only the two keys change.
CARD_TEXT_VERSION = 7
_CARD_TEXT_RENAMES = {"problem": "background", "contribution": "result"}
_OLD_CARD_TEXT = """
    FROM screenings WHERE json_valid(output_json) AND (
        json_type(output_json, '$.summary.problem') IS NOT NULL
        OR json_type(output_json, '$.summary.contribution') IS NOT NULL
    )
"""


def _has_old_card_text(conn: sqlite3.Connection) -> bool:
    return conn.execute(f"SELECT EXISTS (SELECT 1 {_OLD_CARD_TEXT})").fetchone()[0] == 1


def _rename_card_text(conn: sqlite3.Connection) -> None:
    """Rename each Screening's `problem` and `contribution` to `background` and `result`, keeping the text."""
    for paper_id, text in conn.execute(f"SELECT paper_id, output_json {_OLD_CARD_TEXT}").fetchall():
        output = json.loads(text)
        summary = output["summary"]
        if any(new in summary for new in _CARD_TEXT_RENAMES.values()):
            continue  # never overwrite a text already stored under a new name
        output["summary"] = {_CARD_TEXT_RENAMES.get(key, key): value for key, value in summary.items()}
        conn.execute("UPDATE screenings SET output_json = ? WHERE paper_id = ?",
                     (json.dumps(output, ensure_ascii=False), paper_id))


# Version 8: papers keep their PubMed and PMC ids and the DOI of a preprint version, so records of the same paper
# from PubMed, bioRxiv and the ML sources can be matched by identifier; extractions may come from JATS XML.
IDENTIFIERS_VERSION = 8
_EXTRACTIONS_V8 = """
CREATE TABLE extractions (
    paper_id INTEGER PRIMARY KEY REFERENCES papers(id),
    method TEXT CHECK (method IN ('html', 'html_by_title', 'pdf', 'xml')),
    outline_json TEXT NOT NULL DEFAULT '[]',
    intro TEXT,
    conclusion TEXT,
    error TEXT
)
"""
_IDENTIFIER_COLUMNS = ("pmid", "pmcid", "preprint_doi")
_IDENTIFIER_INDEXES = (
    "CREATE INDEX IF NOT EXISTS papers_doi ON papers(doi COLLATE NOCASE)",
    "CREATE INDEX IF NOT EXISTS papers_preprint_doi ON papers(preprint_doi COLLATE NOCASE)",
    "CREATE INDEX IF NOT EXISTS papers_pmid ON papers(pmid)",
    "CREATE INDEX IF NOT EXISTS papers_openreview_id ON papers(openreview_id)",
)


def _extractions_outdated(conn: sqlite3.Connection) -> bool:
    return "'xml'" not in (stored_sql(conn, "extractions") or "'xml'")


def _rewrites_extractions(conn: sqlite3.Connection) -> bool:
    return _extractions_outdated(conn) and conn.execute("SELECT EXISTS (SELECT 1 FROM extractions)").fetchone()[0] == 1


def _add_identifiers(conn: sqlite3.Connection) -> None:
    """Add the paper identifiers and their indexes, and allow the `xml` extraction method."""
    present = {row[1] for row in conn.execute("PRAGMA table_info(papers)")}
    for column in _IDENTIFIER_COLUMNS:
        if column not in present:
            conn.execute(f"ALTER TABLE papers ADD COLUMN {column} TEXT")
    for statement in _IDENTIFIER_INDEXES:
        conn.execute(statement)
    if _extractions_outdated(conn):
        rebuild_table(conn, "extractions", _EXTRACTIONS_V8)


# Version 9 (PaperGlean 1.7.0): Screenings carry an Evidence part and the Quality calibration is fitted per
# contribution profile. Screenings stored before cannot be read under the new rules, so a database that holds any is
# refused (`refuse_old_screenings`, checked before any step runs); one without them only drops its stored
# calibration, which the next daily run fits again.
REBUILD_VERSION = 9


class OldScreeningsError(RuntimeError):
    """The database holds Screenings written before PaperGlean 1.7.0."""


def old_screenings(conn: sqlite3.Connection) -> bool:
    """Whether a database below version 9 holds any Screening."""
    if schema_version(conn) >= REBUILD_VERSION or stored_sql(conn, "screenings") is None:
        return False
    return conn.execute("SELECT EXISTS (SELECT 1 FROM screenings)").fetchone()[0] == 1


def refuse_old_screenings(conn: sqlite3.Connection, path: Path | None) -> None:
    """Refuse a database whose Screenings were written before 1.7.0, before any step changes it."""
    if old_screenings(conn):
        where = f" at {path}" if path is not None else ""
        raise OldScreeningsError(
            f"The PaperGlean database{where} holds Screenings written before PaperGlean 1.7.0, which this version "
            "does not read. Move the user's data directory aside and set the user up again (CHANGELOG 1.7.0); "
            "the file was not changed."
        )


def _drop_calibration(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM quality_calibration")


MIGRATIONS = (
    Migration(1, "Adopt unversioned databases", _baseline, rewrites_data=lambda conn: bool(_outdated_tables(conn))),
    Migration(
        2, "Clear Chinese cluster labels", _clear_chinese_labels, rewrites_data=lambda conn: bool(_chinese_labels(conn)),
    ),
    Migration(RESERVE_VERSION, "Add the Reserve", _add_reserve),
    Migration(QUALITY_VERSION, "Add deep-read scores and the Quality calibration", _quality_tables),
    Migration(DIVERSITY_VERSION, "Add Diversity labels", _add_diversity_labels),
    Migration(TOPIC_ACTIVATIONS_VERSION, "Record topic activations and the topic a Card was moved to",
              _add_topic_activations),
    Migration(CARD_TEXT_VERSION, "Rename the card text to background, idea, result and gist", _rename_card_text,
              rewrites_data=_has_old_card_text),
    Migration(IDENTIFIERS_VERSION, "Add PubMed, PMC and preprint identifiers and the xml extraction method",
              _add_identifiers, rewrites_data=_rewrites_extractions),
    Migration(REBUILD_VERSION, "Refit the Quality calibration per contribution profile", _drop_calibration),
)

DATABASE = Schema(
    name="PaperGlean database",
    create=(RESOURCES / "schema.sql").read_text(encoding="utf-8"),
    migrations=MIGRATIONS,
)
