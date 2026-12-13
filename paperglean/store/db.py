"""Open a PaperGlean user database; its queries live in one mixin per area of the schema."""

import sqlite3
from pathlib import Path

from paperglean.papers.titles import normalize_title  # noqa: F401  (re-exported for callers)
from paperglean.paths import user_paths
from paperglean.store.embeddings import EmbeddingQueries
from paperglean.store.encoding import decode_vector, encode_vector, utc_now  # noqa: F401  (re-exported for callers)
from paperglean.store.extractions import ExtractionQueries
from paperglean.store.feedback import FeedbackQueries
from paperglean.store.migrations import check_version, migrate, schema_version
from paperglean.store.migrations.database import DATABASE, OldScreeningsError, refuse_old_screenings  # noqa: F401
from paperglean.store.papers import (  # noqa: F401  (re-exported for callers)
    STATUS_TRANSITIONS,
    InvalidStatusTransition,
    PaperQueries,
)
from paperglean.store.quality import QualityQueries
from paperglean.store.research_map import ResearchMapQueries
from paperglean.store.runs import RunQueries
from paperglean.store.screenings import ScreeningQueries


class Database(
    PaperQueries, EmbeddingQueries, ExtractionQueries, ScreeningQueries, FeedbackQueries, RunQueries,
    ResearchMapQueries, QualityQueries,
):
    """Open a PaperGlean database with foreign keys enabled, migrating it to the latest schema."""

    def __init__(self, path: Path | str | None = None):
        path = user_paths().db if path is None else path
        memory = str(path) == ":memory:"
        if not memory:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, autocommit=True)
        self.conn.row_factory = sqlite3.Row
        try:
            self.conn.execute("PRAGMA foreign_keys = ON")
            self.conn.execute("PRAGMA busy_timeout = 5000")
            # Migrate first: a database from a newer PaperGlean, or one holding Screenings from before 1.7.0, must be
            # refused before any write.
            check_version(self.conn, DATABASE, None if memory else Path(path))
            refuse_old_screenings(self.conn, None if memory else Path(path))
            migrate(self.conn, DATABASE, None if memory else Path(path))
            self.conn.execute("PRAGMA journal_mode = WAL")
        except BaseException:
            self.conn.close()
            raise

    @classmethod
    def read_only(cls, path: Path) -> "Database":
        """Open an existing database for reading only, without migrating it.

        A database from a newer PaperGlean raises SchemaTooNewError before any query. An older one is read
        as it is, so only queries that work on every schema version may be used on it; the next normal open
        migrates it. Any write raises sqlite3.OperationalError.
        """
        db = cls.__new__(cls)
        db.conn = sqlite3.connect(f"{Path(path).absolute().as_uri()}?mode=ro", uri=True, autocommit=True)
        db.conn.row_factory = sqlite3.Row
        try:
            check_version(db.conn, DATABASE, Path(path))
        except BaseException:
            db.conn.close()
            raise
        return db

    @property
    def schema_version(self) -> int:
        return schema_version(self.conn)

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.conn.close()
