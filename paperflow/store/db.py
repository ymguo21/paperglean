"""SQLite persistence and lifecycle helpers for PaperFlow."""

import json
import re
import sqlite3
import unicodedata
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from paperflow.models import Bucket, DecisionType, Paper, SourceRecord, Status
from paperflow.paths import RESOURCES, user_paths

STATUS_TRANSITIONS = {
    Status.INGESTED: frozenset({Status.EMBEDDED}),
    Status.EMBEDDED: frozenset({
        Status.AGED_OUT,
        Status.EXTRACT_FAILED,
        Status.SCREEN_FAILED,
        Status.REJECTED,
        Status.CARDED,
    }),
    Status.AGED_OUT: frozenset({Status.EMBEDDED}),
    Status.EXTRACT_FAILED: frozenset(),
    Status.SCREEN_FAILED: frozenset(),
    Status.REJECTED: frozenset(),
    Status.CARDED: frozenset(),
}

_BUCKET_PRIORITY = {Bucket.ARXIV: 0, Bucket.JOURNAL: 1, Bucket.CONFERENCE: 2}
_MATH = re.compile(r"(?<!\\)(?:\$\$.*?(?<!\\)\$\$|\$(?!\$).*?(?<!\\)\$)", re.DOTALL)
_LATEX = re.compile(r"\\(?:[A-Za-z]+\*?|[^A-Za-z])")
_FLOAT16 = np.dtype("<f2")


class InvalidStatusTransition(ValueError):
    """The requested state change violates the paper lifecycle."""


def normalize_title(title: str) -> str:
    """Apply NFKC, strip LaTeX commands and math, lowercase, and keep alphanumerics."""
    title = unicodedata.normalize("NFKC", title)
    title = _LATEX.sub("", _MATH.sub("", title)).lower()
    return "".join(char for char in title if char.isalnum())


def encode_vector(vector: np.ndarray) -> bytes:
    """Encode one nonempty vector as little-endian float16."""
    values = np.asarray(vector)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Expected a nonempty one-dimensional embedding")
    with np.errstate(over="ignore", invalid="ignore"):
        quantized = values.astype(_FLOAT16)
    if not np.isfinite(quantized).all():
        raise ValueError("Embedding values must be finite and fit in float16")
    return quantized.tobytes()


def decode_vector(blob: bytes, dim: int) -> np.ndarray:
    """Decode a float16 BLOB into an independent float32 vector."""
    if dim < 1 or len(blob) != dim * _FLOAT16.itemsize:
        raise ValueError("Embedding BLOB length does not match its dimension")
    return np.frombuffer(blob, dtype=_FLOAT16, count=dim).astype(np.float32)


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _paper(row: sqlite3.Row) -> Paper:
    data = dict(row)
    data.pop("seed_only")
    data["authors"] = tuple(json.loads(data.pop("authors_json")))
    data["paper_date"] = date.fromisoformat(data["paper_date"])
    data["bucket"] = Bucket(data["bucket"])
    data["status"] = Status(data["status"])
    if data["decision_type"] is not None:
        data["decision_type"] = DecisionType(data["decision_type"])
    return Paper(**data)


class Database:
    """Open and initialize a PaperFlow database with foreign keys enabled."""

    def __init__(self, path: Path | str | None = None):
        path = user_paths().db if path is None else path
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, autocommit=True)
        self.conn.row_factory = sqlite3.Row
        try:
            self.conn.execute("PRAGMA foreign_keys = ON")
            self.conn.execute("PRAGMA busy_timeout = 5000")
            self.conn.execute("PRAGMA journal_mode = WAL")
            self.conn.executescript((RESOURCES / "schema.sql").read_text(encoding="utf-8"))
            if not self._has_column("papers", "seed_only"):
                with self.transaction(immediate=True):
                    if not self._has_column("papers", "seed_only"):
                        self.conn.execute(
                            "ALTER TABLE papers ADD COLUMN seed_only INTEGER NOT NULL DEFAULT 0 "
                            "CHECK (seed_only IN (0, 1))"
                        )
            if not self._has_column("feedback", "read"):
                with self.transaction(immediate=True):
                    if not self._has_column("feedback", "read"):
                        self.conn.execute(
                            "ALTER TABLE feedback ADD COLUMN read INTEGER NOT NULL DEFAULT 0 "
                            "CHECK (read IN (0, 1))"
                        )
        except BaseException:
            self.conn.close()
            raise

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.conn.close()

    def _has_column(self, table: str, column: str) -> bool:
        return any(row["name"] == column for row in self.conn.execute(f"PRAGMA table_info({table})"))

    @contextmanager
    def transaction(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        """Commit grouped writes on success and roll them back on failure."""
        if immediate:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            return
        self.conn.execute("SAVEPOINT paperflow_transaction")
        try:
            yield self.conn
            self.conn.execute("RELEASE paperflow_transaction")
        except BaseException:
            self.conn.execute("ROLLBACK TO paperflow_transaction")
            self.conn.execute("RELEASE paperflow_transaction")
            raise

    def get_paper(self, paper_id: int) -> Paper | None:
        row = self.conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
        return _paper(row) if row else None

    def find_paper_by_title(self, title: str) -> Paper | None:
        row = self.conn.execute(
            "SELECT * FROM papers WHERE norm_title = ?", (normalize_title(title),)
        ).fetchone()
        return _paper(row) if row else None

    def iter_papers(self, *, status: Status | None = None) -> Iterator[Paper]:
        if status is None:
            rows = self.conn.execute("SELECT * FROM papers ORDER BY id")
        else:
            rows = self.conn.execute("SELECT * FROM papers WHERE status = ? ORDER BY id", (status,))
        for row in rows:
            yield _paper(row)

    def upsert_paper(self, record: SourceRecord, *, seed_only: bool = False) -> int:
        """Deduplicate by normalized title, attach the source, and update the bucket."""
        title_key = normalize_title(record.title)
        if not title_key:
            raise ValueError("Paper title must contain alphanumeric characters after normalization")
        now = utc_now()
        metadata = {
            "title": record.title,
            "abstract": record.abstract,
            "authors_json": json.dumps(record.authors, ensure_ascii=False),
            "paper_date": record.paper_date.isoformat(),
            "bucket": str(Bucket(record.bucket)),
            "url": record.url,
            "pdf_url": record.pdf_url,
            "arxiv_id": record.arxiv_id or (record.source_id if record.source == "arxiv" else None),
            "doi": record.doi,
            "openreview_id": record.openreview_id,
            "venue": record.venue,
            "venue_year": record.venue_year,
            "decision_raw": record.decision_raw,
            "decision_type": record.decision_type,
            "rating_mean": record.rating_mean,
        }
        with self.transaction() as conn:
            inserted = conn.execute(
                """
                INSERT INTO papers (
                    norm_title, title, abstract, authors_json, paper_date, first_seen_at,
                    bucket, url, pdf_url, arxiv_id, doi, openreview_id,
                    venue, venue_year, decision_raw, decision_type, rating_mean, seed_only, status, updated_at
                ) VALUES (
                    :norm_title, :title, :abstract, :authors_json, :paper_date, :now,
                    :bucket, :url, :pdf_url, :arxiv_id, :doi, :openreview_id,
                    :venue, :venue_year, :decision_raw, :decision_type, :rating_mean, :seed_only, 'ingested', :now
                ) ON CONFLICT (norm_title) DO NOTHING RETURNING id
                """,
                {**metadata, "norm_title": title_key, "now": now, "seed_only": seed_only},
            ).fetchone()
            if inserted:
                return inserted["id"]
            existing = conn.execute(
                "SELECT * FROM papers WHERE norm_title = ?", (title_key,)
            ).fetchone()
            paper_id = existing["id"]
            promoted = self._merge_metadata(existing, metadata, now, seed_only=seed_only)
            if promoted and existing["status"] == Status.AGED_OUT:
                self.set_status(paper_id, Status.EMBEDDED, "new journal or conference source")
        return paper_id

    def _merge_metadata(
        self, existing: sqlite3.Row, incoming: dict[str, Any], now: str, *, seed_only: bool
    ) -> bool:
        previous_rank = _BUCKET_PRIORITY[existing["bucket"]]
        incoming_rank = _BUCKET_PRIORITY[incoming["bucket"]]
        promoted = incoming_rank > previous_rank
        source_replaced = existing["seed_only"] and not seed_only and incoming_rank >= previous_rank
        same_venue = incoming_rank == previous_rank and (
            incoming["venue"], incoming["venue_year"]
        ) == (existing["venue"], existing["venue_year"])
        portable = {"abstract", "authors_json", "pdf_url", "arxiv_id", "doi", "openreview_id"}
        changes = {"seed_only": 0} if source_replaced else {}
        for name, value in incoming.items():
            missing = existing[name] in (None, "", "[]")
            if (promoted or source_replaced) and (name not in portable or value not in (None, "", "[]")):
                changes[name] = value
            elif same_venue and name in {"decision_raw", "decision_type", "rating_mean"} and value is not None:
                changes[name] = value
            elif missing and (same_venue or name in portable):
                changes[name] = value
        changes = {name: value for name, value in changes.items() if value != existing[name]}
        if changes:
            changes["updated_at"] = now
            updates = ", ".join(f"{name} = ?" for name in changes)
            self.conn.execute(
                f"UPDATE papers SET {updates} WHERE id = ?", (*changes.values(), existing["id"])
            )
        return promoted

    def set_status(self, paper_id: int, to: Status, detail: str | None = None) -> None:
        """Apply a legal lifecycle transition."""
        to = Status(to)
        with self.transaction() as conn:
            row = conn.execute("SELECT status, bucket FROM papers WHERE id = ?", (paper_id,)).fetchone()
            if row is None:
                raise KeyError(paper_id)
            current = Status(row["status"])
            if current == to:
                return
            if (
                to not in STATUS_TRANSITIONS[current]
                or (to == Status.AGED_OUT and row["bucket"] != Bucket.ARXIV)
                or (current == Status.AGED_OUT and row["bucket"] == Bucket.ARXIV)
            ):
                raise InvalidStatusTransition(f"Paper {paper_id}: {current} -> {to}")
            now = utc_now()
            conn.execute(
                "UPDATE papers SET status = ?, status_detail = ?, updated_at = ? WHERE id = ?",
                (to, detail, now, paper_id),
            )

    def save_embedding(self, paper_id: int, model: str, vector: np.ndarray) -> None:
        blob = encode_vector(vector)
        self.conn.execute(
            """
            INSERT INTO embeddings (paper_id, model, dim, vector) VALUES (?, ?, ?, ?)
            ON CONFLICT (paper_id, model) DO UPDATE SET dim = excluded.dim, vector = excluded.vector
            """,
            (paper_id, model, len(blob) // _FLOAT16.itemsize, blob),
        )

    def get_embedding(self, paper_id: int, model: str) -> np.ndarray | None:
        row = self.conn.execute(
            "SELECT dim, vector FROM embeddings WHERE paper_id = ? AND model = ?", (paper_id, model)
        ).fetchone()
        return decode_vector(row["vector"], row["dim"]) if row else None

    def start_run(self, job: str) -> int:
        row = self.conn.execute(
            "INSERT INTO runs (job, started_at, status) VALUES (?, ?, 'running') RETURNING id",
            (job, utc_now()),
        ).fetchone()
        return row["id"]

    def finish_run(
        self, run_id: int, *, stats: Mapping[str, Any] | None = None, error: str | None = None
    ) -> None:
        result = self.conn.execute(
            """
            UPDATE runs SET finished_at = ?, status = ?, stats_json = ?, error = ?
            WHERE id = ? AND status = 'running'
            """,
            (
                utc_now(), "succeeded" if error is None else "failed",
                json.dumps(dict(stats), ensure_ascii=False) if stats is not None else None,
                error, run_id,
            ),
        )
        if result.rowcount != 1:
            raise ValueError(f"Run {run_id} is missing or already finished")

    def last_successful_run(self, job: str) -> sqlite3.Row | None:
        return self.conn.execute(
            """
            SELECT * FROM runs WHERE job = ? AND status = 'succeeded'
            ORDER BY finished_at DESC, id DESC LIMIT 1
            """,
            (job,),
        ).fetchone()
