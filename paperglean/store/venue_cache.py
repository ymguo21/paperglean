"""Complete venue queries in the shared, versioned venues.sqlite3 cache."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import fields
from datetime import date
from pathlib import Path
from typing import Any

from paperglean.models import Bucket, DecisionType, SourceRecord
from paperglean.paths import lock_directory
from paperglean.store.migrations import Migration, Schema, migrate, run_script

_VENUE_CACHE_V1 = """
CREATE TABLE venue_snapshots (
    venue TEXT NOT NULL,
    scope TEXT NOT NULL,
    configuration TEXT NOT NULL,
    fetched_at REAL NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (venue, scope, configuration)
);
"""
VENUE_CACHE = Schema(
    name="shared venue cache",
    create=_VENUE_CACHE_V1,
    migrations=(Migration(1, "Create venue snapshots", lambda conn: run_script(conn, _VENUE_CACHE_V1)),),
)
_RECORD_FIELDS = tuple(field.name for field in fields(SourceRecord) if field.name != "raw")


def encode_record(record: SourceRecord) -> dict[str, Any]:
    """Keep the normalized metadata used by ingest, leaving out the adapter's raw payload."""
    values = {name: getattr(record, name) for name in _RECORD_FIELDS}
    values["paper_date"] = record.paper_date.isoformat() if record.paper_date is not None else None
    return values


def decode_record(values: dict[str, Any]) -> SourceRecord:
    data = dict(values)
    data["paper_date"] = date.fromisoformat(data["paper_date"]) if data["paper_date"] is not None else None
    data["authors"] = tuple(data["authors"])
    data["bucket"] = Bucket(data["bucket"])
    if data["decision_type"] is not None:
        data["decision_type"] = DecisionType(data["decision_type"])
    return SourceRecord(**data)


class VenueCache:
    def __init__(self, conn: sqlite3.Connection, venue: str):
        self.conn = conn
        self.venue = venue

    def lookup(self, scope: str, configuration: str, fresh_after: float) -> tuple[list, dict] | None:
        row = self.conn.execute(
            """SELECT payload FROM venue_snapshots
               WHERE venue = ? AND scope = ? AND configuration = ? AND fetched_at > ?""",
            (self.venue, scope, configuration, fresh_after),
        ).fetchone()
        if row is None:
            return None
        items, stats = json.loads(row[0])
        return items, stats

    def save(
        self, scope: str, configuration: str, fetched_at: float, items: list, stats: dict, *,
        prune_before: float | None = None,
    ) -> None:
        payload = json.dumps((items, stats), ensure_ascii=False)
        with self.conn:
            self.conn.execute(
                """INSERT INTO venue_snapshots (venue, scope, configuration, fetched_at, payload)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT (venue, scope, configuration)
                   DO UPDATE SET fetched_at = excluded.fetched_at, payload = excluded.payload""",
                (self.venue, scope, configuration, fetched_at, payload),
            )
            if prune_before is not None:
                self.conn.execute(
                    "DELETE FROM venue_snapshots WHERE venue = ? AND fetched_at < ?",
                    (self.venue, prune_before),
                )


@contextmanager
def open_venue_cache(path: Path, venue: str) -> Iterator[VenueCache]:
    """Lock lookup and fetching by venue. SQLite serializes writes across venues."""
    # The shared root lock also protects the OpenReview token, which a fetch can need to refresh.
    lock_dir = path.parent / "venue-locks" / venue
    lock_dir.mkdir(parents=True, exist_ok=True)
    with lock_directory(lock_dir), closing(sqlite3.connect(path, timeout=30)) as conn:
        migrate(conn, VENUE_CACHE, path)
        yield VenueCache(conn, venue)
