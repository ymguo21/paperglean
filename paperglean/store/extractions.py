"""Queries on the extractions table: cached sections and permanent extraction failures."""

import json
import sqlite3

from paperglean.models import Extraction, ExtractionMethod
from paperglean.store.base import StoreBase


def _extraction(row: sqlite3.Row) -> Extraction:
    return Extraction(
        paper_id=row["paper_id"],
        method=ExtractionMethod(row["method"]) if row["method"] else None,
        outline=tuple(json.loads(row["outline_json"])),
        intro=row["intro"],
        conclusion=row["conclusion"],
        error=row["error"],
    )


class ExtractionQueries(StoreBase):
    """Sections extracted from each paper's full text."""

    def get_extraction(self, paper_id: int) -> Extraction | None:
        row = self.conn.execute("SELECT * FROM extractions WHERE paper_id = ?", (paper_id,)).fetchone()
        return _extraction(row) if row else None

    def insert_extraction(self, record: Extraction) -> bool:
        """Store a paper's extraction unless it has one; return whether this one was stored."""
        cursor = self.conn.execute(
            """
            INSERT INTO extractions (
                paper_id, method, outline_json, intro, conclusion, error
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (paper_id) DO NOTHING
            """,
            (
                record.paper_id, record.method, json.dumps(record.outline, ensure_ascii=False),
                record.intro, record.conclusion, record.error,
            ),
        )
        return bool(cursor.rowcount)
