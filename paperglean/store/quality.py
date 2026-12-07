"""Queries for the Quality module: deep-read scores, the stored calibration and the screenings Quality reads."""

import json
from collections.abc import Iterable
from typing import Any

from paperglean.store.base import CHUNK, StoreBase
from paperglean.store.encoding import placeholders


class QualityQueries(StoreBase):
    """Deep-read scores, the Quality calibration, and the screening outputs Quality is composed from."""

    def deep_read_score(self, paper_id: int) -> dict[str, Any] | None:
        """A paper's deep-read score: score, source ('agent' or 'reader'), reason and recorded_at."""
        row = self.conn.execute(
            "SELECT score, source, reason, recorded_at FROM deep_read_scores WHERE paper_id = ?", (paper_id,),
        ).fetchone()
        return dict(row) if row else None

    def set_deep_read_score(self, paper_id: int, *, score: int, source: str, reason: str | None, now: str) -> None:
        """Write a paper's deep-read score, replacing the one before."""
        self.conn.execute(
            """
            INSERT INTO deep_read_scores (paper_id, score, source, reason, recorded_at) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT (paper_id) DO UPDATE SET
                score = excluded.score, source = excluded.source, reason = excluded.reason,
                recorded_at = excluded.recorded_at
            """,
            (paper_id, score, source, reason, now),
        )

    def screening_outputs(self, paper_ids: Iterable[int]) -> dict[int, dict[str, Any]]:
        """The stored screening output of each paper that has a Screening."""
        ids = list(dict.fromkeys(paper_ids))
        found = {}
        for start in range(0, len(ids), CHUNK):
            chunk = ids[start:start + CHUNK]
            found.update(
                (row[0], json.loads(row[1])) for row in self.conn.execute(
                    f"SELECT paper_id, output_json FROM screenings WHERE paper_id IN ({placeholders(chunk)})", chunk,
                )
            )
        return found

    def quality_scored_papers(self) -> list[dict[str, Any]]:
        """Screened papers the reader scored: a Quality rating on the card, a deep-read score, or both.

        Rows have paper_id, output_json, card_quality (the card's Quality rating or None), deep_score and
        deep_source (None without a deep-read score), ordered by paper id.
        """
        return [dict(row) for row in self.conn.execute(
            """
            SELECT s.paper_id, s.output_json,
                   CASE WHEN s.card_no IS NOT NULL THEN f.quality END AS card_quality,
                   d.score AS deep_score, d.source AS deep_source
            FROM screenings s
            LEFT JOIN feedback f ON f.paper_id = s.paper_id
            LEFT JOIN deep_read_scores d ON d.paper_id = s.paper_id
            WHERE (s.card_no IS NOT NULL AND f.quality IS NOT NULL) OR d.score IS NOT NULL
            ORDER BY s.paper_id
            """
        )]

    def quality_calibration(self) -> tuple[str, dict[str, Any]] | None:
        """(fitted_at, model) of the stored calibration, or None before the first fit."""
        row = self.conn.execute("SELECT fitted_at, model_json FROM quality_calibration WHERE id = 1").fetchone()
        return (row["fitted_at"], json.loads(row["model_json"])) if row else None

    def set_quality_calibration(self, model: dict[str, Any], *, now: str) -> None:
        self.conn.execute(
            """
            INSERT INTO quality_calibration (id, fitted_at, model_json) VALUES (1, ?, ?)
            ON CONFLICT (id) DO UPDATE SET fitted_at = excluded.fitted_at, model_json = excluded.model_json
            """,
            (now, json.dumps(model)),
        )

    def screening_decisions(self) -> list[dict[str, Any]]:
        """Every screening's paper_id, output_json, card_no and reject_reason, for threshold simulations."""
        return [dict(row) for row in self.conn.execute(
            "SELECT paper_id, output_json, card_no, reject_reason FROM screenings ORDER BY paper_id"
        )]
