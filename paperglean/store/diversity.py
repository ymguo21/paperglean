"""Queries on each topic's Diversity labels: the diversity_labels, diversity_papers and diversity_checks tables."""

import json
from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any

from paperglean.store.base import CHUNK, StoreBase
from paperglean.store.encoding import placeholders
from paperglean.store.records import DiversityLabel

_LABEL_COLUMNS = "id, topic_id, statement, criterion, example, example_paper_id, created_on, merged_into, merged_on"


class DiversityQueries(StoreBase):
    """A topic's label table, which only grows (merges aside), and the label each of its papers received once."""

    def diversity_labels(self, topic_id: str, *, merged: bool = False) -> list[DiversityLabel]:
        """The topic's labels in the order they were created; with `merged`, the merged ones too."""
        where = "" if merged else " AND merged_into IS NULL"
        return [
            DiversityLabel(**dict(row)) for row in self.conn.execute(
                f"SELECT {_LABEL_COLUMNS} FROM diversity_labels WHERE topic_id = ?{where} ORDER BY id", (topic_id,),
            )
        ]

    def add_diversity_label(
        self, topic_id: str, *, statement: str, criterion: str, example: str, example_paper_id: int, day: date,
    ) -> int:
        return self.conn.execute(
            """
            INSERT INTO diversity_labels (topic_id, statement, criterion, example, example_paper_id, created_on)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (topic_id, statement, criterion, example, example_paper_id, day.isoformat()),
        ).lastrowid

    def merge_diversity_label(self, label_id: int, into: int, *, day: date) -> None:
        """Merge an active label into another active one of the same topic; its papers count under `into` from now
        on. Neither label's text changes, and papers keep the label they were given (it now resolves to `into`)."""
        updated = self.conn.execute(
            """
            UPDATE diversity_labels SET merged_into = ?, merged_on = ?
            WHERE id = ? AND merged_into IS NULL AND topic_id = (
                SELECT topic_id FROM diversity_labels WHERE id = ? AND merged_into IS NULL)
            """,
            (into, day.isoformat(), label_id, into),
        ).rowcount
        if updated != 1:
            raise ValueError(f"cannot merge label {label_id} into {into}")

    def assign_diversity_label(self, topic_id: str, paper_id: int, label_id: int, *, how: str, day: date) -> None:
        """Give a paper its label in a topic: in the first table, by assignment to an existing label, or with a new
        label it proposed (`how`). A paper is labelled once; a second assignment raises IntegrityError."""
        self.conn.execute(
            "INSERT INTO diversity_papers (topic_id, paper_id, label_id, how, assigned_on) VALUES (?, ?, ?, ?, ?)",
            (topic_id, paper_id, label_id, how, day.isoformat()),
        )

    def diversity_assignments(self, topic_id: str) -> dict[int, int]:
        """paper id: the label it was given (before following merges), for every labelled paper of the topic."""
        return dict(self.conn.execute(
            "SELECT paper_id, label_id FROM diversity_papers WHERE topic_id = ?", (topic_id,),
        ).fetchall())

    def labelling_texts(self, paper_ids: Iterable[int]) -> list[dict[str, Any]]:
        """The screened papers among `paper_ids` in date order (paper date, then id), each with paper_id, paper_date
        and output (the stored Screening output). Papers without a Screening are left out."""
        ids = sorted(set(paper_ids))
        rows = []
        for start in range(0, len(ids), CHUNK):
            chunk = ids[start:start + CHUNK]
            rows += self.conn.execute(
                f"""
                SELECT s.paper_id, p.paper_date, s.output_json FROM screenings s JOIN papers p ON p.id = s.paper_id
                WHERE s.paper_id IN ({placeholders(chunk)})
                """,
                chunk,
            ).fetchall()
        return [
            {"paper_id": row["paper_id"], "paper_date": row["paper_date"], "output": json.loads(row["output_json"])}
            for row in sorted(rows, key=lambda row: (row["paper_date"], row["paper_id"]))
        ]

    def diversity_paper_rows(self, topic_id: str) -> list[dict[str, Any]]:
        """The topic's labelled papers in date order: paper_id, label_id (as given), how, assigned_on, title,
        paper_date, and the card's run_date and card_no (None when it was not published)."""
        return [
            dict(row) for row in self.conn.execute(
                """
                SELECT d.paper_id, d.label_id, d.how, d.assigned_on, p.title, p.paper_date, s.run_date,
                       s.card_no
                FROM diversity_papers d JOIN papers p ON p.id = d.paper_id
                LEFT JOIN screenings s ON s.paper_id = d.paper_id AND s.card_no IS NOT NULL
                WHERE d.topic_id = ? ORDER BY p.paper_date, d.paper_id
                """,
                (topic_id,),
            )
        ]

    def add_diversity_check(
        self, topic_id: str, kind: str, *, day: date, labels: int, usage: Mapping[str, int], sample: int = 0,
        same: int = 0, merges: int = 0, detail: Mapping[str, Any] | None = None,
    ) -> None:
        """Record an upkeep call or an audit that completed."""
        self.conn.execute(
            """
            INSERT INTO diversity_checks (topic_id, kind, run_on, labels, sample, same, merges, detail_json, calls,
                                          tokens_in, tokens_cached, tokens_out)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (topic_id, kind, day.isoformat(), labels, sample, same, merges,
             json.dumps(dict(detail or {}), ensure_ascii=False), usage["calls"], usage["tokens_in"],
             usage["tokens_cached"], usage["tokens_out"]),
        )

    def diversity_checks(self, topic_id: str, kind: str) -> list[dict[str, Any]]:
        """The topic's recorded upkeep calls or audits, newest first, with detail decoded."""
        return [
            {**{key: row[key] for key in row.keys() if key != "detail_json"}, "detail": json.loads(row["detail_json"])}
            for row in self.conn.execute(
                "SELECT * FROM diversity_checks WHERE topic_id = ? AND kind = ? ORDER BY run_on DESC, id DESC",
                (topic_id, kind),
            )
        ]
