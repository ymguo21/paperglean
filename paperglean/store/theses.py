"""Queries on what the reader already knows per topic: the theses, thesis_cards and thesis_upkeep tables."""

import json
from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any

from paperglean.store.base import StoreBase
from paperglean.store.encoding import placeholders
from paperglean.store.records import Thesis


class ThesisQueries(StoreBase):
    """Each topic's theses, the published cards filed under them, and the screenings labelled against them."""

    def theses(self, topic_id: str, *, recent: int = 0) -> list[Thesis]:
        """The topic's active (not merged or retired) theses by id, with their card counts, "seen enough" mark and
        the "what it added" lines of their `recent` newest cards."""
        rows = self.conn.execute(
            """
            SELECT t.id, t.topic_id, t.statement, t.source, t.facet_id, t.created_on, t.last_seen,
                   COUNT(c.paper_id) AS cards, COALESCE(MAX(f.seen_enough = 'thesis'), 0) AS seen_enough
            FROM theses t
            LEFT JOIN thesis_cards c ON c.thesis_id = t.id
            LEFT JOIN feedback f ON f.paper_id = c.paper_id
            WHERE t.topic_id = ? AND t.retired_on IS NULL
            GROUP BY t.id ORDER BY t.id
            """,
            (topic_id,),
        ).fetchall()
        lines: dict[int, list[str]] = {}
        if recent and rows:
            ids = [row["id"] for row in rows]
            for row in self.conn.execute(
                f"""
                SELECT c.thesis_id, c.adds FROM thesis_cards c JOIN screenings s ON s.paper_id = c.paper_id
                WHERE c.thesis_id IN ({placeholders(ids)}) AND c.adds != ''
                ORDER BY s.run_date DESC, s.card_no DESC, c.paper_id DESC
                """,
                ids,
            ):
                kept = lines.setdefault(row["thesis_id"], [])
                if len(kept) < recent:
                    kept.append(row["adds"])
        return [
            Thesis(
                id=row["id"], topic_id=row["topic_id"], statement=row["statement"], source=row["source"],
                facet_id=row["facet_id"], created_on=row["created_on"], last_seen=row["last_seen"], cards=row["cards"],
                seen_enough=bool(row["seen_enough"]), recent=tuple(lines.get(row["id"], ())),
            )
            for row in rows
        ]

    def active_thesis_id(self, thesis_id: int | None) -> int | None:
        """The active thesis an id now stands for, following merges; None when it was retired or is unknown."""
        seen = set()
        while thesis_id is not None and thesis_id not in seen:
            seen.add(thesis_id)
            row = self.conn.execute("SELECT merged_into, retired_on FROM theses WHERE id = ?", (thesis_id,)).fetchone()
            if row is None:
                return None
            if row["merged_into"] is None:
                return thesis_id if row["retired_on"] is None else None
            thesis_id = row["merged_into"]
        return None

    def add_thesis(self, topic_id: str, statement: str, *, source: str, day: date) -> int:
        return self.conn.execute(
            "INSERT INTO theses (topic_id, statement, source, created_on, last_seen) VALUES (?, ?, ?, ?, ?)",
            (topic_id, statement, source, day.isoformat(), day.isoformat()),
        ).lastrowid

    def file_card(
        self, paper_id: int, thesis_id: int, *, relation: str, adds: str, seen_on: date, day: date,
    ) -> None:
        """File a published card under a thesis, with how it relates and what it added; moves `last_seen` up."""
        self.conn.execute(
            "INSERT INTO thesis_cards (paper_id, thesis_id, relation, adds, added_on) VALUES (?, ?, ?, ?, ?)",
            (paper_id, thesis_id, relation, adds, day.isoformat()),
        )
        self.conn.execute(
            "UPDATE theses SET last_seen = MAX(last_seen, ?) WHERE id = ?", (seen_on.isoformat(), thesis_id),
        )

    def unfiled_cards(self, topic_id: str) -> list[dict[str, Any]]:
        """The topic's published cards not filed under a thesis yet, in publication order.

        A card is the topic's when screening placed it under the topic, whether or not the reader has read it.
        Keys: paper_id, run_date, title, thesis_id, thesis_relation and output (the stored screening output).
        """
        return [
            {**{key: row[key] for key in row.keys() if key != "output_json"}, "output": json.loads(row["output_json"])}
            for row in self.conn.execute(
                """
                SELECT s.paper_id, s.run_date, p.title, s.thesis_id, s.thesis_relation, s.output_json
                FROM screenings s JOIN papers p ON p.id = s.paper_id
                LEFT JOIN thesis_cards c ON c.paper_id = s.paper_id
                WHERE s.topic_id = ? AND s.passed = 1 AND s.card_no IS NOT NULL AND c.paper_id IS NULL
                ORDER BY s.run_date, s.card_no
                """,
                (topic_id,),
            )
        ]

    def thesis_cards(self, topic_id: str) -> list[dict[str, Any]]:
        """The cards filed under the topic's active theses, oldest first.

        Keys: thesis_id, paper_id, title, run_date, card_no, relation, adds, read (the reader marked it read).
        """
        return [dict(row) for row in self.conn.execute(
            """
            SELECT c.thesis_id, c.paper_id, p.title, s.run_date, s.card_no, c.relation, c.adds,
                   COALESCE(f.read, 0) AS read
            FROM thesis_cards c JOIN theses t ON t.id = c.thesis_id
            JOIN papers p ON p.id = c.paper_id JOIN screenings s ON s.paper_id = c.paper_id
            LEFT JOIN feedback f ON f.paper_id = c.paper_id
            WHERE t.topic_id = ? AND t.retired_on IS NULL
            ORDER BY s.run_date, s.card_no, c.paper_id
            """,
            (topic_id,),
        )]

    def set_thesis_facets(self, facets: Mapping[int, int | None]) -> None:
        self.conn.executemany(
            "UPDATE theses SET facet_id = ? WHERE id = ?", ((facet, thesis) for thesis, facet in facets.items()),
        )

    def merge_theses(self, keep: int, others: Iterable[int], statement: str, *, day: date) -> None:
        """Merge `others` into `keep`: their cards move to it, they are retired, and `keep` takes `statement`."""
        others = sorted(set(others) - {keep})
        with self.transaction() as conn:
            if others:
                marks = placeholders(others)
                conn.execute(f"UPDATE thesis_cards SET thesis_id = ? WHERE thesis_id IN ({marks})", (keep, *others))
                conn.execute(
                    f"""
                    UPDATE theses SET last_seen = MAX(last_seen,
                        (SELECT MAX(last_seen) FROM theses WHERE id IN ({marks}))) WHERE id = ?
                    """,
                    (*others, keep),
                )
                conn.execute(
                    f"UPDATE theses SET merged_into = ?, retired_on = ? WHERE id IN ({marks})",
                    (keep, day.isoformat(), *others),
                )
            conn.execute("UPDATE theses SET statement = ?, source = 'upkeep' WHERE id = ?", (statement, keep))

    def move_cards(self, paper_ids: Iterable[int], thesis_id: int) -> None:
        ids = sorted(set(paper_ids))
        if ids:
            self.conn.execute(
                f"UPDATE thesis_cards SET thesis_id = ? WHERE paper_id IN ({placeholders(ids)})", (thesis_id, *ids),
            )

    def retire_empty_theses(self, topic_id: str, *, day: date) -> None:
        """Retire the topic's theses that no card is filed under any more (after a split or a move)."""
        self.conn.execute(
            """
            UPDATE theses SET retired_on = ? WHERE topic_id = ? AND retired_on IS NULL
                AND NOT EXISTS (SELECT 1 FROM thesis_cards c WHERE c.thesis_id = theses.id)
            """,
            (day.isoformat(), topic_id),
        )

    def thesis_upkeep(self, topic_id: str) -> tuple[str, str] | None:
        """(built_on, list_key) of the topic's last upkeep call, or None."""
        row = self.conn.execute(
            "SELECT built_on, list_key FROM thesis_upkeep WHERE topic_id = ?", (topic_id,),
        ).fetchone()
        return (row["built_on"], row["list_key"]) if row else None

    def save_thesis_upkeep(self, topic_id: str, *, day: date, list_key: str, usage: Mapping[str, int]) -> None:
        self.conn.execute(
            """
            INSERT INTO thesis_upkeep (topic_id, built_on, list_key, calls, tokens_in, tokens_cached, tokens_out)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (topic_id) DO UPDATE SET built_on = excluded.built_on, list_key = excluded.list_key,
                calls = excluded.calls, tokens_in = excluded.tokens_in, tokens_cached = excluded.tokens_cached,
                tokens_out = excluded.tokens_out
            """,
            (topic_id, day.isoformat(), list_key, usage["calls"], usage["tokens_in"], usage["tokens_cached"],
             usage["tokens_out"]),
        )

    def labelled_screenings(self, topic_id: str, *, since: date) -> list[tuple[int, str, str]]:
        """(paper id, thesis relation, run date) of the screenings since `since` that the topic's queue labelled
        against its theses and screening placed under the topic."""
        return [
            (row["paper_id"], row["thesis_relation"], row["run_date"]) for row in self.conn.execute(
                """
                SELECT paper_id, thesis_relation, run_date FROM screenings
                WHERE queue_topic = ? AND topic_id = ? AND thesis_relation IS NOT NULL AND run_date >= ?
                ORDER BY run_date, paper_id
                """,
                (topic_id, topic_id, since.isoformat()),
            )
        ]

    def count_thesis_variants(self, thesis_id: int, *, since: date) -> int:
        """Variants of a thesis published since `since`: those filed under it (cards of theses merged into it
        included) and those published in this run, not filed yet, whose thesis has since become this one."""
        filed = self.conn.execute(
            """
            SELECT COUNT(*) FROM thesis_cards c JOIN screenings s ON s.paper_id = c.paper_id
            WHERE c.thesis_id = ? AND c.relation = 'variant' AND s.run_date >= ?
            """,
            (thesis_id, since.isoformat()),
        ).fetchone()[0]
        pending = [
            row[0] for row in self.conn.execute(
                """
                SELECT s.thesis_id FROM screenings s LEFT JOIN thesis_cards c ON c.paper_id = s.paper_id
                WHERE c.paper_id IS NULL AND s.passed = 1 AND s.thesis_relation = 'variant' AND s.run_date >= ?
                """,
                (since.isoformat(),),
            )
        ]
        return filed + sum(self.active_thesis_id(item) == thesis_id for item in pending)

    def facet_rest_marks(self, topic_id: str) -> list[tuple[int, str]]:
        """(paper id, marked at) of the topic's cards the reader marked "seen enough of this sub-area"."""
        return [
            (row["paper_id"], row["seen_enough_at"]) for row in self.conn.execute(
                """
                SELECT s.paper_id, f.seen_enough_at FROM screenings s JOIN feedback f ON f.paper_id = s.paper_id
                WHERE s.topic_id = ? AND f.seen_enough = 'facet' ORDER BY f.seen_enough_at
                """,
                (topic_id,),
            )
        ]

    def withheld_screenings(self, *, run_date: date | None = None, topic_id: str | None = None) -> list[dict]:
        """Screenings withheld for what the reader already knows, newest first.

        Keys: paper_id, run_date, queue, queue_topic, title, url, quality, thesis_id, thesis_relation,
        thesis_withheld, statement (the thesis it was matched to) and output (the stored screening output).
        """
        clauses, values = ["s.thesis_withheld IS NOT NULL"], []
        if run_date is not None:
            clauses.append("s.run_date = ?")
            values.append(run_date.isoformat())
        if topic_id is not None:
            clauses.append("s.queue_topic = ?")
            values.append(topic_id)
        return [
            {**{key: row[key] for key in row.keys() if key != "output_json"}, "output": json.loads(row["output_json"])}
            for row in self.conn.execute(
                f"""
                SELECT s.paper_id, s.run_date, s.queue, s.queue_topic, p.title, p.url, s.quality, s.thesis_id,
                       s.thesis_relation, s.thesis_withheld, t.statement, s.output_json
                FROM screenings s JOIN papers p ON p.id = s.paper_id
                LEFT JOIN theses t ON t.id = s.thesis_id
                WHERE {' AND '.join(clauses)}
                ORDER BY s.run_date DESC, s.queue, s.queue_pos
                """,
                values,
            )
        ]
