"""Queries on what the reader knows per topic: the insights, insight_cards and insight_consolidations tables."""

import json
from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any

from paperglean.store.base import StoreBase
from paperglean.store.encoding import placeholders
from paperglean.store.records import Insight

# A card the reader has read: marked read, rated, marked for deep reading, or marked "seen enough"; for the alias
# `f` of `feedback`.
READ = "(f.read = 1 OR f.interest IS NOT NULL OR f.deep_marked_at IS NOT NULL OR f.seen_enough IS NOT NULL)"


class InsightQueries(StoreBase):
    """Each topic's list of insights, the cards that support them, and the screenings labelled against them."""

    def insights(self, topic_id: str) -> list[Insight]:
        """The topic's active (not merged or retired) insights by id, with their support and "seen enough" mark."""
        return [_insight(row) for row in self.conn.execute(
            """
            SELECT i.id, i.topic_id, i.statement, i.source, i.facet_id, i.created_on, i.last_seen,
                   COUNT(c.paper_id) AS support,
                   COALESCE(MAX(f.seen_enough = 'insight'), 0) AS seen_enough
            FROM insights i
            LEFT JOIN insight_cards c ON c.insight_id = i.id
            LEFT JOIN feedback f ON f.paper_id = c.paper_id
            WHERE i.topic_id = ? AND i.retired_on IS NULL
            GROUP BY i.id ORDER BY i.id
            """,
            (topic_id,),
        )]

    def insight_statements(self, insight_ids: Iterable[int]) -> dict[int, str]:
        """The statements of the given insights, merged or retired ones included."""
        ids = sorted(set(insight_ids))
        if not ids:
            return {}
        return dict(self.conn.execute(
            f"SELECT id, statement FROM insights WHERE id IN ({placeholders(ids)})", ids,
        ).fetchall())

    def active_insight_id(self, insight_id: int) -> int | None:
        """The active insight an insight id now stands for, following merges; None when it was retired."""
        seen = set()
        while insight_id not in seen:
            seen.add(insight_id)
            row = self.conn.execute(
                "SELECT merged_into, retired_on FROM insights WHERE id = ?", (insight_id,),
            ).fetchone()
            if row is None:
                return None
            if row["merged_into"] is None:
                return insight_id if row["retired_on"] is None else None
            insight_id = row["merged_into"]
        return None

    def add_insight(self, topic_id: str, statement: str, *, source: str, day: date) -> int:
        cursor = self.conn.execute(
            """
            INSERT INTO insights (topic_id, statement, source, created_on, last_seen)
            VALUES (?, ?, ?, ?, ?)
            """,
            (topic_id, statement, source, day.isoformat(), day.isoformat()),
        )
        return cursor.lastrowid

    def attach_card(self, paper_id: int, insight_id: int, *, seen_on: date, day: date) -> None:
        """Record that a read card supports an insight, and move the insight's `last_seen` up to `seen_on`."""
        self.conn.execute(
            "INSERT INTO insight_cards (paper_id, insight_id, added_on) VALUES (?, ?, ?)",
            (paper_id, insight_id, day.isoformat()),
        )
        self.conn.execute(
            "UPDATE insights SET last_seen = MAX(last_seen, ?) WHERE id = ?", (seen_on.isoformat(), insight_id),
        )

    def unlinked_read_cards(self, topic_id: str) -> list[dict[str, Any]]:
        """The topic's read cards that support no insight yet, in publication order.

        Keys: paper_id, run_date, insight_id, insight_relation and output (the stored screening output). A card is
        the topic's when screening placed it under the topic.
        """
        return [
            {**dict(row), "output": json.loads(row["output_json"])} for row in self.conn.execute(
                f"""
                SELECT s.paper_id, s.run_date, s.insight_id, s.insight_relation, s.output_json
                FROM screenings s
                JOIN feedback f ON f.paper_id = s.paper_id
                LEFT JOIN insight_cards c ON c.paper_id = s.paper_id
                WHERE s.topic_id = ? AND s.passed = 1 AND s.card_no IS NOT NULL AND {READ}
                    AND c.paper_id IS NULL
                ORDER BY s.run_date, s.card_no
                """,
                (topic_id,),
            )
        ]

    def insight_support(self, topic_id: str) -> dict[int, list[int]]:
        """The supporting paper ids of each active insight of the topic."""
        support: dict[int, list[int]] = {}
        for row in self.conn.execute(
            """
            SELECT c.insight_id, c.paper_id FROM insight_cards c JOIN insights i ON i.id = c.insight_id
            WHERE i.topic_id = ? AND i.retired_on IS NULL ORDER BY c.insight_id, c.paper_id
            """,
            (topic_id,),
        ):
            support.setdefault(row["insight_id"], []).append(row["paper_id"])
        return support

    def set_insight_facets(self, facets: Mapping[int, int | None]) -> None:
        self.conn.executemany(
            "UPDATE insights SET facet_id = ? WHERE id = ?", ((facet, insight) for insight, facet in facets.items()),
        )

    def merge_insights(self, keep: int, others: Iterable[int], statement: str, *, day: date) -> None:
        """Merge `others` into `keep`: their cards move to it, they are retired, and `keep` takes `statement`."""
        others = sorted(set(others) - {keep})
        with self.transaction() as conn:
            if others:
                marks = placeholders(others)
                conn.execute(f"UPDATE insight_cards SET insight_id = ? WHERE insight_id IN ({marks})", (keep, *others))
                conn.execute(
                    f"""
                    UPDATE insights SET last_seen = MAX(last_seen,
                        (SELECT MAX(last_seen) FROM insights WHERE id IN ({marks}))) WHERE id = ?
                    """,
                    (*others, keep),
                )
                conn.execute(
                    f"UPDATE insights SET merged_into = ?, retired_on = ? WHERE id IN ({marks})",
                    (keep, day.isoformat(), *others),
                )
            conn.execute(
                "UPDATE insights SET statement = ?, source = 'consolidation' WHERE id = ?", (statement, keep),
            )

    def consolidation(self, topic_id: str) -> tuple[str, str] | None:
        """(built_on, list_key) of the topic's last consolidation, or None."""
        row = self.conn.execute(
            "SELECT built_on, list_key FROM insight_consolidations WHERE topic_id = ?", (topic_id,),
        ).fetchone()
        return (row["built_on"], row["list_key"]) if row else None

    def save_consolidation(self, topic_id: str, *, day: date, list_key: str, usage: Mapping[str, int]) -> None:
        self.conn.execute(
            """
            INSERT INTO insight_consolidations (topic_id, built_on, list_key, calls, tokens_in, tokens_cached,
                tokens_out) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (topic_id) DO UPDATE SET built_on = excluded.built_on, list_key = excluded.list_key,
                calls = excluded.calls, tokens_in = excluded.tokens_in, tokens_cached = excluded.tokens_cached,
                tokens_out = excluded.tokens_out
            """,
            (topic_id, day.isoformat(), list_key, usage["calls"], usage["tokens_in"], usage["tokens_cached"],
             usage["tokens_out"]),
        )

    def labelled_screenings(self, topic_id: str, *, since: date) -> list[tuple[int, str, str]]:
        """(paper id, insight relation, run date) of the screenings since `since` that the topic's queue labelled
        against its insights and screening placed under the topic."""
        return [
            (row["paper_id"], row["insight_relation"], row["run_date"]) for row in self.conn.execute(
                """
                SELECT paper_id, insight_relation, run_date FROM screenings
                WHERE queue_topic = ? AND topic_id = ? AND insight_relation IS NOT NULL AND run_date >= ?
                ORDER BY run_date, paper_id
                """,
                (topic_id, topic_id, since.isoformat()),
            )
        ]

    def count_insight_variants(self, insight_id: int, *, since: date) -> int:
        """Cards published since `since` that extend the insight in a new setting (today's included)."""
        return self.conn.execute(
            """
            SELECT COUNT(*) FROM screenings
            WHERE insight_id = ? AND insight_relation = 'new_setting' AND passed = 1 AND run_date >= ?
            """,
            (insight_id, since.isoformat()),
        ).fetchone()[0]

    def facet_rest_marks(self, topic_id: str) -> list[tuple[int, str]]:
        """(paper id, marked at) of the topic's cards the reader marked "seen enough of this facet"."""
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

        Keys: paper_id, run_date, queue, queue_topic, title, url, quality, insight_id, insight_relation,
        insight_withheld, statement (the known insight it was matched to) and output (the stored screening output).
        """
        clauses, values = ["s.insight_withheld IS NOT NULL"], []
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
                SELECT s.paper_id, s.run_date, s.queue, s.queue_topic, p.title, p.url, s.quality, s.insight_id,
                       s.insight_relation, s.insight_withheld, i.statement, s.output_json
                FROM screenings s JOIN papers p ON p.id = s.paper_id
                LEFT JOIN insights i ON i.id = s.insight_id
                WHERE {' AND '.join(clauses)}
                ORDER BY s.run_date DESC, s.queue, s.queue_pos
                """,
                values,
            )
        ]


def _insight(row) -> Insight:
    return Insight(
        id=row["id"], topic_id=row["topic_id"], statement=row["statement"], source=row["source"],
        facet_id=row["facet_id"], created_on=row["created_on"], last_seen=row["last_seen"], support=row["support"],
        seen_enough=bool(row["seen_enough"]),
    )
