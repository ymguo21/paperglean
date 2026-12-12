"""Queries on the feedback table: ratings, read marks and deep reads on published cards."""

import re
import sqlite3
from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any

from paperglean.store.base import SHOWN_TOPIC, StoreBase
from paperglean.store.encoding import placeholders
from paperglean.store.records import Feedback

_FEEDBACK_COLUMNS = "interest, quality, note, read, read_at, deep_marked_at, deep_done_at"
# A card counts as rated once it has any Interest, Quality or note.
RATED_FILTER = "(f.interest IS NOT NULL OR f.quality IS NOT NULL OR f.note IS NOT NULL)"
# What the user's feedback on a card says about their interest, for the alias `f` of `feedback`.
# ENGAGED: rated Interest 4-5, or marked for deep reading without an Interest rating. An explicit
# rating always wins over a deep mark, so a deep-marked card rated 1-3 is not engaged.
# DISLIKED: rated Interest 1-2.
# Both are false (NULL) for a card without a feedback row, so wrap them in CASE in a SELECT list.
ENGAGED = "(f.interest >= 4 OR (f.interest IS NULL AND f.deep_marked_at IS NOT NULL))"
DISLIKED = "(f.interest <= 2)"


class CardNotFound(ValueError):
    """No published card matches the reference."""


def _feedback(row: sqlite3.Row) -> Feedback:
    return Feedback(**{**row, "read": bool(row["read"])})


class FeedbackQueries(StoreBase):
    """Feedback on cards and the reading views built on it."""

    def card_paper_id(self, ref: str) -> int:
        """Resolve a paper id or a `YYYY-MM-DD/N` card reference to a published card's paper id."""
        if re.fullmatch(r"[0-9]+", ref):
            condition, params = "paper_id = ?", (int(ref),)
        elif match := re.fullmatch(r"(\d{4}-\d{2}-\d{2})/([1-9][0-9]*)", ref):
            condition = "run_date = ? AND card_no = ?"
            params = (date.fromisoformat(match[1]).isoformat(), int(match[2]))
        else:
            raise ValueError("Pass a paper id or a card reference in YYYY-MM-DD/number format")
        if params[-1] > 2**63 - 1:
            raise CardNotFound(f"No card matches {ref}")
        row = self.conn.execute(
            f"SELECT paper_id FROM screenings WHERE card_no IS NOT NULL AND {condition}", params
        ).fetchone()
        if row is None:
            raise CardNotFound(f"No card matches {ref}")
        return row["paper_id"]

    def upsert_feedback(
        self, paper_id: int, values: Mapping[str, Any], *, now: str, keep_first: Iterable[str] = (),
        touch: bool,
    ) -> Feedback:
        """Write the given feedback columns and return the card's whole feedback.

        Columns in `keep_first` keep an existing non-null value. `updated_at` is set to `now` on a new row,
        and on an existing one only when `touch` is true.
        """
        keep_first = set(keep_first)
        updates = dict(values)
        replacements = {
            key: f"COALESCE(feedback.{key}, excluded.{key})" if key in keep_first else f"excluded.{key}"
            for key in updates
        }
        if touch:
            replacements["updated_at"] = "excluded.updated_at"
        updates["updated_at"] = now
        fields = ", ".join(updates)
        values_sql = ", ".join("?" for _ in updates)
        assignments = ", ".join(f"{key} = {value}" for key, value in replacements.items())
        row = self.conn.execute(
            f"""
            INSERT INTO feedback (paper_id, {fields}) VALUES (?, {values_sql})
            ON CONFLICT (paper_id) DO UPDATE SET {assignments}
            RETURNING {_FEEDBACK_COLUMNS}
            """,
            (paper_id, *updates.values()),
        ).fetchone()
        return _feedback(row)

    def set_deep_done(self, paper_id: int, now: str) -> Feedback | None:
        """Mark a deep read done; None when the card is not marked for deep reading."""
        row = self.conn.execute(
            f"""
            UPDATE feedback SET deep_done_at = ?
            WHERE paper_id = ? AND deep_marked_at IS NOT NULL
            RETURNING {_FEEDBACK_COLUMNS}
            """,
            (now, paper_id),
        ).fetchone()
        return _feedback(row) if row else None

    def deep_read_rows(self, marked_between: tuple[str, str] | None = None) -> list[dict[str, Any]]:
        """Cards marked for deep reading: pending ones, or those marked in a UTC timestamp range.

        Rows are ordered by mark time and have run_date, card_no, paper_id, output_json, the paper's title, url,
        arxiv_id, bucket, venue and paper_date, and deep_marked_at and deep_done_at.
        """
        query = """
            SELECT s.run_date, s.card_no, s.paper_id, s.output_json,
                   p.title, p.url, p.arxiv_id, p.bucket, p.venue, p.paper_date,
                   f.deep_marked_at, f.deep_done_at
            FROM feedback f JOIN screenings s USING (paper_id) JOIN papers p ON p.id = f.paper_id
            WHERE s.card_no IS NOT NULL AND f.deep_marked_at IS NOT NULL
        """
        if marked_between is None:
            query += " AND f.deep_done_at IS NULL"
            params = ()
        else:
            params = marked_between
            query += " AND f.deep_marked_at >= ? AND f.deep_marked_at < ?"
        return [dict(row) for row in self.conn.execute(query + " ORDER BY f.deep_marked_at, s.paper_id", params)]

    def interest_feedback(self, *, until: date) -> list[dict[str, Any]]:
        """Both paths' published Cards with feedback through `until`, by paper id.

        Rows have paper_id, run_date, path, topic (the Slot's Topic), read, interest and deep_marked.
        """
        return [
            {**row, "read": bool(row["read"]), "deep_marked": bool(row["deep_marked"])}
            for row in map(dict, self.conn.execute(
                """
                SELECT s.paper_id, s.run_date, s.path, s.queue_topic AS topic, f.read, f.interest,
                       f.deep_marked_at IS NOT NULL AS deep_marked
                FROM feedback f JOIN screenings s USING (paper_id)
                WHERE s.card_no IS NOT NULL AND s.run_date <= ?
                ORDER BY s.paper_id
                """, (until.isoformat(),),
            ))
        ]

    def engaged_outside_topics(self, topic_ids: tuple[str, ...], limit: int | None = None) -> list[dict[str, Any]]:
        """Published cards the user engaged with (`ENGAGED`) that are shown outside the given topics.

        A card counts when its shown topic (`SHOWN_TOPIC`: the topic it was moved to when that topic was first
        activated, else its Screening's) is null or not one of `topic_ids`, whichever path picked it. Rows are
        newest first (run date, then card number) and have paper_id, run_date, card_no, path, interest,
        deep_marked, screened_topic (the screening topic id, possibly an inactive one), suggested_topic,
        queue_topic, output_json, and the paper's title and url.
        """
        outside = f"{SHOWN_TOPIC} NOT IN ({placeholders(topic_ids)})" if topic_ids else "1"
        return [
            {**row, "deep_marked": bool(row["deep_marked"])}
            for row in map(dict, self.conn.execute(
                f"""
                SELECT s.paper_id, s.run_date, s.card_no, s.path, f.interest,
                       f.deep_marked_at IS NOT NULL AS deep_marked, s.topic_id AS screened_topic,
                       s.suggested_topic, s.queue_topic, s.output_json, p.title, p.url
                FROM feedback f JOIN screenings s USING (paper_id) JOIN papers p ON p.id = f.paper_id
                WHERE s.card_no IS NOT NULL AND {ENGAGED} AND ({SHOWN_TOPIC} IS NULL OR {outside})
                ORDER BY s.run_date DESC, s.card_no DESC
                LIMIT ?
                """,
                (*topic_ids, -1 if limit is None else limit),
            ))
        ]

    def screening_agreement(self) -> dict[str, dict[str, int]]:
        """Interest-path screenings by the topic they were screened for.

        Maps each topic to `screened` (all its Interest-path screenings, carded or not) and
        `mismatched` (those the screening LLM placed under another topic or none).
        """
        return {
            row["queue_topic"]: {"screened": row["screened"], "mismatched": row["mismatched"]}
            for row in self.conn.execute(
                """
                SELECT queue_topic, COUNT(*) AS screened,
                       SUM(CASE WHEN topic_id IS NULL OR topic_id != queue_topic THEN 1 ELSE 0 END) AS mismatched
                FROM screenings
                WHERE path = 'interest' AND queue_topic IS NOT NULL
                GROUP BY queue_topic
                """
            )
        }

    def interest_rated_cards(self) -> list[dict[str, Any]]:
        """Cards with an Interest rating, by paper id: paper_id, run_date, card_no, interest and title."""
        return [dict(row) for row in self.conn.execute(
            """
            SELECT s.paper_id, s.run_date, s.card_no, f.interest, p.title
            FROM feedback f JOIN screenings s USING (paper_id) JOIN papers p ON p.id = f.paper_id
            WHERE s.card_no IS NOT NULL AND f.interest IS NOT NULL ORDER BY s.paper_id
            """
        )]

    def reading_counts_by_topic(self, topic_ids: tuple[str, ...], since: str, until: str) -> list[dict[str, Any]]:
        """Card and feedback counts per active topic the cards are shown under (None for cards outside them).

        Each row has topic, cards, rated, read, deep_done, deep_pending, mean_interest and rated_last_7_days,
        the cards rated between the ISO timestamps `since` and `until`.
        """
        topic_expression = (
            f"CASE WHEN {SHOWN_TOPIC} IN ({placeholders(topic_ids)}) THEN {SHOWN_TOPIC} END" if topic_ids else "NULL"
        )
        return [dict(row) for row in self.conn.execute(
            f"""
            SELECT {topic_expression} AS topic, COUNT(*) AS cards,
                   SUM({RATED_FILTER}) AS rated,
                   SUM(COALESCE(f.read, 0)) AS read,
                   SUM(CASE WHEN f.deep_done_at IS NOT NULL THEN 1 ELSE 0 END) AS deep_done,
                   SUM(CASE WHEN f.deep_marked_at IS NOT NULL AND f.deep_done_at IS NULL THEN 1 ELSE 0 END) AS deep_pending,
                   AVG(f.interest) AS mean_interest,
                   SUM(CASE WHEN {RATED_FILTER}
                            AND julianday(f.updated_at) BETWEEN julianday(?) AND julianday(?)
                       THEN 1 ELSE 0 END) AS rated_last_7_days
            FROM screenings s LEFT JOIN feedback f USING (paper_id)
            WHERE s.card_no IS NOT NULL
            GROUP BY topic
            """,
            (*topic_ids, since, until),
        ).fetchall()]

    def quality_pairs(self) -> list[tuple[int, int]]:
        """(screening quality, user Quality) for every Quality-rated card."""
        return [tuple(row) for row in self.conn.execute(
            """
            SELECT s.quality, f.quality FROM screenings s JOIN feedback f USING (paper_id)
            WHERE s.card_no IS NOT NULL AND f.quality IS NOT NULL
            """
        )]
