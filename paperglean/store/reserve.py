"""Queries on the Reserve: each topic's screened Members, and when each was shown as a card.

A Member enters the Reserve when the read stage screens it; its Screening stays in `screenings` (path `interest`,
`passed = 0`, no card number). When Select takes it for a card, the Screening moves to the card's date, gets
`passed = 1` and its selection record, and the Reserve row gets `shown_on`. Rows are never deleted.
"""

import json
from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any

from paperglean.store.base import StoreBase


class ReserveQueries(StoreBase):
    """The Reserve and the Interest cards selected from it."""

    def add_to_reserve(self, paper_id: int, *, topic_id: str, venue: str, membership: float, read_on: date) -> None:
        self.conn.execute(
            "INSERT INTO reserve (paper_id, topic_id, venue, membership, read_on) VALUES (?, ?, ?, ?, ?)",
            (paper_id, topic_id, venue, membership, read_on.isoformat()),
        )

    def reserve_rows(self, topic_id: str | None = None) -> list[dict[str, Any]]:
        """The Reserve: rows not shown yet (of one topic, or all), oldest read first.

        Keys: paper_id, topic_id, venue, membership, read_on, and the Screening's quality, negative_hits (a list) and
        topic_id it placed the paper under (`screened_topic`).
        """
        query = """
            SELECT r.paper_id, r.topic_id, r.venue, r.membership, r.read_on, s.quality, s.topic_id AS screened_topic,
                   s.output_json
            FROM reserve r JOIN screenings s ON s.paper_id = r.paper_id
            WHERE r.shown_on IS NULL
        """
        params: tuple = ()
        if topic_id is not None:
            query += " AND r.topic_id = ?"
            params = (topic_id,)
        rows = []
        for row in self.conn.execute(query + " ORDER BY r.read_on, r.paper_id", params):
            entry = {key: row[key] for key in row.keys() if key != "output_json"}
            entry["negative_hits"] = json.loads(row["output_json"]).get("negative_hits") or []
            rows.append(entry)
        return rows

    def rehome_reserve(self, topics: Mapping[int, tuple[str, float]]) -> int:
        """Move unshown rows, and their Screenings, to the topic each paper is a Member of now (`topics`: paper id:
        (topic, probability)).

        Rows of papers that are no longer a Member of any topic keep their topic; Select skips them. Returns how many
        rows moved.
        """
        moved = 0
        for row in self.conn.execute("SELECT paper_id, topic_id FROM reserve WHERE shown_on IS NULL").fetchall():
            current = topics.get(row["paper_id"])
            if current is not None and current[0] != row["topic_id"]:
                self.conn.execute(
                    "UPDATE reserve SET topic_id = ?, membership = ? WHERE paper_id = ?",
                    (current[0], current[1], row["paper_id"]),
                )
                # The Screening follows, so the card is the new topic's when Select takes it.
                self.conn.execute(
                    "UPDATE screenings SET queue_topic = ?, gate_topic_id = ?, gate_score = ? WHERE paper_id = ?",
                    (current[0], current[0], current[1], row["paper_id"]),
                )
                moved += 1
        return moved

    def reserve_placements(self) -> dict[int, tuple[str | None, str]]:
        """Paper id: (the topic its Screening placed it under, its venue) for every paper the read stage read, shown or
        not."""
        return {
            row["paper_id"]: (row["topic_id"], row["venue"]) for row in self.conn.execute(
                "SELECT r.paper_id, s.topic_id, r.venue FROM reserve r JOIN screenings s ON s.paper_id = r.paper_id",
            )
        }

    def reserve_paper_ids(self) -> set[int]:
        return {row[0] for row in self.conn.execute("SELECT paper_id FROM reserve")}

    def select_from_reserve(
        self, paper_id: int, *, day: date, queue_pos: int, selection: dict[str, Any],
    ) -> None:
        """Make a Reserve paper today's card: its Screening moves to `day`, passes and records its selection."""
        self.conn.execute(
            """UPDATE screenings SET run_date = ?, passed = 1, queue_pos = ?, selection_json = ?
               WHERE paper_id = ? AND card_no IS NULL""",
            (day.isoformat(), queue_pos, json.dumps(selection, ensure_ascii=False), paper_id),
        )
        self.conn.execute("UPDATE reserve SET shown_on = ? WHERE paper_id = ?", (day.isoformat(), paper_id))

    def selected_counts(self, day: date) -> dict[tuple[str, str], int]:
        """(topic, venue): cards selected from the Reserve on `day`, by every run of the day."""
        return {
            (row[0], row[1]): row[2] for row in self.conn.execute(
                "SELECT topic_id, venue, COUNT(*) FROM reserve WHERE shown_on = ? GROUP BY topic_id, venue",
                (day.isoformat(),),
            )
        }

    def reserve_slot_sizes(self) -> dict[tuple[str, str], int]:
        """(topic, venue): rows not shown yet."""
        return {
            (row[0], row[1]): row[2] for row in self.conn.execute(
                "SELECT topic_id, venue, COUNT(*) FROM reserve WHERE shown_on IS NULL GROUP BY topic_id, venue",
            )
        }

    def reserve_sizes(self) -> dict[str, int]:
        """Topic: rows not shown yet."""
        return dict(self.conn.execute(
            "SELECT topic_id, COUNT(*) FROM reserve WHERE shown_on IS NULL GROUP BY topic_id",
        ).fetchall())

    def topic_card_ids(self, topic_ids: Iterable[str]) -> dict[str, list[int]]:
        """Each topic's published Interest cards (paper ids), oldest first."""
        cards: dict[str, list[int]] = {topic_id: [] for topic_id in topic_ids}
        for row in self.conn.execute(
            """SELECT paper_id, queue_topic FROM screenings
               WHERE path = 'interest' AND card_no IS NOT NULL ORDER BY run_date, card_no""",
        ):
            if row["queue_topic"] in cards:
                cards[row["queue_topic"]].append(row["paper_id"])
        return cards
