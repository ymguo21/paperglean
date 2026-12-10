"""Queries on the screenings table: screening results and the cards published from them."""

import json
from datetime import date
from typing import Any

from paperglean.store.base import CHUNK, SHOWN_TOPIC, StoreBase
from paperglean.store.encoding import placeholders
from paperglean.store.feedback import DISLIKED, ENGAGED
from paperglean.store.research_map import PASSED_OVER

# A card counts as unread until its feedback row says otherwise.
UNREAD_FILTER = "COALESCE(f.read, 0) = 0"


class ScreeningQueries(StoreBase):
    """Screened candidates, card numbers, and the views built on them."""

    def insert_screening(
        self, *, paper_id: int, run_date: date, path: str, queue: str, queue_topic: str | None, queue_pos: int,
        gate_score: float | None, gate_topic_id: str | None, llm_model: str, profile_hash: str,
        output: dict[str, Any], quality: int, score_capped: bool, topic_id: str | None,
        suggested_topic: str | None, passed: bool, reject_reason: str | None, tokens_in: int, tokens_cached: int,
        tokens_out: int, selection: dict[str, Any] | None,
    ) -> None:
        """Store a candidate's screening; `output` and a nonempty `selection` are stored as JSON."""
        self.conn.execute(
            """
            INSERT INTO screenings (
                paper_id, run_date, path, queue, queue_topic, queue_pos, gate_score, gate_topic_id,
                llm_model, profile_hash, output_json, quality, score_capped, topic_id,
                suggested_topic, passed, reject_reason, tokens_in, tokens_cached, tokens_out, selection_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                paper_id, run_date.isoformat(), path, queue,
                queue_topic, queue_pos, gate_score, gate_topic_id, llm_model,
                profile_hash, json.dumps(output, ensure_ascii=False), quality,
                score_capped, topic_id, suggested_topic,
                passed, reject_reason, tokens_in, tokens_cached,
                tokens_out, json.dumps(selection, ensure_ascii=False) if selection else None,
            ),
        )

    def screening_counts(self, run_date: date) -> list[dict[str, Any]]:
        """A day's screenings per queue and topic.

        Each row has queue, queue_topic, screened, cards, rejected_negative, rejected_low_quality and adjacent: the
        passed Interest screenings whose topic is not the queue's (another topic or none), 0 for Explore. Membership
        decides for the cards the Interest loop (`coverage`) or Select (`select`) took, so they are never adjacent.
        """
        return [dict(row) for row in self.conn.execute(
            """
            SELECT queue, queue_topic, COUNT(*) AS screened, SUM(passed) AS cards,
                   SUM(reject_reason IS 'negative') AS rejected_negative,
                   SUM(reject_reason IS 'low_quality') AS rejected_low_quality,
                   SUM(path = 'interest' AND passed = 1 AND topic_id IS NOT queue_topic
                       AND COALESCE(json_extract(selection_json, '$.method'), '') NOT IN ('coverage', 'select'))
                       AS adjacent
            FROM screenings WHERE run_date = ? GROUP BY queue, queue_topic
            """, (run_date.isoformat(),),
        )]

    def screening_qualities(self, paper_ids) -> dict[int, int]:
        """The stored Quality score (1 to 5) of each paper that has a Screening."""
        ids = list(paper_ids)
        if not ids:
            return {}
        return {row[0]: row[1] for row in self.conn.execute(
            f"SELECT paper_id, quality FROM screenings WHERE paper_id IN ({placeholders(ids)})", ids,
        )}

    def screened_paper_ids(self) -> set[int]:
        return {row[0] for row in self.conn.execute("SELECT paper_id FROM screenings")}

    def explore_screened_paper_ids(self, until: date) -> set[int]:
        """Explore screenings through `until`, including papers that did not pass."""
        return {row[0] for row in self.conn.execute(
            "SELECT paper_id FROM screenings WHERE path = 'explore' AND run_date <= ?", (until.isoformat(),),
        )}

    def interest_placements(self) -> dict[int, tuple[str | None, str, str | None, str | None]]:
        """Paper id: (the topic its Screening placed it under, its queue, the paper's bucket and venue name) for every
        Interest-path screening."""
        return {
            row["paper_id"]: (row["topic_id"], row["queue"], row["bucket"], row["venue"]) for row in self.conn.execute(
                """
                SELECT s.paper_id, s.topic_id, s.queue, p.bucket, p.venue
                FROM screenings s JOIN papers p ON p.id = s.paper_id WHERE s.path = 'interest'
                """,
            )
        }

    def covering_cards(self, *, after: date | None, until: date) -> list[int]:
        """Passed Screenings of either path, dated after `after` and through `until`, oldest first."""
        query = "SELECT paper_id FROM screenings WHERE passed = 1 AND run_date <= ?"
        params: tuple = (until.isoformat(),)
        if after is not None:
            query += " AND run_date > ?"
            params += (after.isoformat(),)
        return [row[0] for row in self.conn.execute(query + " ORDER BY run_date, paper_id", params)]

    def low_quality_rejections(self, *, after: date | None, until: date) -> list[dict[str, Any]]:
        """Screenings rejected for low Quality, dated after `after` and through `until`, whose paper is still
        `rejected`: paper_id, run_date, path, queue and output_json, oldest first."""
        query = """
            SELECT s.paper_id, s.run_date, s.path, s.queue, s.output_json
            FROM screenings s JOIN papers p ON p.id = s.paper_id
            WHERE s.passed = 0 AND s.reject_reason = 'low_quality' AND p.status = 'rejected' AND s.run_date <= ?
        """
        params: tuple = (until.isoformat(),)
        if after is not None:
            query += " AND s.run_date > ?"
            params += (after.isoformat(),)
        return [dict(row) for row in self.conn.execute(query + " ORDER BY s.run_date, s.paper_id", params)]

    def window_screenings(self, *, after: date | None, until: date) -> list[dict[str, Any]]:
        """Screenings dated after `after` and through `until`, oldest first: paper_id, title, the paper's bucket and
        venue, run_date, path, queue, passed, reject_reason, quality, card_no, output_json and selection_json."""
        query = """
            SELECT s.paper_id, p.title, p.bucket, p.venue, s.run_date, s.path, s.queue, s.passed, s.reject_reason,
                   s.quality, s.card_no, s.output_json, s.selection_json
            FROM screenings s JOIN papers p ON p.id = s.paper_id WHERE s.run_date <= ?
        """
        params: tuple = (until.isoformat(),)
        if after is not None:
            query += " AND s.run_date > ?"
            params += (after.isoformat(),)
        return [dict(row) for row in self.conn.execute(query + " ORDER BY s.run_date, s.paper_id", params)]

    def pass_screening(self, paper_id: int) -> None:
        """Turn a rejected Screening into a passed one, to be numbered as a Card (`regate_rejections`)."""
        self.conn.execute(
            "UPDATE screenings SET passed = 1, reject_reason = NULL WHERE paper_id = ? AND passed = 0", (paper_id,),
        )

    def card_refs(self, paper_ids) -> dict[int, str]:
        """Each numbered Card's ref `YYYY-MM-DD/N`, by paper id."""
        ids = list(paper_ids)
        if not ids:
            return {}
        return {row[0]: f"{row[1]}/{row[2]}" for row in self.conn.execute(
            f"SELECT paper_id, run_date, card_no FROM screenings WHERE card_no IS NOT NULL "
            f"AND paper_id IN ({placeholders(ids)})", ids,
        )}

    def map_card_rows(self, paper_ids: list[int]) -> dict[int, dict[str, Any]]:
        """The passed screenings and the reader's feedback on them (ratings, note, read mark) needed for the map."""
        cards = {}
        for start in range(0, len(paper_ids), CHUNK):
            ids = paper_ids[start:start + CHUNK]
            cards.update((row["paper_id"], dict(row)) for row in self.conn.execute(
                f"""
                SELECT s.paper_id, {SHOWN_TOPIC} AS topic_id, s.path, s.run_date, s.card_no, s.quality,
                       f.interest, f.quality AS reader_quality, f.note, COALESCE(f.read, 0) AS read
                FROM screenings s LEFT JOIN feedback f USING (paper_id)
                WHERE s.passed = 1 AND s.paper_id IN ({placeholders(ids)})
                """, ids,
            ))
        return cards

    def other_cards(self, topic_ids: tuple[str, ...]) -> list[int]:
        """Passed Screenings shown as Other: their shown topic (`SHOWN_TOPIC`) is none of `topic_ids`, oldest first."""
        outside = f"{SHOWN_TOPIC} NOT IN ({placeholders(topic_ids)})" if topic_ids else "1"
        return [row[0] for row in self.conn.execute(
            f"""
            SELECT s.paper_id FROM screenings s WHERE s.passed = 1 AND ({SHOWN_TOPIC} IS NULL OR {outside})
            ORDER BY s.run_date, s.paper_id
            """, topic_ids,
        )]

    def relabel_cards(self, paper_ids: list[int], topic_id: str) -> None:
        """Show these Cards under `topic_id`; their Screening's own topic stays as it was."""
        self.conn.executemany(
            "UPDATE screenings SET relabeled_topic = ? WHERE paper_id = ?", [(topic_id, key) for key in paper_ids],
        )

    def activated_topics(self) -> set[str]:
        """Every topic recorded as activated (`topic_activations`)."""
        return {row[0] for row in self.conn.execute("SELECT topic_id FROM topic_activations")}

    def record_activation(self, topic_id: str, run_date: date, relabeled: int) -> None:
        """Record a topic's first activation and how many Cards it moved."""
        self.conn.execute(
            "INSERT INTO topic_activations (topic_id, activated_on, relabeled) VALUES (?, ?, ?)",
            (topic_id, run_date.isoformat(), relabeled),
        )

    def next_card_number(self, run_date: date) -> int:
        return self.conn.execute(
            "SELECT COALESCE(MAX(card_no), 0) + 1 FROM screenings WHERE run_date = ?", (run_date.isoformat(),)
        ).fetchone()[0]

    def unnumbered_cards(self, run_date: date) -> list[int]:
        """Paper ids of a day's passed screenings without a card number, in card order."""
        return [row["paper_id"] for row in self.conn.execute(
            """
            SELECT paper_id FROM screenings WHERE run_date = ? AND passed = 1 AND card_no IS NULL
            ORDER BY path DESC, CASE WHEN path = 'interest' THEN quality END DESC,
                     (queue = 'interest.arxiv') DESC, queue, queue_pos, paper_id
            """,
            (run_date.isoformat(),),
        ).fetchall()]

    def set_card_number(self, paper_id: int, card_no: int) -> None:
        self.conn.execute("UPDATE screenings SET card_no = ? WHERE paper_id = ?", (card_no, paper_id))

    def card_dates(self) -> list[dict[str, Any]]:
        """Rows of date, count, read and unread for each day with cards, newest first."""
        return [dict(row) for row in self.conn.execute(f"""
            SELECT s.run_date AS date, COUNT(*) AS count,
                   SUM(COALESCE(f.read, 0)) AS read,
                   SUM({UNREAD_FILTER}) AS unread
            FROM screenings s LEFT JOIN feedback f ON f.paper_id = s.paper_id
            WHERE s.card_no IS NOT NULL
            GROUP BY s.run_date ORDER BY s.run_date DESC
        """)]

    def card_rows(self, run_date: date | None) -> list[dict[str, Any]]:
        """Published cards of one day, or every unread card when `run_date` is None, newest first.

        Each row has every screenings column; the paper's title, url, venue, paper_date, decision_type and
        rating_mean; and feedback_interest, feedback_quality, note, feedback_read, read_at, deep_marked_at
        and deep_done_at.
        """
        query = """
            SELECT s.*, p.title, p.url, p.venue, p.paper_date, p.decision_type, p.rating_mean,
                   f.interest AS feedback_interest, f.quality AS feedback_quality, f.note,
                   COALESCE(f.read, 0) AS feedback_read, f.read_at, f.deep_marked_at, f.deep_done_at
            FROM screenings s JOIN papers p ON p.id = s.paper_id
            LEFT JOIN feedback f ON f.paper_id = s.paper_id
            WHERE s.card_no IS NOT NULL
        """
        if run_date is None:
            query += f" AND {UNREAD_FILTER}"
            params = ()
        else:
            query += " AND s.run_date = ?"
            params = (run_date.isoformat(),)
        return [dict(row) for row in self.conn.execute(query + " ORDER BY s.run_date DESC, s.card_no", params)]

    def card_screening(self, paper_id: int) -> tuple[str | None, str] | None:
        """A screened paper's (topic_id, output_json)."""
        row = self.conn.execute(
            "SELECT topic_id, output_json FROM screenings WHERE paper_id = ?", (paper_id,)
        ).fetchone()
        return (row["topic_id"], row["output_json"]) if row else None

    def quality_rated_cards(self) -> list[dict[str, Any]]:
        """Cards with a Quality rating, newest first.

        Each row has every screenings column; the paper's title, url, paper_date, bucket, venue, venue_year and
        rating_mean; and the feedback's interest, user_quality and note.
        """
        return [dict(row) for row in self.conn.execute(
            """
            SELECT s.*, p.title, p.url, p.paper_date, p.bucket, p.venue, p.venue_year, p.rating_mean,
                   f.interest, f.quality AS user_quality, f.note
            FROM feedback f JOIN screenings s USING (paper_id) JOIN papers p ON p.id = s.paper_id
            WHERE s.card_no IS NOT NULL AND f.quality IS NOT NULL
            ORDER BY s.run_date DESC, s.card_no
            """
        )]

    def count_capped_screenings(self, first_day: str, last_day: str) -> int:
        """Screenings whose score was capped for major concerns between two ISO dates, inclusive."""
        return self.conn.execute(
            "SELECT COUNT(*) FROM screenings WHERE score_capped = 1 AND run_date BETWEEN ? AND ?",
            (first_day, last_day),
        ).fetchone()[0]

    def explore_gate_observations(self, *, passed_over: bool = False) -> list[tuple[int, float]]:
        """(engaged, gate score) for Explore cards with a gate score that were engaged or disliked.

        Positives are `ENGAGED` cards and negatives `DISLIKED` ones; with `passed_over`, `PASSED_OVER` cards
        (marked read, neither engaged nor disliked) are negatives too.
        """
        negatives = f"COALESCE({DISLIKED}, 0)" + (f" OR {PASSED_OVER}" if passed_over else "")
        return [(row["liked"], row["gate_score"]) for row in self.conn.execute(
            f"""
            SELECT CASE WHEN {ENGAGED} THEN 1 ELSE 0 END AS liked, s.gate_score
            FROM feedback f JOIN screenings s USING (paper_id)
            WHERE s.path = 'explore' AND s.gate_score IS NOT NULL
              AND (COALESCE({ENGAGED}, 0) OR {negatives})
            """
        ).fetchall()]

    def explore_ratings(
        self, *, passed_over: bool = False,
    ) -> list[tuple[str, str | None, str | None, str | None, bool]]:
        """(selection method, cluster kind, cluster map kind, tier, engaged) for every Explore card the user responded to.

        The kind is the prior the cluster was drawn with (adjacent or far; the near-or-far draw on cards picked
        before interest tiers), the map kind the cluster's own (core, adjacent or far; None on cards picked before
        it was recorded) and the tier the interest tier the pick came from (high, medium or low; None on cards picked
        before tiers).

        A card counts once it has an Interest rating or is engaged (a deep mark without a rating); with
        `passed_over`, a card that is only marked read counts too. It is engaged by `ENGAGED`.
        """
        responded = f"f.interest IS NOT NULL OR COALESCE({ENGAGED}, 0)" + (" OR f.read = 1" if passed_over else "")
        return [
            (row["method"], row["kind"], row["map_kind"], row["tier"], bool(row["engaged"]))
            for row in self.conn.execute(
                f"""
                SELECT COALESCE(json_extract(s.selection_json, '$.method'), 'random') AS method,
                       json_extract(s.selection_json, '$.cluster.kind') AS kind,
                       COALESCE(json_extract(s.selection_json, '$.cluster.map_kind'),
                                json_extract(s.selection_json, '$.cluster_kind')) AS map_kind,
                       COALESCE(json_extract(s.selection_json, '$.cluster.tier'),
                                json_extract(s.selection_json, '$.tier')) AS tier,
                       CASE WHEN {ENGAGED} THEN 1 ELSE 0 END AS engaged
                FROM screenings s JOIN feedback f USING (paper_id)
                WHERE s.path = 'explore' AND s.card_no IS NOT NULL
                  AND ({responded})
                """
            )
        ]

    def card_cluster_ids(self, run_date: date) -> list[int]:
        """Distinct Explore Clusters recorded in a day's passed Screenings."""
        return [
            row[0] for row in self.conn.execute(
                """
                SELECT DISTINCT COALESCE(json_extract(selection_json, '$.cluster_id'),
                                         json_extract(selection_json, '$.cluster.id')) AS cluster_id
                FROM screenings WHERE run_date = ? AND passed = 1 AND path = 'explore' AND cluster_id IS NOT NULL
                """, (run_date.isoformat(),),
            )
        ]
