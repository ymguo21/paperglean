"""Queries on the screenings table: screening results and the cards published from them."""

import json
from datetime import date
from typing import Any

from paperglean.store.base import StoreBase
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
        tokens_out: int, selection: dict[str, Any] | None, insight_id: int | None = None,
        insight_relation: str | None = None, insight_withheld: str | None = None,
    ) -> None:
        """Store a candidate's screening; `output` and a nonempty `selection` are stored as JSON.

        `insight_relation` is the screening's label against the topic's known insights (`new`, `new_setting`,
        `repeat`), `insight_id` the known insight it names, and `insight_withheld` why it was withheld, if it was.
        """
        self.conn.execute(
            """
            INSERT INTO screenings (
                paper_id, run_date, path, queue, queue_topic, queue_pos, gate_score, gate_topic_id,
                llm_model, profile_hash, output_json, quality, score_capped, topic_id,
                suggested_topic, passed, reject_reason, tokens_in, tokens_cached, tokens_out, selection_json,
                insight_id, insight_relation, insight_withheld
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                paper_id, run_date.isoformat(), path, queue,
                queue_topic, queue_pos, gate_score, gate_topic_id, llm_model,
                profile_hash, json.dumps(output, ensure_ascii=False), quality,
                score_capped, topic_id, suggested_topic,
                passed, reject_reason, tokens_in, tokens_cached,
                tokens_out, json.dumps(selection, ensure_ascii=False) if selection else None,
                insight_id, insight_relation, insight_withheld,
            ),
        )

    def screening_counts(self, run_date: date) -> list[dict[str, Any]]:
        """A day's screenings per queue and topic.

        Each row has queue, queue_topic, screened, cards, rejected_negative, rejected_low_quality, rejected_repeat
        (withheld for what the reader already knows) and adjacent: the passed Interest screenings whose topic is not
        the queue's (another topic or none), 0 for Explore.
        """
        return [dict(row) for row in self.conn.execute(
            """
            SELECT queue, queue_topic, COUNT(*) AS screened, SUM(passed) AS cards,
                   SUM(reject_reason IS 'negative') AS rejected_negative,
                   SUM(reject_reason IS 'low_quality') AS rejected_low_quality,
                   SUM(reject_reason IS 'repeat') AS rejected_repeat,
                   SUM(path = 'interest' AND passed = 1 AND topic_id IS NOT queue_topic) AS adjacent
            FROM screenings WHERE run_date = ? GROUP BY queue, queue_topic
            """, (run_date.isoformat(),),
        )]

    def topic_cards(
        self, topic_id: str, *, since: date, until: date,
    ) -> list[tuple[int, bool, dict[str, Any] | None]]:
        """(paper id, placed under the topic, facet evidence) of the topic's cards on run dates `since` to `until`,
        newest first.

        A topic's cards are the passed screenings placed under the topic, from any path, and the passed Interest
        screenings its queue picked (adjacent cards included, which screening placed elsewhere). The facet evidence
        is the `facet` entry of the selection its queue stored, or None (another queue, or picked before facets
        existed). Cards of the current run count before they are numbered.
        """
        return [
            (row["paper_id"], bool(row["on_topic"]), row["facet"] and json.loads(row["facet"]))
            for row in self.conn.execute(
                """
                SELECT paper_id, COALESCE(topic_id = ?, 0) AS on_topic,
                    CASE WHEN path = 'interest' AND queue_topic = ? THEN json_extract(selection_json, '$.facet') END
                        AS facet
                FROM screenings
                WHERE passed = 1 AND run_date BETWEEN ? AND ?
                    AND (topic_id = ? OR (path = 'interest' AND queue_topic = ?))
                ORDER BY run_date DESC, card_no IS NULL DESC, card_no DESC, paper_id DESC
                """,
                (topic_id, topic_id, since.isoformat(), until.isoformat(), topic_id, topic_id),
            )
        ]

    def on_topic_cards(self, topic_id: str, limit: int) -> list[int]:
        """Paper ids of the topic's last `limit` on-topic cards (screening placed them under it), newest first."""
        return [
            row["paper_id"] for row in self.conn.execute(
                """
                SELECT paper_id FROM screenings WHERE passed = 1 AND topic_id = ?
                ORDER BY run_date DESC, card_no IS NULL DESC, card_no DESC, paper_id DESC LIMIT ?
                """,
                (topic_id, limit),
            )
        ]

    def screened_paper_ids(self) -> set[int]:
        return {row[0] for row in self.conn.execute("SELECT paper_id FROM screenings")}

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
        rating_mean; feedback_interest, feedback_quality, note, feedback_read, read_at, deep_marked_at,
        deep_done_at, seen_enough and seen_enough_at; and known_insight, the statement of the insight it was matched
        to.
        """
        query = """
            SELECT s.*, p.title, p.url, p.venue, p.paper_date, p.decision_type, p.rating_mean,
                   f.interest AS feedback_interest, f.quality AS feedback_quality, f.note,
                   COALESCE(f.read, 0) AS feedback_read, f.read_at, f.deep_marked_at, f.deep_done_at,
                   f.seen_enough, f.seen_enough_at, i.statement AS known_insight
            FROM screenings s JOIN papers p ON p.id = s.paper_id
            LEFT JOIN feedback f ON f.paper_id = s.paper_id
            LEFT JOIN insights i ON i.id = s.insight_id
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

    def quality_threshold_effect(self, threshold: int) -> dict[str, int]:
        """How many past cards a quality threshold would have published, dropped (`fewer`) and added (`more`)."""
        return dict(self.conn.execute(
            """
            SELECT COUNT(card_no) AS published,
                   COALESCE(SUM(card_no IS NOT NULL AND quality < ?), 0) AS fewer,
                   COALESCE(SUM(reject_reason = 'low_quality' AND quality >= ?), 0) AS more
            FROM screenings
            """, (threshold, threshold),
        ).fetchone())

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

    def explore_ratings(self, *, passed_over: bool = False) -> list[tuple[str, str | None, bool]]:
        """(selection method, cluster kind, engaged) for every Explore card the user responded to.

        A card counts once it has an Interest rating or is engaged (a deep mark without a rating); with
        `passed_over`, a card that is only marked read counts too. It is engaged by `ENGAGED`.
        """
        responded = f"f.interest IS NOT NULL OR COALESCE({ENGAGED}, 0)" + (" OR f.read = 1" if passed_over else "")
        return [(row["method"], row["kind"], bool(row["engaged"])) for row in self.conn.execute(
            f"""
            SELECT COALESCE(json_extract(s.selection_json, '$.method'), 'random') AS method,
                   json_extract(s.selection_json, '$.cluster.kind') AS kind,
                   CASE WHEN {ENGAGED} THEN 1 ELSE 0 END AS engaged
            FROM screenings s JOIN feedback f USING (paper_id)
            WHERE s.path = 'explore' AND s.card_no IS NOT NULL
              AND ({responded})
            """
        )]

    def card_cluster_ids(self, run_date: date) -> list[int]:
        """Distinct Explore clusters recorded in a day's passed screenings."""
        return [
            row[0] for row in self.conn.execute(
                """
                SELECT DISTINCT json_extract(selection_json, '$.cluster.id') FROM screenings
                WHERE run_date = ? AND passed = 1
                AND json_extract(selection_json, '$.cluster.id') IS NOT NULL
                """, (run_date.isoformat(),),
            )
        ]
