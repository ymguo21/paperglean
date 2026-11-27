"""Read aggregate profile and reading statistics for the card page."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from paperglean.discovery import emerging_summary
from paperglean.gate import gate_status
from paperglean.profile import Profile
from paperglean.review import quality_alignment
from paperglean.sources.ingest import feed_errors
from paperglean.store.db import Database

RATED_FILTER = "(f.interest IS NOT NULL OR f.quality IS NOT NULL OR f.note IS NOT NULL)"


def read_summary(
    db: Database, profile: Profile, gate_dir: Path, *, now: datetime | None = None,
) -> dict:
    now = datetime.now(UTC) if now is None else now
    active_topics = profile.active_topics
    topic_ids = tuple(topic.id for topic in active_topics)
    gates = {row["topic_id"]: row for row in gate_status(gate_dir)}
    placeholders = ", ".join("?" for _ in topic_ids)
    topic_expression = f"CASE WHEN s.topic_id IN ({placeholders}) THEN s.topic_id END" if topic_ids else "NULL"
    with db.transaction() as conn:
        rows = conn.execute(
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
            (*topic_ids, (now - timedelta(days=7)).isoformat(), now.isoformat()),
        ).fetchall()
        pairs = [tuple(row) for row in conn.execute(
            """
            SELECT s.quality, f.quality FROM screenings s JOIN feedback f USING (paper_id)
            WHERE s.card_no IS NOT NULL AND f.quality IS NOT NULL
            """
        )]
        papers = conn.execute("SELECT COUNT(*) FROM papers WHERE status = 'embedded' AND seed_only = 0").fetchone()[0]
        last_run = conn.execute(
            """
            SELECT COALESCE(json_extract(stats_json, '$.run_date'), substr(started_at, 1, 10)) AS date,
                   job, status, finished_at, stats_json
            FROM runs WHERE job IN ('daily', 'extra') ORDER BY id DESC LIMIT 1
            """
        ).fetchone()

    counts = {
        row["topic"]: {key: row[key] for key in ("cards", "rated", "read", "mean_interest")} for row in rows
    }
    empty = {"cards": 0, "rated": 0, "read": 0, "mean_interest": None}
    cards = sum(row["cards"] for row in rows)
    rated = sum(row["rated"] for row in rows)
    read = sum(row["read"] for row in rows)
    return {
        "paths": profile.paths,
        "reading": {
            "cards": cards, "rated": rated, "read": read, "unread": cards - read,
            "deep_done": sum(row["deep_done"] for row in rows),
            "deep_pending": sum(row["deep_pending"] for row in rows),
            "rated_last_7_days": sum(row["rated_last_7_days"] for row in rows),
        },
        "topics": [
            {
                "id": topic.id, "name": topic.name, **counts.get(topic.id, empty),
                "seeds_ok": gates.get(topic.id, {}).get("seeds_ok"),
                "seeds_missing": gates.get(topic.id, {}).get("seeds_missing"),
            }
            for topic in active_topics
        ],
        "other": counts.get(None, empty),
        "quality_alignment": quality_alignment(pairs),
        "preferences": {
            "prefer": list(profile.quality_preferences.prefer), "avoid": list(profile.quality_preferences.avoid),
        },
        "pool": {"papers": papers, "last_run": _last_run(last_run)},
        "discovery": emerging_summary(db, profile),
    }


def _last_run(row) -> dict | None:
    """The latest daily run, with the feeds whose collection failed (`arxiv_error` kept for arXiv)."""
    if row is None:
        return None
    run = {key: row[key] for key in ("date", "job", "status", "finished_at")}
    errors = feed_errors(json.loads(row["stats_json"] or "{}"))
    return {**run, "arxiv_error": errors.get("arxiv"), "feed_errors": errors}
