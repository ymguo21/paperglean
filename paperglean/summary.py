"""Read aggregate profile and reading statistics for the card page."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from paperglean.discovery import emerging_summary
from paperglean.membership import membership_status
from paperglean.paths import TOPIC_THEMES_FILE
from paperglean.profile import Profile
from paperglean.review import quality_alignment
from paperglean.sources.ingest import feed_errors
from paperglean.store.db import Database

def read_summary(
    db: Database, profile: Profile, gate_dir: Path, *, now: datetime | None = None,
) -> dict:
    now = datetime.now(UTC) if now is None else now
    active_topics = profile.active_topics
    topic_ids = tuple(topic.id for topic in active_topics)
    gates = {row["topic_id"]: row for row in membership_status(gate_dir)}
    # One transaction, so the counts come from one snapshot of the database.
    with db.transaction():
        rows = db.reading_counts_by_topic(topic_ids, (now - timedelta(days=7)).isoformat(), now.isoformat())
        pairs = db.quality_pairs()
        papers = db.count_pool_papers()
        last_run = db.last_daily_run()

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
            profile_id: {"prefer": list(lists.prefer), "avoid": list(lists.avoid)}
            for profile_id, lists in profile.quality_preferences.items()
        },
        "pool": {"papers": papers, "last_run": _last_run(last_run)},
        "discovery": emerging_summary(db, profile, gate_dir.parent / TOPIC_THEMES_FILE),
    }


def _last_run(row) -> dict | None:
    """The latest daily run, with the feeds whose collection failed (`arxiv_error` kept for arXiv)."""
    if row is None:
        return None
    run = {key: row[key] for key in ("date", "job", "status", "finished_at")}
    errors = feed_errors(json.loads(row["stats_json"] or "{}"))
    return {**run, "arxiv_error": errors.get("arxiv"), "feed_errors": errors}
