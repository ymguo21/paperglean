"""Number and read cards directly from their persisted screenings."""

import json
from datetime import date, datetime
from zoneinfo import ZoneInfo

from paperglean.feedback import feedback_fields
from paperglean.models import Status
from paperglean.profile import Profile
from paperglean.store.db import Database
from paperglean.store.records import Feedback
from paperglean.why import WhyReader


def local_date(profile: Profile) -> date:
    return datetime.now(ZoneInfo(profile.schedule.timezone)).date()


def read_card_dates(db: Database) -> list[dict]:
    return db.card_dates()


def assign_card_numbers(db: Database, run_date: date) -> None:
    with db.transaction():
        next_number = db.next_card_number(run_date)
        for number, paper_id in enumerate(db.unnumbered_cards(run_date), start=next_number):
            db.set_card_number(paper_id, number)
            db.set_status(paper_id, Status.CARDED)


def read_cards(db: Database, profile: Profile, day: date, *, unread: bool = False) -> dict:
    date_key = day.isoformat()
    complete = db.daily_completed(day)
    payload = {"date": date_key, "status": "done" if complete or unread else "pending", "cards": []}
    if payload["status"] == "pending":
        return payload

    topics = {topic.id: topic.name for topic in profile.active_topics}
    reader = WhyReader(db, profile)
    for row in db.card_rows(None if unread else day):
        output = json.loads(row["output_json"])
        topic_id = row["topic_id"] if row["topic_id"] in topics else None
        gate_score = row["gate_score"]
        payload["cards"].append({
            "ref": f"{row['run_date']}/{row['card_no']}",
            "paper_id": row["paper_id"],
            "path": row["path"],
            "title": row["title"],
            "url": row["url"],
            "venue": row["venue"] or "arXiv",
            "decision": row["decision_type"],
            "rating_mean": row["rating_mean"],
            "date": row["paper_date"],
            "classification": output["classification"],
            "topic_id": topic_id,
            "topic": topics.get(topic_id, "Other"),
            **output["summary"],
            "interest": round(1 + 4 * gate_score, 1) if gate_score is not None else None,
            "quality": row["quality"],
            "reason": output["quality"]["reason"],
            "why": reader.why(row, output),
            "insight": _insight(row, output),
            "feedback": feedback_fields(Feedback(
                interest=row["feedback_interest"], quality=row["feedback_quality"],
                note=row["note"], read=bool(row["feedback_read"]), read_at=row["read_at"],
                deep_marked_at=row["deep_marked_at"], deep_done_at=row["deep_done_at"],
                seen_enough=row["seen_enough"], seen_enough_at=row["seen_enough_at"],
            )),
        })
    return payload


def _insight(row: dict, output: dict) -> dict | None:
    """The card's insight and, for a known insight in a new setting, which one it extends and what is new."""
    label = output.get("insight")
    if not label:
        return None
    extends = row.get("known_insight") if label["relation"] != "new" else None
    return {"relation": label["relation"], "statement": label["statement"], "extends": extends,
            "difference": label.get("difference", "")}
