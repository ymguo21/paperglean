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
            "feedback": feedback_fields(Feedback(
                interest=row["feedback_interest"], quality=row["feedback_quality"],
                note=row["note"], read=bool(row["feedback_read"]), read_at=row["read_at"],
                deep_marked_at=row["deep_marked_at"], deep_done_at=row["deep_done_at"],
            )),
        })
    return payload


def print_cards(cards: list[dict]) -> None:
    for card in cards:
        label = "Explore · " if card["path"] == "explore" else ""
        if card["why"]["screening"]["adjacent"]:
            label = "Adjacent · "
        interest = "—" if card["interest"] is None else f"{card['interest']:.1f}"
        print(f"{card['ref']}  {label}{card['title']}  [{interest} interest, {card['quality']} quality]")
        print(f"  {card['gist']}")
        print(f"  {card['venue']} · {card['date']} · {card['classification']} · {card['topic']}")
        print(f"  {card['url']}\n  {card['problem']}\n  {card['idea']}\n  {card['contribution']}")
        print(f"  Quality reason: {' '.join(card['reason'].splitlines())}")
        print(f"  Why: {why_line(card['why'])}")


def why_line(why: dict) -> str:
    """Condense a card's recommendation reasons into one line."""
    parts = []
    if why["method"] == "interest" and why["topics"]:
        topic = why["topics"][0]
        rank = f" #{topic['rank']} of {why['pool']}" if topic["rank"] and why["pool"] else ""
        parts.append(f"{topic['name']}{rank}")
    elif why["cluster"]:
        cluster = why["cluster"]
        name = cluster["label"] or ", ".join(cluster["keywords"][:3]) or f"cluster {cluster['id']}"
        near = ""
        if cluster["kind"] == "adjacent" and cluster["near_topics"]:
            near = f" near {', '.join(cluster['near_topics'])}"
        # Cards recorded before kinds came from gate scores have no share.
        share = cluster.get("interest_share")
        fits = f" ({share:.0%} of its papers fit your topics)" if share is not None else ""
        parts.append(f"Explore {cluster['kind']} cluster \"{name}\"{near}{fits}")
    else:
        parts.append("Explore pick from the newest papers")
    for neighbor in why["neighbors"][:1]:
        source = "seed" if neighbor["kind"] == "seed" else f"rated {neighbor['interest']}"
        parts.append(f"closest: {neighbor['title']} ({source}, {neighbor['similarity']:.2f})")
    screening = why["screening"]
    if screening["adjacent"]:
        placed = f"under {screening['topic']}" if screening["topic_id"] else "outside your topics"
        parts.append(f"adjacent: from {screening['queue_topic']}'s queue, screening placed it {placed}")
    return "; ".join(parts)
