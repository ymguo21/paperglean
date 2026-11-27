"""Number and read cards directly from their persisted screenings."""

import json
from datetime import date, datetime
from zoneinfo import ZoneInfo

from paperglean.feedback import UNREAD_FILTER, feedback_fields
from paperglean.models import Status
from paperglean.profile import Profile
from paperglean.store.db import Database
from paperglean.why import WhyReader


def local_date(profile: Profile) -> date:
    return datetime.now(ZoneInfo(profile.schedule.timezone)).date()


def read_card_dates(db: Database) -> list[dict]:
    rows = db.conn.execute(f"""
        SELECT s.run_date AS date, COUNT(*) AS count,
               SUM(COALESCE(f.read, 0)) AS read,
               SUM({UNREAD_FILTER}) AS unread
        FROM screenings s LEFT JOIN feedback f ON f.paper_id = s.paper_id
        WHERE s.card_no IS NOT NULL
        GROUP BY s.run_date ORDER BY s.run_date DESC
    """)
    return [dict(row) for row in rows]


def assign_card_numbers(db: Database, run_date: date) -> None:
    day = run_date.isoformat()
    with db.transaction() as conn:
        next_number = conn.execute(
            "SELECT COALESCE(MAX(card_no), 0) + 1 FROM screenings WHERE run_date = ?", (day,)
        ).fetchone()[0]
        rows = conn.execute(
            """
            SELECT paper_id FROM screenings WHERE run_date = ? AND passed = 1 AND card_no IS NULL
            ORDER BY path DESC, CASE WHEN path = 'interest' THEN quality END DESC,
                     (queue = 'interest.arxiv') DESC, queue, queue_pos, paper_id
            """,
            (day,),
        ).fetchall()
        for number, row in enumerate(rows, start=next_number):
            conn.execute("UPDATE screenings SET card_no = ? WHERE paper_id = ?", (number, row["paper_id"]))
            db.set_status(row["paper_id"], Status.CARDED)


def read_cards(db: Database, profile: Profile, day: date, *, unread: bool = False) -> dict:
    date_key = day.isoformat()
    complete = db.conn.execute(
        """
        SELECT 1 FROM runs WHERE job = 'daily' AND status = 'succeeded'
        AND json_extract(stats_json, '$.run_date') = ? LIMIT 1
        """, (date_key,),
    ).fetchone()
    payload = {"date": date_key, "status": "done" if complete or unread else "pending", "cards": []}
    if payload["status"] == "pending":
        return payload

    query = """
        SELECT s.*, p.title, p.url, p.venue, p.paper_date, p.decision_type, p.rating_mean,
               f.interest AS feedback_interest, f.quality AS feedback_quality, f.note,
               COALESCE(f.read, 0) AS feedback_read, f.read_at, f.deep_marked_at, f.deep_done_at
        FROM screenings s JOIN papers p ON p.id = s.paper_id
        LEFT JOIN feedback f ON f.paper_id = s.paper_id
        WHERE s.card_no IS NOT NULL
    """
    if unread:
        query += f" AND {UNREAD_FILTER}"
        params = ()
    else:
        query += " AND s.run_date = ?"
        params = (date_key,)
    topics = {topic.id: topic.name for topic in profile.active_topics}
    reader = WhyReader(db, profile)
    for row in db.conn.execute(query + " ORDER BY s.run_date DESC, s.card_no", params):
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
            "feedback": feedback_fields({
                "interest": row["feedback_interest"], "quality": row["feedback_quality"],
                "note": row["note"], "read": row["feedback_read"], "read_at": row["read_at"],
                "deep_marked_at": row["deep_marked_at"], "deep_done_at": row["deep_done_at"],
            }),
        })
    return payload


def print_cards(cards: list[dict]) -> None:
    for card in cards:
        label = "Explore · " if card["path"] == "explore" else ""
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
        parts.append(f"Explore {cluster['kind']} cluster \"{name}\"{near}")
    else:
        parts.append("Explore pick from the newest papers")
    for neighbor in why["neighbors"][:1]:
        source = "seed" if neighbor["kind"] == "seed" else f"rated {neighbor['interest']}"
        parts.append(f"closest: {neighbor['title']} ({source}, {neighbor['similarity']:.2f})")
    if why["screening"]["matches"] is False:
        parts.append(f"screening placed it under {why['screening']['topic']}")
    return "; ".join(parts)
