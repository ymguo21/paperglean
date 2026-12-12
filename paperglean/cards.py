"""Number and read cards directly from their persisted screenings."""

import json
from datetime import date, datetime
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from paperglean.attributes.base import PRIOR_EVIDENCE
from paperglean.feedback import feedback_fields
from paperglean.models import Status
from paperglean.profile import Profile
from paperglean.quality import compose
from paperglean.screen.rubrics import card_text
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


def _quality_scores(output: dict) -> dict | None:
    """The sub-scores the card's Quality was composed from; None for a screening in the old format."""
    try:
        return compose(output).subscores()
    except (KeyError, TypeError, ValueError):
        return None


def read_cards(db: Database, profile: Profile, day: date, *, unread: bool = False) -> dict:
    date_key = day.isoformat()
    complete = db.daily_completed(day)
    payload = {"date": date_key, "status": "done" if complete or unread else "pending", "cards": []}
    if payload["status"] == "pending":
        return payload

    topics = {topic.id: topic.name for topic in profile.active_topics}
    reader = WhyReader(db, profile)
    rows = db.card_rows(None if unread else day)
    clusters = db.paper_clusters(row["paper_id"] for row in rows if row["path"] == "explore")
    for row in rows:
        output = json.loads(row["output_json"])
        # The topic the Card was moved to when that topic was first activated, otherwise its Screening's.
        shown = row["relabeled_topic"] or row["topic_id"]
        topic_id = shown if shown in topics else None
        selection = json.loads(row["selection_json"]) if row["selection_json"] else {}
        method = selection.get("method")
        # Coverage and Select record Interest. Earlier Cards expose the gate score.
        interest = selection.get("interest") if method in ("coverage", "select") else row["gate_score"]
        # Interest rests on its prior with less than one Card's worth of evidence; unknown before it was recorded.
        evidence = selection.get("interest_evidence") if method == "coverage" else None
        # Only cards Select took from the Reserve have a Diversity label.
        diversity = selection.get("diversity") if method == "select" else None
        ref = f"{row['run_date']}/{row['card_no']}"
        map_params = {"path": row["path"]}
        if row["path"] == "explore":
            if (cluster := clusters.get(row["paper_id"])) is not None:
                map_params["cluster"] = cluster
        elif (topic := topic_id or row["queue_topic"]) in topics:
            map_params.update(topic=topic, card=ref)
        payload["cards"].append({
            "ref": ref,
            "paper_id": row["paper_id"],
            "path": row["path"],
            "title": row["title"],
            "url": row["url"],
            "map_url": f"/map?{urlencode(map_params)}",
            "venue": row["venue"] or "arXiv",
            "decision": row["decision_type"],
            "rating_mean": row["rating_mean"],
            "date": row["paper_date"],
            "classification": output["classification"],
            "topic_id": topic_id,
            "topic": topics.get(topic_id, "Other"),
            **card_text(output["summary"]),
            "interest": round(1 + 4 * interest, 1) if interest is not None else None,
            "interest_prior": evidence < PRIOR_EVIDENCE if evidence is not None else None,
            "quality": round(row["quality"], 2),
            "quality_scores": _quality_scores(output),
            "reason": output["quality"]["reason"],
            "why": reader.why(row, output),
            # The card's Diversity label and how many cards with it the reader had before this one; None for cards the
            # Interest loop picked, which has no labels.
            "diversity": {"label": diversity["label"], "earlier": diversity["earlier"]} if diversity else None,
            "feedback": feedback_fields(Feedback(
                interest=row["feedback_interest"], quality=row["feedback_quality"],
                note=row["note"], read=bool(row["feedback_read"]), read_at=row["read_at"],
                deep_marked_at=row["deep_marked_at"], deep_done_at=row["deep_done_at"],
            )),
        })
    return payload

