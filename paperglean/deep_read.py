"""Build deep-reading prompts for published cards."""

import json
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from paperglean.deep_read_settings import DeepReadSettings
from paperglean.paths import RESOURCES
from paperglean.profile import OUTPUT_LANGUAGES, Profile
from paperglean.screen.rubrics import card_text
from paperglean.sources.registry import route_for
from paperglean.store.db import Database


def list_deep_reads(
    db: Database, profile: Profile, day: date | None = None, *, user_id: str, skills: DeepReadSettings,
) -> list[dict]:
    marked_between = None
    if day is not None:
        zone = ZoneInfo(profile.schedule.timezone)
        start, end = (
            datetime.combine(boundary, time.min, zone).astimezone(UTC)
            .isoformat(timespec="microseconds").replace("+00:00", "Z")
            for boundary in (day, day + timedelta(days=1))
        )
        marked_between = start, end

    template = (RESOURCES / "deep_read_message.md").read_text(encoding="utf-8")
    language = OUTPUT_LANGUAGES[profile.output_language]
    items = []
    for row in db.deep_read_rows(marked_between):
        output = json.loads(row["output_json"])
        item = {
            "ref": f"{row['run_date']}/{row['card_no']}",
            "paper_id": row["paper_id"],
            "title": row["title"],
            "url": row["url"],
            "arxiv_id": row["arxiv_id"],
            "venue": row["venue"] or "arXiv",
            "route": route_for(row["bucket"], row["venue"]),
            "date": row["paper_date"],
            "profile": output["profile"],
            "classification": output["classification"],
            **card_text(output["summary"]),
            "deep_marked_at": row["deep_marked_at"],
            "deep_done_at": row["deep_done_at"],
        }
        item["prompt"] = template.format(**(item | {
            "arxiv_id": item["arxiv_id"] or "(none)",
            "output_language": language,
            "user_id": user_id,
            "explain_skill": skills.explain_skill,
            "archive_skill": skills.archive_skill,
        }))
        items.append(item)
    return items
