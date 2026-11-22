"""Build deep-reading prompts and archive notes for published cards."""

import json
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import yaml

from paperflow.feedback import CardNotFound, _card_paper_id
from paperflow.paths import RESOURCES
from paperflow.profile import OUTPUT_LANGUAGES, Profile
from paperflow.store.db import Database


def list_deep_reads(db: Database, profile: Profile, day: date | None = None, *, user_id: str) -> list[dict]:
    query = """
        SELECT s.run_date, s.card_no, s.paper_id, s.output_json,
               p.title, p.url, p.arxiv_id, p.venue, p.paper_date,
               f.deep_marked_at, f.deep_done_at
        FROM feedback f JOIN screenings s USING (paper_id) JOIN papers p ON p.id = f.paper_id
        WHERE s.card_no IS NOT NULL AND f.deep_marked_at IS NOT NULL
    """
    if day is None:
        query += " AND f.deep_done_at IS NULL"
        params = ()
    else:
        zone = ZoneInfo(profile.schedule.timezone)
        params = tuple(
            datetime.combine(boundary, time.min, zone).astimezone(UTC)
            .isoformat(timespec="microseconds").replace("+00:00", "Z")
            for boundary in (day, day + timedelta(days=1))
        )
        query += " AND f.deep_marked_at >= ? AND f.deep_marked_at < ?"

    template = (RESOURCES / "deep_read_message.md").read_text(encoding="utf-8")
    language = OUTPUT_LANGUAGES[profile.output_language]
    items = []
    for row in db.conn.execute(query + " ORDER BY f.deep_marked_at, s.paper_id", params):
        summary = json.loads(row["output_json"])["summary"]
        item = {
            "ref": f"{row['run_date']}/{row['card_no']}",
            "paper_id": row["paper_id"],
            "title": row["title"],
            "url": row["url"],
            "arxiv_id": row["arxiv_id"],
            "venue": row["venue"] or "arXiv",
            "date": row["paper_date"],
            **summary,
            "deep_marked_at": row["deep_marked_at"],
            "deep_done_at": row["deep_done_at"],
        }
        item["prompt"] = template.format(**(item | {
            "arxiv_id": item["arxiv_id"] or "(none)",
            "output_language": language,
            "user_id": user_id,
        }))
        items.append(item)
    return items


def print_deep_reads(items: list[dict]) -> None:
    if not items:
        print("No cards marked for deep reading in this view.")
    for item in items:
        status = "Done" if item["deep_done_at"] else "Marked"
        print(f"{item['ref']}  {item['title']}  [{status}]")


def archive_deep_read(
    db: Database, profile: Profile, ref: str, body: str, directory: Path, *, archived_at: date,
) -> Path:
    paper_id = _card_paper_id(db.conn, ref)
    paper = db.get_paper(paper_id)
    if paper is None:
        raise CardNotFound(f"No card matches {ref}")
    if not body.strip():
        raise ValueError("Pass a Markdown note on stdin")

    screening = db.conn.execute("SELECT topic_id FROM screenings WHERE paper_id = ?", (paper_id,)).fetchone()
    topics = {topic.id: topic.name for topic in profile.topics}
    metadata = {
        "title": paper.title,
        "authors": list(paper.authors),
        "venue": paper.venue or "arXiv",
        "year": paper.venue_year or paper.paper_date.year,
        "date": paper.paper_date,
        "url": paper.url,
        "topic": topics.get(screening["topic_id"], "Other"),
        "archived_at": archived_at,
    }
    if paper.arxiv_id:
        metadata["arxiv_id"] = paper.arxiv_id
    if paper.doi:
        metadata["doi"] = paper.doi
    frontmatter = yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True)
    note = body.rstrip("\r\n")

    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"paper-{paper.id}.md"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(f"---\n{frontmatter}---\n\n{note}\n")
            stream.close()
            pending.replace(destination)
        finally:
            pending.unlink(missing_ok=True)
    return destination
