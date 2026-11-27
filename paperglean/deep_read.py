"""Build deep-reading prompts and archive notes for published cards."""

import json
import re
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import yaml

from paperglean.feedback import CardNotFound
from paperglean.paths import RESOURCES
from paperglean.profile import OUTPUT_LANGUAGES, Profile
from paperglean.store.db import Database

_SVG = re.compile(r"```svg[^\n]*\n\s*(<svg\b.*?</svg>)\s*```|(<svg\b.*?</svg>)", re.S | re.I)


def list_deep_reads(db: Database, profile: Profile, day: date | None = None, *, user_id: str) -> list[dict]:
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
            "date": row["paper_date"],
            "profile": output["profile"],
            "classification": output["classification"],
            **output["summary"],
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
    paper_id = db.card_paper_id(ref)
    paper = db.get_paper(paper_id)
    if paper is None:
        raise CardNotFound(f"No card matches {ref}")
    if not body.strip():
        raise ValueError("Pass a Markdown note on stdin")

    topic_id, output_json = db.card_screening(paper_id)
    output = json.loads(output_json)
    topics = {topic.id: topic.name for topic in profile.topics}
    metadata = {
        "title": paper.title,
        "authors": list(paper.authors),
        "venue": paper.venue or "arXiv",
        "year": paper.venue_year or paper.paper_date.year,
        "date": paper.paper_date,
        "url": paper.url,
        "topic": topics.get(topic_id, "Other"),
        "contribution_type": output["classification"],
        "profile": output["profile"],
        "archived_at": archived_at,
    }
    if paper.arxiv_id:
        metadata["arxiv_id"] = paper.arxiv_id
    if paper.doi:
        metadata["doi"] = paper.doi
    frontmatter = yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True)
    directory.mkdir(parents=True, exist_ok=True)
    note = _save_figures(body.rstrip("\r\n"), directory, f"paper-{paper.id}")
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


def _save_figures(note: str, directory: Path, stem: str) -> str:
    """Move inline SVG figures to files beside the note and link them as images."""
    figures = directory / stem
    for stale in figures.glob("figure-*.svg"):
        stale.unlink()
    count = 0

    def save(match: re.Match) -> str:
        nonlocal count
        count += 1
        svg = match[1] or match[2]
        if not re.match(r"<svg\b[^>]*\bxmlns=", svg, re.I):
            svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
        figures.mkdir(exist_ok=True)
        (figures / f"figure-{count}.svg").write_text(svg + "\n", encoding="utf-8")
        return f"![Figure {count}]({stem}/figure-{count}.svg)"

    note = _SVG.sub(save, note)
    if figures.is_dir() and not any(figures.iterdir()):
        figures.rmdir()
    return note
