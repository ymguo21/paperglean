"""Build deep-reading prompts and archive notes for published cards."""

import json
import re
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import yaml

from paperglean.deep_read_settings import DeepReadSettings
from paperglean.feedback import CardNotFound
from paperglean.paths import RESOURCES
from paperglean.profile import OUTPUT_LANGUAGES, Profile
from paperglean.store.db import Database

_SVG = re.compile(r"```svg[^\n]*\n\s*(<svg\b.*?</svg>)\s*```|(<svg\b.*?</svg>)", re.S | re.I)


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
            "explain_skill": skills.explain_skill,
            "archive_skill": skills.archive_skill,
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
    db: Database, profile: Profile, ref: str, body: str, directory: Path, *, archived_at: date, replace: bool = False,
) -> Path:
    paper_id = db.card_paper_id(ref)
    paper = db.get_paper(paper_id)
    if paper is None:
        raise CardNotFound(f"No card matches {ref}")
    if not body.strip():
        raise ValueError("Pass the Markdown note on stdin")
    note = parse_note(body)
    destination = directory / f"paper-{paper.id}.md"
    if destination.exists() and not replace:
        raise FileExistsError(f"{destination} already exists; pass --replace to overwrite it and its figures")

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
    }
    if note["pdf_url"]:
        metadata["pdf_url"] = note["pdf_url"]
    metadata |= {
        "version": note["version"],
        "classification": note["classification"],
        "profile": note["profile"] or output["profile"],
        "topic": note["topic"],
        "paperglean_topic": topics.get(topic_id, "Other"),
        "score": note["score"],
        "status": note["status"],
    }
    if note["idea"]:
        metadata["idea"] = note["idea"]
    metadata |= {"summary": note["summary"], "archived_at": archived_at}
    if paper.arxiv_id:
        metadata["arxiv_id"] = paper.arxiv_id
    if paper.doi:
        metadata["doi"] = paper.doi
    frontmatter = yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True, width=1000)
    directory.mkdir(parents=True, exist_ok=True)
    text = _save_figures(body.strip("\r\n"), directory, f"paper-{paper.id}")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(f"---\n{frontmatter}---\n\n{text}\n")
            stream.close()
            pending.replace(destination)
        finally:
            pending.unlink(missing_ok=True)
    return destination


# The note layout the deep-read skills write: the explanation (header and seven sections), then
# optional discussion notes and idea card.
SECTIONS = (
    "Takeaway", "Background", "Core Idea", "How It Works", "Evidence", "What Is Established", "Where to Go Next",
)
EXTRA_SECTIONS = ("Discussion notes", "Idea card")
# Idea-card verdicts, longest first so that a label is not matched by a shorter one inside it.
VERDICTS = (
    "collaboration-dependent", "exploratory pursue", "strong backup", "de-risk first", "main pursue",
    "wildcard", "reject", "watch",
)
_PAPER = re.compile(r"\*\*Paper:\*\*\s*(.+)")
_AUTHORS = re.compile(r"\*\*Authors:\*\*\s*(.+)")
_VERSION = re.compile(r"\*\*Version:\*\*\s*(.+)")
_TYPE = re.compile(r"\*\*Type:\*\*\s*(.+?)\s*·\s*\*\*Topic:\*\*\s*(.+)")
_PROFILE = re.compile(r"(.+?)\s*\(([^()]+)\)")
_SCORE = re.compile(r"\*\*Score:\*\*\s*([1-5])\s*/\s*5\s*[—–-]\s*\S")
_RESCORE = re.compile(r"\s*[-*]\s*\*\*Score:\*\*\s*[1-5](?:\s*/\s*5)?\s*(?:→|->)\s*([1-5])\b")
_FENCE = re.compile(r"\s*(```|~~~)")


def parse_note(body: str) -> dict:
    """Check a deep-read note's layout and return the fields its frontmatter records.

    Raises `ValueError` naming what is missing, so that the agent can fix the note and retry.
    """
    lines = body.strip().splitlines()
    header = [line.strip() for line in lines if line.strip()][:4]
    patterns = (_PAPER, _AUTHORS, _VERSION, _TYPE)
    matches = [pattern.fullmatch(line) for pattern, line in zip(patterns, header, strict=False)]
    if len(header) < 4 or not all(matches):
        raise ValueError(
            "The note must open with the explanation's header lines: **Paper:** <title> · <venue> <year> · <url>, "
            "**Authors:** <authors>, **Version:** <version>, and "
            "**Type:** <classification> (<profile>) · **Topic:** <topic>"
        )
    paper, _, version, kind = matches
    url = paper[1].rsplit(" · ", 1)[-1].strip()
    classification, topic = kind[1].strip(), kind[2].strip()
    profile = None
    if found := _PROFILE.fullmatch(classification):
        classification, profile = found[1].strip(), found[2].strip()

    sections = _sections(lines, "## ")
    names = [name for name, _ in sections]
    extras = names[len(SECTIONS):]
    if tuple(names[:len(SECTIONS)]) != SECTIONS or extras not in ([], *([name] for name in EXTRA_SECTIONS),
                                                                  list(EXTRA_SECTIONS)):
        expected = ", ".join(f"## {name}" for name in SECTIONS)
        raise ValueError(
            f"The note must have these headings once each and in order: {expected}, then optionally "
            f"## Discussion notes and ## Idea card; found: {', '.join(f'## {name}' for name in names) or 'none'}"
        )
    content = dict(sections)
    summary = content["Takeaway"].strip()
    if not summary:
        raise ValueError("## Takeaway is empty")
    established = [line for line in content["What Is Established"].splitlines() if line.strip()]
    score = _SCORE.match(established[-1].strip()) if established else None
    if score is None:
        raise ValueError("The last line of ## What Is Established must be **Score:** <1-5>/5 — <reason>")
    final = int(score[1])
    for line in content.get("Discussion notes", "").splitlines():
        if rescore := _RESCORE.match(line):
            final = int(rescore[1])

    idea = None
    status = "Read"
    if "Idea card" in content:
        fields = dict(_sections(content["Idea card"].splitlines(), "### "))
        missing = [field for field in ("Title", "Verdict") if not fields.get(field, "").strip()]
        if missing:
            raise ValueError(f"## Idea card needs {' and '.join(f'### {field}' for field in missing)}")
        idea = " ".join(fields["Title"].split())
        status = _verdict(fields["Verdict"])
    return {
        "pdf_url": url if url.startswith(("http://", "https://")) else None,
        "version": version[1].strip(),
        "classification": classification,
        "profile": profile,
        "topic": topic,
        "score": final,
        "status": status,
        "idea": idea,
        "summary": summary,
    }


def _sections(lines: list[str], marker: str) -> list[tuple[str, str]]:
    """Split lines at headings that start with `marker`, ignoring fenced code; drop text before the first."""
    sections: list[tuple[str, list[str]]] = []
    fenced = False
    for line in lines:
        if _FENCE.match(line):
            fenced = not fenced
        elif not fenced and line.startswith(marker):
            sections.append((line[len(marker):].strip(), []))
            continue
        if sections:
            sections[-1][1].append(line)
    return [(name, "\n".join(body)) for name, body in sections]


def _verdict(text: str) -> str:
    """The verdict label an idea card's Verdict field starts with."""
    plain = " ".join(re.sub(r"[*_`]", "", text).split())
    for label in VERDICTS:
        if plain.lower().startswith(label):
            return label
    return re.split(r"\s+[—–-]\s+|[:;.(]", plain, maxsplit=1)[0].strip() or plain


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
