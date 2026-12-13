"""Extract and cache paper sections for screening."""

import re
from collections.abc import Iterable
from dataclasses import fields
from datetime import date

import httpx

from paperglean.config import Settings
from paperglean.models import Extraction, ExtractionMethod, Paper, PaperMetadata, SourceRecord, Status
from paperglean.papers.download import ExtractionError
from paperglean.papers.fulltext import documents, is_transient
from paperglean.papers.refs import arxiv_id
from paperglean.papers.sections import is_conclusion
from paperglean.sources.registry import route_for
from paperglean.store.db import Database


# Titles of a first section that serves as the introduction when no section is called Introduction.
INTRO_SECTIONS = {"background"}
_SECTION_NUMBER = re.compile(r"^(?:\d+(?:\.\d+)*|[IVXLCDM]+|[A-Z])(?:[.)])?\s+")


def _section_text(parts: Iterable[str]) -> str:
    paragraphs = (" ".join(part.split()) for part in re.split(r"\n[ \t\r]*\n", "".join(parts)))
    return "\n\n".join(paragraph for paragraph in paragraphs if paragraph)


def _extract_parts(
    paper_id: int, method: ExtractionMethod, parts: Iterable[tuple[int, str]]
) -> Extraction:
    headings: list[tuple[int, str, int]] = []
    text: list[str] = []
    for level, value in parts:
        if level:
            headings.append((level, value, len(text)))
        else:
            text.append(value)

    def section(index: int) -> str:
        level, _, start = headings[index]
        chunks: list[str] = []
        for next_level, title, offset in headings[index + 1:]:
            chunks.extend(text[start:offset])
            if next_level <= level:
                return _section_text(chunks)
            chunks.extend(("\n\n", title, "\n\n"))
            start = offset
        chunks.extend(text[start:])
        return _section_text(chunks)

    titles = [_SECTION_NUMBER.sub("", title).rstrip(":.") for _, title, _ in headings]
    intro_index = next(
        (index for index, title in enumerate(titles) if title.casefold() == "introduction"), None
    )
    lead = _section_text(text[:headings[0][2]] if headings else text)
    if intro_index is None and not lead and titles and titles[0].casefold() in INTRO_SECTIONS:
        intro_index = 0  # BMC journals open with "Background", which is the introduction
    intro = section(intro_index) if intro_index is not None else lead
    if not intro:
        raise ExtractionError("No introduction text")
    conclusion_index = next(
        (
            index for index in reversed(range(len(titles)))
            if is_conclusion(titles[index])
        ),
        None,
    )
    return Extraction(
        paper_id=paper_id,
        method=method,
        outline=tuple(title for _, title, _ in headings if title),
        intro=intro,
        conclusion=(section(conclusion_index) or None) if conclusion_index is not None else None,
    )


def _save(db: Database, record: Extraction) -> Extraction:
    with db.transaction():
        if not db.insert_extraction(record):
            return db.get_extraction(record.paper_id)
        if record.error:
            db.set_status(record.paper_id, Status.EXTRACT_FAILED, record.error)
    return record


def _known_identifier(paper: Paper) -> str | None:
    for value in (paper.arxiv_id, paper.url, paper.pdf_url):
        if identifier := arxiv_id(value):
            return identifier
    return None


def not_yet_available(route: str, paper_date: date, today: date | None, retry_days: int) -> bool:
    """Whether a chain that found nothing should be tried again on a later day.

    Journal articles reach PubMed Central weeks after PubMed lists them, so on the `ai4bio` route a paper
    published fewer than `retry_days` days before `today` is not yet available rather than unavailable.
    """
    return route == "ai4bio" and today is not None and (today - paper_date).days < retry_days


def _extract(client: httpx.Client, paper: Paper, settings: Settings, today: date | None) -> Extraction | None:
    """Return sections, a permanent failure, or None when a failure may clear on a later day."""
    from paperglean.extract.markdown import markdown_sections

    known = _known_identifier(paper)
    route = route_for(paper.bucket, paper.venue)
    metadata = {field.name: getattr(paper, field.name) for field in fields(PaperMetadata)}
    record = SourceRecord(
        **{**metadata, "arxiv_id": known}, source="pool", source_id=str(paper.id),
        raw={"venue_pdf": paper.pdf_url},
    )
    failures: dict[str, Exception] = {}
    for document in documents(client, record, settings, failures, route=route, figures=False):
        if document.jats:
            method = ExtractionMethod.XML
        elif document.pdf:
            method = ExtractionMethod.PDF
        else:
            method = ExtractionMethod.HTML if known else ExtractionMethod.HTML_BY_TITLE
        try:
            return markdown_sections(
                document.markdown, paper.id, method, title=paper.title, abstract=paper.abstract,
                untitled_intro=route == "ai4bio",
            )
        except ExtractionError as exc:
            failures[document.source] = exc
    if any(map(is_transient, failures.values())):
        return None
    if not_yet_available(route, paper.paper_date, today, settings.fulltext.retry_days):
        return None
    return Extraction(
        paper_id=paper.id, method=None,
        error="; ".join(f"{step}: {reason}" for step, reason in failures.items()),
    )


def extract_paper(
    db: Database, client: httpx.Client, settings: Settings, paper_id: int, *, today: date | None = None,
) -> Extraction | None:
    """Return usable sections, caching them and permanent failures; None when unusable.

    `today` is the run date: a paper on the `ai4bio` route published fewer than `fulltext.retry_days` days
    before it whose chain found nothing is left to a later day instead of failing for good.
    """
    if (cached := db.get_extraction(paper_id)) is not None:
        return cached if cached.intro and not cached.error else None
    paper = db.get_paper(paper_id)
    if paper is None or paper.status != Status.EMBEDDED:
        return None
    if (record := _extract(client, paper, settings, today)) is None:
        return None
    saved = _save(db, record)
    return None if saved.error else saved
