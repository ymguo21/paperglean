"""Extract and cache paper sections for the day's candidates."""

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import fields
from sqlite3 import Row

import httpx

from paperglean.config import Settings
from paperglean.models import Candidate, Extraction, ExtractionMethod, Paper, PaperMetadata, SourceRecord, Status
from paperglean.papers.download import ExtractionError
from paperglean.papers.fulltext import documents, find_arxiv_id, http_client, is_transient
from paperglean.papers.refs import arxiv_id
from paperglean.store.db import Database


_SECTION_NUMBER = re.compile(r"^(?:\d+(?:\.\d+)*|[IVXLCDM]+|[A-Z])(?:[.)])?\s+")
_CONCLUSION = re.compile(r"conclusions?|discussion|concluding remarks|summary", re.IGNORECASE)
_HEADING_JOIN = re.compile(r"\band\b|[,&:;/–—]", re.IGNORECASE)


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
    intro = (
        section(intro_index)
        if intro_index is not None
        else _section_text(text[:headings[0][2]] if headings else text)
    )
    if not intro:
        raise ExtractionError("No introduction text")
    conclusion_index = next(
        (
            index for index in reversed(range(len(titles)))
            if any(_CONCLUSION.fullmatch(part.strip()) for part in _HEADING_JOIN.split(titles[index]))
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


def _cached(row: Row) -> Extraction:
    return Extraction(
        paper_id=row["paper_id"],
        method=ExtractionMethod(row["method"]) if row["method"] else None,
        outline=tuple(json.loads(row["outline_json"])),
        intro=row["intro"],
        conclusion=row["conclusion"],
        error=row["error"],
    )


def _save(db: Database, record: Extraction) -> Extraction:
    with db.transaction() as conn:
        cursor = conn.execute(
            """
            INSERT INTO extractions (
                paper_id, method, outline_json, intro, conclusion, error
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (paper_id) DO NOTHING
            """,
            (
                record.paper_id, record.method, json.dumps(record.outline, ensure_ascii=False),
                record.intro, record.conclusion, record.error,
            ),
        )
        if not cursor.rowcount:
            row = conn.execute(
                "SELECT * FROM extractions WHERE paper_id = ?", (record.paper_id,)
            ).fetchone()
            return _cached(row)
        if record.error:
            db.set_status(record.paper_id, Status.EXTRACT_FAILED, record.error)
    return record


def _known_identifier(paper: Paper) -> str | None:
    for value in (paper.arxiv_id, paper.url, paper.pdf_url):
        if identifier := arxiv_id(value):
            return identifier
    return None


def _extract(client: httpx.Client, paper: Paper, settings: Settings) -> Extraction | None:
    """Return sections, a permanent failure, or None when a failure may clear on a later day."""
    from paperglean.extract.markdown import markdown_sections

    known = _known_identifier(paper)
    metadata = {field.name: getattr(paper, field.name) for field in fields(PaperMetadata)}
    record = SourceRecord(
        **{**metadata, "arxiv_id": known}, source="pool", source_id=str(paper.id),
        raw={"venue_pdf": paper.pdf_url},
    )
    failures: dict[str, Exception] = {}
    identifier = find_arxiv_id(client, record, failures)
    for document in documents(client, record, identifier, settings, failures):
        if document.pdf:
            method = ExtractionMethod.PDF
        else:
            method = ExtractionMethod.HTML if known else ExtractionMethod.HTML_BY_TITLE
        try:
            return markdown_sections(
                document.markdown, paper.id, method, title=paper.title, abstract=paper.abstract, venue=paper.venue,
            )
        except ExtractionError as exc:
            failures[document.source] = exc
    if any(map(is_transient, failures.values())):
        return None
    return Extraction(
        paper_id=paper.id, method=None,
        error="; ".join(f"{step}: {reason}" for step, reason in failures.items()),
    )


def extract_candidates(
    db: Database, settings: Settings, candidates: Sequence[Candidate],
) -> dict[int, Extraction]:
    """Cache usable sections and permanent failures, and return usable sections."""
    results: dict[int, Extraction] = {}
    with http_client(settings) as client:
        for paper_id in dict.fromkeys(candidate.paper_id for candidate in candidates):
            row = db.conn.execute(
                "SELECT * FROM extractions WHERE paper_id = ?", (paper_id,)
            ).fetchone()
            if row:
                cached = _cached(row)
                if cached.intro and not cached.error:
                    results[paper_id] = cached
                continue
            paper = db.get_paper(paper_id)
            if paper is None or paper.status != Status.EMBEDDED:
                continue
            if (record := _extract(client, paper, settings)) is None:
                continue
            saved = _save(db, record)
            if not saved.error:
                results[paper_id] = saved
    return results
