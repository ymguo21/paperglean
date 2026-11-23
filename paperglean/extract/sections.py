"""Extract and cache paper sections for the day's candidates."""

import json
import re
from collections.abc import Iterable, Iterator, Sequence
from sqlite3 import Row

import httpx
from lxml import etree
from lxml import html as markup

from paperglean.config import Settings
from paperglean.models import Candidate, Extraction, ExtractionMethod, Paper, Status
from paperglean.papers.arxiv import lookup_title_id
from paperglean.papers.download import ExtractionError, TransientPDFError, download_pdf, fetch_html
from paperglean.papers.rate import USER_AGENT, arxiv_request_hooks
from paperglean.papers.refs import arxiv_id
from paperglean.store.db import Database


_HTML_HEADING_LEVEL = {f"h{level}": level for level in range(1, 7)}
_HTML_SECTION_CLASSES = {
    "ltx_title_part", "ltx_title_chapter", "ltx_title_section", "ltx_title_subsection",
    "ltx_title_subsubsection", "ltx_title_paragraph", "ltx_title_subparagraph",
    "ltx_title_appendix", "ltx_title_bibliography", "ltx_title_acknowledgements",
}
_HTML_METADATA_CLASSES = {
    "ltx_title_document", "ltx_abstract", "ltx_authors", "ltx_dates", "ltx_classification",
    "ltx_keywords", "ltx_TOC", "ltx_role_author", "ltx_role_affiliation", "ltx_page_footer",
    "ltx_pubnotes_meta",
}
_BLOCK_TAGS = {
    "address", "blockquote", "div", "dl", "figcaption", "figDesc", "figure", "formula", "item",
    "li", "list", "ol", "p", "pre", "quote", "section", "table", "tr", "ul",
}
_SECTION_NUMBER = re.compile(r"^(?:\d+(?:\.\d+)*|[IVXLCDM]+|[A-Z])(?:[.)])?\s+")
_CONCLUSION = re.compile(r"conclusions?|discussion|concluding remarks|summary", re.IGNORECASE)
_HEADING_JOIN = re.compile(r"\band\b|[,&:;/–—]", re.IGNORECASE)


def _html_parts(node: etree._Element) -> Iterator[tuple[int, str]]:
    tag = node.tag
    classes = set(node.get("class", "").split())
    if tag in {"nav", "script", "style", "footer"} or classes & _HTML_METADATA_CLASSES:
        return
    if tag == "header" and node.getparent().tag == "article":
        return
    if tag in _HTML_HEADING_LEVEL:
        if classes & _HTML_SECTION_CLASSES or not any(
            name.startswith("ltx_title_") for name in classes
        ):
            yield _HTML_HEADING_LEVEL[tag], " ".join("".join(node.itertext()).split())
            return
    if tag == "br":
        yield 0, " "
    if tag in _BLOCK_TAGS:
        yield 0, "\n\n"
    if node.text:
        yield 0, node.text
    for child in node:
        yield from _html_parts(child)
        if child.tail:
            yield 0, child.tail
    if tag in _BLOCK_TAGS:
        yield 0, "\n\n"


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


def parse_html(document: bytes, paper_id: int, method: ExtractionMethod) -> Extraction:
    parser = markup.HTMLParser(encoding="utf-8", remove_comments=True, huge_tree=True)
    try:
        root = markup.document_fromstring(document, parser=parser)
    except etree.ParserError as exc:
        raise ExtractionError(f"Invalid HTML: {exc}") from exc
    article = root.find(".//article")
    if article is None:
        raise ExtractionError("HTML has no article body")
    for formula in article.iter("math"):
        if alternate_text := formula.get("alttext"):
            formula.text = alternate_text
            del formula[:]
    return _extract_parts(paper_id, method, _html_parts(article))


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


def extract_candidates(
    db: Database, settings: Settings, candidates: Sequence[Candidate],
) -> dict[int, Extraction]:
    """Cache usable sections and permanent failures, and return usable sections."""
    from paperglean.extract.pdf import parse_pdf

    results: dict[int, Extraction] = {}
    with httpx.Client(
        headers={"User-Agent": USER_AGENT},
        event_hooks=arxiv_request_hooks(settings.arxiv["request_interval_seconds"]),
        timeout=60,
    ) as client:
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
            identifier = _known_identifier(paper)
            method = ExtractionMethod.HTML if identifier else ExtractionMethod.HTML_BY_TITLE
            try:
                if not identifier:
                    identifier = lookup_title_id(client, paper.title, paper.norm_title, screening=True)
                    if not identifier:
                        raise ExtractionError("No exact arXiv title match")
                record = parse_html(fetch_html(client, identifier), paper_id, method)
            except (ValueError, httpx.HTTPError, etree.XMLSyntaxError, RecursionError) as exc:
                html_error = f"arXiv HTML: {exc}"
                pdf_url = paper.pdf_url or (f"https://arxiv.org/pdf/{identifier}" if identifier else None)
                if pdf_url:
                    try:
                        document = download_pdf(client, pdf_url, settings.pdf)
                        record = parse_pdf(
                            document, paper_id, title=paper.title, abstract=paper.abstract, venue=paper.venue,
                        )
                    except TransientPDFError:
                        continue
                    except ExtractionError as pdf_error:
                        record = Extraction(
                            paper_id=paper_id, method=ExtractionMethod.PDF,
                            error=f"{html_error}; PDF: {pdf_error}",
                        )
                else:
                    record = Extraction(
                        paper_id=paper_id, method=method if identifier else None,
                        error=f"{html_error}; no PDF URL",
                    )
            saved = _save(db, record)
            if not saved.error:
                results[paper_id] = saved
    return results
