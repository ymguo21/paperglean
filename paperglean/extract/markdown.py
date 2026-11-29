"""Select screening sections from paper Markdown converted from arXiv HTML or a PDF."""

import re
from collections.abc import Iterator

from rapidfuzz import fuzz

from paperglean.extract.sections import ExtractionError, _extract_parts
from paperglean.models import Extraction, ExtractionMethod
from paperglean.papers.sections import MAIN_PATTERN, SECTION_PREFIX, heading_title, is_conclusion, normalized, parse


_AFFILIATION = re.compile(
    r"^(?:>\s*)?\d{1,2}\s*(?:[A-Z]|university)|^copyright\b|^[^ ]+@[^ ]+$|"
    r"^a full list of affiliations|^received:\s|^accepted:\s|^published online:\s", re.I,
)


def _trim_front(
    blocks: list[tuple[int, str]], abstract: str, venue: str | None,
) -> list[tuple[int, str]]:
    first_main = next(
        (index for index, (level, text) in enumerate(blocks)
         if level > 0 and (MAIN_PATTERN.fullmatch(heading_title(text)) or is_conclusion(heading_title(text))
                           or SECTION_PREFIX.match(text))),
        len(blocks),
    )
    start = 0
    abstract_seen = False
    for index, (level, text) in enumerate(blocks[:first_main]):
        if level == -1:
            start = index + 2
            abstract_seen = True
        candidate = normalized(text)
        if abstract and (abstract == candidate or (
            len(candidate) >= 100 and fuzz.partial_ratio(abstract[:150], candidate[:240]) >= 84
        )):
            start = index + 1
            abstract_seen = True
            if len(candidate) > len(abstract) + 150:
                end = fuzz.partial_ratio_alignment(abstract[-160:], candidate)
                if end and end.score >= 75:
                    blocks[index] = (0, text[end.dest_end:].strip())
                    start = index
            break
    if not abstract_seen and venue == "Nature Machine Intelligence" and first_main < len(blocks):
        start = next(
            (index for index, (level, text) in enumerate(blocks[:first_main])
             if not level and len(text) > 120 and re.search(r"[.!?] [A-Z]", text)),
            first_main,
        )
    if not abstract_seen and venue != "Nature Machine Intelligence":
        return blocks
    if first_main == len(blocks):
        return []
    leading = [
        (0, text) for _, text in blocks[start:first_main]
        if (abstract_seen or len(text) >= 45) and not _AFFILIATION.match(text)
    ]
    if leading and (abstract_seen or sum(len(text) for _, text in leading) >= 200):
        return [(1, "Introduction"), *leading, *blocks[first_main:]]
    return blocks[first_main:]


def markdown_parts(
    markdown: str, *, title: str = "", abstract: str = "", venue: str | None = None,
) -> Iterator[tuple[int, str]]:
    """Map document Markdown to ordered section headings and body text, as `papers.sections.parse` reads them."""
    parts = list(parse(markdown, title=title))
    blocks = [(part.level, part.text) for part in parts]
    if not any(part.intro for part in parts):
        blocks = _trim_front(blocks, normalized(abstract), venue)
    for level, text in blocks:
        if level >= 0:
            yield level, text if level else f"\n\n{text}\n\n"


def markdown_sections(
    markdown: str, paper_id: int, method: ExtractionMethod, *,
    title: str = "", abstract: str = "", venue: str | None = None,
) -> Extraction:
    """Select the outline, introduction, and conclusion for screening."""
    try:
        return _extract_parts(paper_id, method, markdown_parts(markdown, title=title, abstract=abstract, venue=venue))
    except RecursionError as exc:
        raise ExtractionError("Markdown is nested too deeply to parse") from exc
