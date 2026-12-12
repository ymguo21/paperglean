"""Select screening sections from paper Markdown converted from arXiv HTML, JATS XML or a PDF.

Papers on the `ai4bio` route come from journals that often open the body without an Introduction heading
(Nature's), or with a Background section (BMC's), after a front page of affiliations, licences and figure
labels; `untitled_intro` applies their rules.
"""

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


# Article-type labels journals print above the title or in page headers; never the end of an introduction.
_ARTICLE_TYPE = re.compile(
    r"(?:research )?(?:article|letter|analysis|resource|brief communication|perspective|review|technical report|"
    r"registered report|report|method|methods article|research|open access)s?(?: open access)?", re.I,
)
# A first section with one of these titles is the introduction (BMC journals open with "Background").
_INTRO_SECTIONS = {"background"}


def _abstract_end(blocks: list[tuple[int, str]], abstract: str) -> int | None:
    """The index after the abstract's last block, or None when no block is a piece of the abstract.

    PDFs break an abstract into several blocks, and the first may lose its opening words, so each block is
    compared with the whole abstract rather than its start. The abstract ends at the first long block after it
    that is not part of it; headings (BMC abstracts label their parts Background, Results, Conclusions) and
    short blocks (page furniture) in between are skipped.
    """
    if not abstract:
        return None
    end = None
    for index, (level, text) in enumerate(blocks):
        candidate = normalized(text)
        if level != 0 or len(candidate) < 40:
            continue
        if fuzz.partial_ratio(candidate[:200], abstract) >= 90:
            end = index + 1
        elif end is not None:
            break
    return end


def _untitled_front(blocks: list[tuple[int, str]], abstract: str) -> list[tuple[int, str]]:
    """For journals that open the body without a heading: the text from the abstract's end to the first heading
    after it is the introduction, without affiliations, page furniture and figure labels.

    A first heading titled Background is the introduction itself, and the text before it front matter.
    """
    marker = next((index + 2 for index, (level, _) in enumerate(blocks) if level == -1), None)
    start = marker if marker is not None else _abstract_end(blocks, abstract)
    if start is None:
        start = next(
            (index for index, (level, text) in enumerate(blocks)
             if not level and len(text) > 120 and re.search(r"[.!?] [A-Z]", text)),
            None,
        )
    if start is None:
        return blocks
    headings = [(index, heading_title(text)) for index, (level, text) in enumerate(blocks)
                if index >= start and level > 0]
    main = next((index for index, title in headings
                 if MAIN_PATTERN.fullmatch(title) and title.casefold() not in _INTRO_SECTIONS), len(blocks))
    background = next((index for index, title in headings if title.casefold() in _INTRO_SECTIONS), None)
    if background is not None and background < main:
        return blocks[background:]  # a structured abstract's labels (Background:, Results:) come before it
    end = next(
        (index for index, (level, text) in enumerate(blocks) if index >= start and level > 0
         and not _ARTICLE_TYPE.fullmatch(heading_title(text).strip())),
        len(blocks),
    )
    leading = [(0, text) for level, text in blocks[start:end] if not level and len(text) >= 45
               and not _AFFILIATION.match(text)]
    if not leading:
        return blocks[end:]
    rest = blocks[end:]
    if rest:
        rest[0] = (1, rest[0][1])  # the heading that ends an untitled introduction starts a top-level section
    return [(1, "Introduction"), *leading, *rest]


def _trim_front(
    blocks: list[tuple[int, str]], abstract: str,
) -> list[tuple[int, str]]:
    """Drop the front matter (title block, authors, abstract) before the body, when the abstract can be found."""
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
    if not abstract_seen:
        return blocks
    if first_main == len(blocks):
        return []
    leading = [(0, text) for _, text in blocks[start:first_main] if not _AFFILIATION.match(text)]
    if leading:
        return [(1, "Introduction"), *leading, *blocks[first_main:]]
    return blocks[first_main:]


def markdown_parts(
    markdown: str, *, title: str = "", abstract: str = "", untitled_intro: bool = False,
) -> Iterator[tuple[int, str]]:
    """Map document Markdown to ordered section headings and body text, as `papers.sections.parse` reads them."""
    parts = list(parse(markdown, title=title))
    blocks = [(part.level, part.text) for part in parts]
    if not any(part.intro for part in parts):
        abstract = normalized(abstract)
        blocks = _untitled_front(blocks, abstract) if untitled_intro else _trim_front(blocks, abstract)
    for level, text in blocks:
        if level >= 0:
            yield level, text if level else f"\n\n{text}\n\n"


def markdown_sections(
    markdown: str, paper_id: int, method: ExtractionMethod, *,
    title: str = "", abstract: str = "", untitled_intro: bool = False,
) -> Extraction:
    """Select the outline, introduction, and conclusion for screening.

    `untitled_intro` is for papers on the `ai4bio` route: their journals (Nature's among them) often open the
    body after the abstract without an Introduction heading, so text before the first heading is the
    introduction.
    """
    try:
        return _extract_parts(paper_id, method, markdown_parts(
            markdown, title=title, abstract=abstract, untitled_intro=untitled_intro,
        ))
    except RecursionError as exc:
        raise ExtractionError("Markdown is nested too deeply to parse") from exc
