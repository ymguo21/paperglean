"""Read screening sections from PDF documents with LiteParse."""

import html
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator

import httpx
from liteparse import LiteParse, ParseError
from markdown_it import MarkdownIt
from markdown_it.token import Token
from rapidfuzz import fuzz

from paperflow.config import PDFSettings
from paperflow.extract.sections import ExtractionError, _CONCLUSION, _HEADING_JOIN, _extract_parts
from paperflow.models import Extraction, ExtractionMethod


_MARKDOWN = MarkdownIt("commonmark", {"html": True}).enable("table")
_PDF_TYPES = {"application/pdf", "application/x-pdf", "application/octet-stream"}
_FRONT = re.compile(
    r"abstract|keywords|article|contents|table of contents|nature machine intelligence|"
    r"arxiv:\S+.*|check for updates|authors?", re.I,
)
_MAIN = re.compile(
    r"results|materials and methods|methods|methodology|theory|problem (setup|formulation)|"
    r"main (results?|theorem)|background and (related work|preliminaries)|"
    r"background|preliminaries|related work|limitations?", re.I,
)
_BACK = re.compile(
    r"bibliography|references|acknowledg(e)?ments?|appendix\b.*|"
    r"(author|author contributions|data|code) availability|author contributions|"
    r"competing interests|funding|supplementary information|additional information", re.I,
)
_REFERENCES = re.compile(r"bibliography|references", re.I)
_SECTION_PREFIX = re.compile(r"^((?:\d+(?:\.\d+)*|[A-Z](?:\.\d+)+|[IVXLCDM]+|[A-Z]))[.)]?\s+")
_NON_CONTENT = re.compile(
    r"\d{1,3}|page\s+\d+(?:\s+of\s+\d+)?|arxiv:[^\n]+|check for updates|"
    r"(?:received|accepted|published online):.*|(?:under review|published) as a conference paper.*|"
    r"(?:e-?mail|correspondence):.*|(?:article\s+)?https?://doi\.org/\S+|"
    r"article|nature machine intelligence", re.I,
)
_RUNNING_AUTHORS = re.compile(
    r"(?:\d{1,3} )?(?:[A-Z][.]\s+){1,3}[A-Z][A-Z',.-]+(?:\s+(?:[A-Z][.]\s+){0,3}[A-Z][A-Z',.-]+){0,15}"
)
_RUNNING_HEADER = re.compile(r"^([A-Z][A-Z0-9 -]{1,30})\s+\d{1,3}$")
_ORDERED_PREFIX = re.compile(r"^\s{0,3}(\d+[.)])\s+")
_CAPTION = re.compile(r"^(?:fig(?:ure)?\.?|table|algorithm)\s+[A-Z]?\d+[a-z]?\s*(?:[.|:]|\s|$)", re.I)
_ABSTRACT = re.compile(r"^abstract[.:]\s+(\S.*)$", re.I)
_INTRO = re.compile(r"introduction(?:\s+and\s+(?:motivation|background|related work|overview))?", re.I)
_RUN_IN = re.compile(
    r"^((?:\d+|[IVXLCDM]+)[.)]?\s+)?"
    r"(Introduction|Conclusions?|Discussion|Concluding Remarks|Summary)"
    r"\s*[.:–—]\s*[–—]?\s*(\S.*)$", re.S,
)
_NUMBERED_INTRO = re.compile(r"^((?:1|I)[.)]?\s+)Introduction\s+([A-Z].{60,})$", re.S)
_AFFILIATION = re.compile(
    r"^(?:>\s*)?\d{1,2}\s*(?:[A-Z]|university)|^copyright\b|^[^ ]+@[^ ]+$|"
    r"^a full list of affiliations|^received:\s|^accepted:\s|^published online:\s", re.I,
)


class TransientPDFError(ExtractionError):
    """A PDF download can be retried on a later day."""


def download_pdf(client: httpx.Client, url: str, settings: PDFSettings) -> bytes:
    """Download a PDF through the caller's request hooks, with a bounded body."""
    try:
        with client.stream(
            "GET", url, follow_redirects=True, timeout=settings.timeout_seconds,
            headers={"Accept-Encoding": "identity"},
        ) as response:
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").partition(";")[0].strip().lower()
            if content_type and content_type not in _PDF_TYPES:
                raise ExtractionError(f"Expected a PDF content type, received {content_type}")
            content_length = response.headers.get("content-length", "")
            if content_length.isdecimal() and int(content_length) > settings.max_bytes:
                raise ExtractionError(f"PDF exceeds {settings.max_bytes} bytes")
            document = bytearray()
            for chunk in response.iter_bytes(chunk_size=65536):
                if len(document) + len(chunk) > settings.max_bytes:
                    raise ExtractionError(f"PDF exceeds {settings.max_bytes} bytes")
                document.extend(chunk)
                if len(document) >= 4 and document[:4] != b"%PDF":
                    raise ExtractionError("Response lacks the PDF signature")
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        error = TransientPDFError if status == 429 or status >= 500 else ExtractionError
        raise error(f"HTTP {status}") from exc
    except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError) as exc:
        raise TransientPDFError(type(exc).__name__) from exc
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise ExtractionError(type(exc).__name__) from exc
    if not document.startswith(b"%PDF"):
        raise ExtractionError("Response lacks the PDF signature")
    return bytes(document)


def _inline_text(token: Token) -> str:
    return "".join(
        "\n" if item.type in {"softbreak", "hardbreak"} else item.content
        for item in token.children or ()
        if item.type in {"text", "code_inline", "softbreak", "hardbreak", "html_inline"}
    )


def _plain(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"<(?:/?(?:sup|sub|b|i|em|strong|span)|br)\b[^>]*>", "", text, flags=re.I)
    text = re.sub(r"\u00ad|\u200b", "", text)
    text = re.sub(r"[\u2010\u2011]", "-", text)
    text = re.sub(r"(?<=\w)-[ \t]*\n[ \t]*(?=[a-z])", "", text)
    return " ".join(text.split())


def _title(text: str) -> str:
    return _SECTION_PREFIX.sub("", text).strip().rstrip(":.")


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _title_key(text: str) -> str:
    return "".join(char for char in _normalized(_title(text)) if char.isalnum())


def _is_conclusion(title: str) -> bool:
    return any(_CONCLUSION.fullmatch(part.strip()) for part in _HEADING_JOIN.split(title))


def _blocks(markdown: str) -> Iterator[tuple[int, str]]:
    table = False
    level = 0
    source_lines = markdown.splitlines()
    for token in _MARKDOWN.parse(markdown):
        if token.type in {"table_open", "table_close"}:
            table = token.type == "table_open"
        elif token.type in {"heading_open", "paragraph_open"}:
            level = int(token.tag[1:]) if token.type == "heading_open" else 0
        elif token.type == "inline" and not table:
            text = _inline_text(token)
            if token.map and (prefix := _ORDERED_PREFIX.match(source_lines[token.map[0]])):
                if not _SECTION_PREFIX.match(text):
                    text = f"{prefix[1]} {text}"
            yield level, text


def _trim_front(
    blocks: list[tuple[int, str]], abstract: str, venue: str | None,
) -> list[tuple[int, str]]:
    first_main = next(
        (index for index, (level, text) in enumerate(blocks)
         if level > 0 and (_MAIN.fullmatch(_title(text)) or _is_conclusion(_title(text))
                           or _SECTION_PREFIX.match(text))),
        len(blocks),
    )
    start = 0
    abstract_seen = False
    for index, (level, text) in enumerate(blocks[:first_main]):
        if level == -1:
            start = index + 2
            abstract_seen = True
        candidate = _normalized(text)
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
    """Map document Markdown to ordered section headings and body text."""
    blocks: list[tuple[int, str]] = []
    explicit_intro = False
    references = False
    title_key = _title_key(title)
    source = [(pending, raw, _plain(raw)) for pending, raw in _blocks(markdown)]
    header_counts = Counter(match[1] for _, _, text in source if (match := _RUNNING_HEADER.fullmatch(text)))
    for pending, raw, text in source:
        if (not text or _NON_CONTENT.fullmatch(text) or _RUNNING_AUTHORS.fullmatch(text)
                or _CAPTION.match(text)):
            continue
        if (running_header := _RUNNING_HEADER.fullmatch(text)) and header_counts[running_header[1]] > 1:
            continue
        text = re.sub(r"^Check for updates[.:]?\s*", "", text, flags=re.I)
        if not explicit_intro and (inline_abstract := _ABSTRACT.fullmatch(text)):
            blocks.extend(((-1, ""), (0, inline_abstract[1])))
            continue
        clean = _title(text)
        if _FRONT.fullmatch(clean) or _title_key(text) == title_key:
            if clean.casefold() == "abstract" and not explicit_intro:
                blocks.append((-1, ""))
            continue
        number = _SECTION_PREFIX.match(text)
        standalone = "\n" not in raw.strip()
        if _REFERENCES.fullmatch(clean) and (pending or standalone):
            blocks.append((1, ""))
            references = True
            continue
        if references:
            if not _BACK.fullmatch(clean) or not (pending or standalone and len(clean) < 90):
                continue
            references = False

        run_in = _RUN_IN.fullmatch(text) if pending or number or standalone else None
        if run_in and (run_in[2].casefold() != "introduction" or not explicit_intro):
            blocks.extend(((1, f"{run_in[1] or ''}{run_in[2]}"), (0, run_in[3])))
            explicit_intro |= run_in[2].casefold() == "introduction"
            continue
        if not explicit_intro and (numbered_intro := _NUMBERED_INTRO.fullmatch(text)):
            blocks.extend(((1, f"{numbered_intro[1]}Introduction"), (0, numbered_intro[2])))
            explicit_intro = True
            continue
        back = _BACK.fullmatch(clean) and (
            not clean.lower().startswith("appendix") or pending or number or len(clean.split()) < 5
        )
        boundary = _is_conclusion(clean) or _INTRO.fullmatch(clean) or back
        if boundary and (pending or standalone and len(text) < 90):
            level = 1
        elif pending and number and len(text) < 150 and not re.match(r"^\d+ \w+@|^\d+ –", text):
            level = number[1].count(".") + 1
        elif _MAIN.fullmatch(clean) and (pending or standalone):
            level = 1
        elif pending and len(text) <= 120 and not text.endswith((".", ",", ";")) and len(text.split()) >= 2:
            level = 2 if pending == 1 else max(1, pending - 1)
        else:
            level = 0
        if level and _INTRO.fullmatch(clean):
            text = f"{number[0] if number else ''}Introduction"
            explicit_intro = True
        blocks.append((level, text))

    if not explicit_intro:
        blocks = _trim_front(blocks, _normalized(abstract), venue)
    for level, text in blocks:
        if level >= 0:
            yield level, text if level else f"\n\n{text}\n\n"


def parse_pdf(
    document: bytes, paper_id: int, *, title: str = "", abstract: str = "", venue: str | None = None,
) -> Extraction:
    """Parse PDF bytes locally and select sections for screening."""
    parser = LiteParse(
        output_format="markdown", ocr_enabled=False, keep_headers_footers=False,
        num_workers=1, extract_images=False, quiet=True,
    )
    try:
        result = parser.parse(document)
        markdown = "\n\n".join(page.markdown or "" for page in result.pages)
        parts = markdown_parts(markdown, title=title, abstract=abstract, venue=venue)
        return _extract_parts(paper_id, ExtractionMethod.PDF, parts)
    except (ParseError, RecursionError) as exc:
        raise ExtractionError(f"PDF parse error: {exc}") from exc
