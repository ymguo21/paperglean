"""Find a paper's sections in its Markdown, for screening, `fetch` and `paper fetch` alike.

`parse` walks the Markdown converted from arXiv HTML or a PDF and decides which blocks are headings,
with the rules screening has always used. `outline` turns those headings into addressable sections
(id, title, level, kind, line range, size), and `select` reads chosen sections under a size cap, so
the MCP tool and the CLI return the same parts for the same ids.
"""

import html
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field

from markdown_it import MarkdownIt

_MARKDOWN = MarkdownIt("commonmark", {"html": True}).enable("table")
FRONT_PATTERN = re.compile(
    r"abstract|keywords|article|contents|table of contents|nature machine intelligence|"
    r"arxiv:\S+.*|check for updates|authors?", re.I,
)
MAIN_PATTERN = re.compile(
    r"results|materials and methods|methods|methodology|theory|problem (setup|formulation)|"
    r"main (results?|theorem)|background and (related work|preliminaries)|"
    r"background|preliminaries|related work|limitations?", re.I,
)
BACK_PATTERN = re.compile(
    r"bibliography|references|acknowledg(e)?ments?|appendix\b.*|"
    r"(author|author contributions|data|code) availability|author contributions|"
    r"competing interests|funding|supplementary information|additional information", re.I,
)
REFERENCES_PATTERN = re.compile(r"bibliography|references", re.I)
SECTION_PREFIX = re.compile(r"^((?:\d+(?:\.\d+)*|[A-Z](?:\.\d+)+|[IVXLCDM]+|[A-Z]))[.)]?\s+")
CONCLUSION_PATTERN = re.compile(r"conclusions?|discussion|concluding remarks|summary", re.IGNORECASE)
HEADING_JOIN = re.compile(r"\band\b|[,&:;/–—]", re.IGNORECASE)
INTRO_PATTERN = re.compile(r"introduction(?:\s+and\s+(?:motivation|background|related work|overview))?", re.I)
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
# "I. INTRODUCTION" also looks like a running author line ("J. SMITH"); it is a heading when it appears once
# and the paper numbers its all-caps headings in sequence (I. and II., or 1. and 2.).
_NUMBERED_CAPS = re.compile(r"(?=[IVX\d])(X{0,3}(?:IX|IV|V?I{0,3})|\d{1,2})\.\s+[A-Z][A-Z0-9 ,:;&'’()/-]*[A-Z]")
_ORDERED_PREFIX = re.compile(r"^\s{0,3}(\d+[.)])\s+")
_CAPTION = re.compile(r"^(?:fig(?:ure)?\.?|table|algorithm)\s+[A-Z]?\d+[a-z]?\s*(?:[.|:]|\s|$)", re.I)
_ABSTRACT = re.compile(r"^abstract[.:]\s+(\S.*)$", re.I)
_RUN_IN = re.compile(
    r"^((?:\d+|[IVXLCDM]+)[.)]?\s+)?"
    r"(Introduction|Conclusions?|Discussion|Concluding Remarks|Summary)"
    r"\s*[.:–—]\s*[–—]?\s*(\S.*)$", re.S,
)
_NUMBERED_INTRO = re.compile(r"^((?:1|I)[.)]?\s+)Introduction\s+([A-Z].{60,})$", re.S)
# Outline-only patterns: how a heading's kind and id are read; screening never uses them.
_APPENDIX_TITLE = re.compile(r"^(?:appendix|appendices|supplementary|supplemental)\b", re.I)
_APPENDIX_ID = re.compile(r"^(?i:appendix)\s+([A-Z](?:\.\d+)*)(?=[\s.:)]|$)")
_LETTER_ID = re.compile(r"[A-Z](?:\.\d+)*")
_LATE_MAIN = re.compile(r"(?:online\s+)?methods|materials and methods|methodology", re.I)
_STATEMENT = re.compile(
    r".*\bstatements?|broader impacts?|societal impacts?|ethic(?:s|al considerations)|declarations?|"
    r"(?:usage|use) of (?:llms?|large language models)|llm usage", re.I,
)

CHARS_PER_TOKEN = 3  # rough: prose runs about 4 characters per token, math-heavy Markdown about 2.5
PART_CHARS = 20_000  # a longer stretch of one section is read in parts of at most this size
PRESETS = ("main",)


def tokens(chars: int) -> int:
    """Approximate tokens for this many characters of paper Markdown."""
    return math.ceil(chars / CHARS_PER_TOKEN)


def _inline_text(token) -> str:
    return "".join(
        "\n" if item.type in {"softbreak", "hardbreak"} else item.content
        for item in token.children or ()
        if item.type in {"text", "code_inline", "softbreak", "hardbreak", "html_inline"}
    )


def plain(text: str) -> str:
    """Block text without inline HTML, soft hyphens or line-break hyphenation, on one line."""
    text = html.unescape(text)
    text = re.sub(r"<(?:/?(?:sup|sub|b|i|em|strong|span)|br)\b[^>]*>", "", text, flags=re.I)
    text = re.sub(r"\u00ad|\u200b", "", text)
    text = re.sub(r"[\u2010\u2011]", "-", text)
    text = re.sub(r"(?<=\w)-[ \t]*\n[ \t]*(?=[a-z])", "", text)
    return " ".join(text.split())


def heading_title(text: str) -> str:
    """A heading without its section number or trailing colon or period."""
    return SECTION_PREFIX.sub("", text).strip().rstrip(":.")


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _title_key(text: str) -> str:
    return "".join(char for char in normalized(heading_title(text)) if char.isalnum())


def is_conclusion(title: str) -> bool:
    return any(CONCLUSION_PATTERN.fullmatch(part.strip()) for part in HEADING_JOIN.split(title))


@dataclass(frozen=True)
class Block:
    """One paragraph or heading of the Markdown, outside tables."""

    heading: int  # the Markdown heading level, 0 for a paragraph
    raw: str
    start: int  # first source line, counting from 0
    end: int  # the source line after the block


def blocks(markdown: str) -> Iterator[Block]:
    table = False
    level = 0
    lines = (0, 0)
    source_lines = markdown.splitlines()
    for token in _MARKDOWN.parse(markdown):
        if token.type in {"table_open", "table_close"}:
            table = token.type == "table_open"
        elif token.type in {"heading_open", "paragraph_open"}:
            level = int(token.tag[1:]) if token.type == "heading_open" else 0
        elif token.type == "inline" and not table:
            text = _inline_text(token)
            if token.map:
                lines = tuple(token.map)
                if prefix := _ORDERED_PREFIX.match(source_lines[token.map[0]]):
                    if not SECTION_PREFIX.match(text):
                        text = f"{prefix[1]} {text}"
            yield Block(level, text, *lines)


@dataclass(frozen=True)
class Part:
    """A heading (level > 0), body text (0) or abstract marker (-1) read from one block.

    The references heading has level 1 and empty text. `in_references` marks text inside the reference
    list, which `parse` yields only when asked to keep it.
    """

    level: int
    text: str
    block: Block
    intro: bool = False
    references: bool = False
    in_references: bool = False


def _level(text: str, clean: str, pending: int, number, standalone: bool) -> int:
    back = BACK_PATTERN.fullmatch(clean) and (
        not clean.lower().startswith("appendix") or pending or number or len(clean.split()) < 5
    )
    boundary = is_conclusion(clean) or INTRO_PATTERN.fullmatch(clean) or back
    if boundary and (pending or standalone and len(text) < 90):
        return 1
    if pending and number and len(text) < 150 and not re.match(r"^\d+ \w+@|^\d+ –", text):
        return number[1].count(".") + 1
    if MAIN_PATTERN.fullmatch(clean) and (pending or standalone):
        return 1
    if pending and len(text) <= 120 and not text.endswith((".", ",", ";")) and len(text.split()) >= 2:
        return 2 if pending == 1 else max(1, pending - 1)
    return 0


def parse(markdown: str, *, title: str = "", keep_references: bool = False) -> Iterator[Part]:
    """Read headings and body text in document order, skipping page furniture and front-matter headings.

    Text inside the reference list is skipped until a back-matter heading ends the list. With
    `keep_references`, as an outline needs, that text is yielded (marked `in_references`) and any
    Markdown heading the rules accept also ends the list.
    """
    explicit_intro = False
    references = False
    title_key = _title_key(title)
    source = [(block, plain(block.raw)) for block in blocks(markdown)]
    header_counts = Counter(match[1] for _, text in source if (match := _RUNNING_HEADER.fullmatch(text)))
    numbered = Counter(text for _, text in source if _NUMBERED_CAPS.fullmatch(text))
    numerals = {_NUMBERED_CAPS.fullmatch(text)[1] for text in numbered}
    in_sequence = {"I", "II"} <= numerals or {"1", "2"} <= numerals
    for block, text in source:
        pending, raw = block.heading, block.raw
        running_authors = _RUNNING_AUTHORS.fullmatch(text) and not (in_sequence and numbered[text] == 1)
        if not text or _NON_CONTENT.fullmatch(text) or running_authors or _CAPTION.match(text):
            continue
        if (running_header := _RUNNING_HEADER.fullmatch(text)) and header_counts[running_header[1]] > 1:
            continue
        text = re.sub(r"^Check for updates[.:]?\s*", "", text, flags=re.I)
        if not explicit_intro and (inline_abstract := _ABSTRACT.fullmatch(text)):
            yield Part(-1, "", block)
            yield Part(0, inline_abstract[1], block)
            continue
        clean = heading_title(text)
        if FRONT_PATTERN.fullmatch(clean) or _title_key(text) == title_key:
            if clean.casefold() == "abstract" and not explicit_intro:
                yield Part(-1, "", block)
            continue
        number = SECTION_PREFIX.match(text)
        standalone = "\n" not in raw.strip()
        if REFERENCES_PATTERN.fullmatch(clean) and (pending or standalone):
            yield Part(1, "", block, references=True)
            references = True
            continue
        if references:
            if not BACK_PATTERN.fullmatch(clean) or not (pending or standalone and len(clean) < 90):
                if not (keep_references and pending and _level(text, clean, pending, number, standalone)):
                    if keep_references:
                        yield Part(0, text, block, in_references=True)
                    continue
            references = False

        run_in = _RUN_IN.fullmatch(text) if pending or number or standalone else None
        if run_in and (run_in[2].casefold() != "introduction" or not explicit_intro):
            is_intro = run_in[2].casefold() == "introduction"
            yield Part(1, f"{run_in[1] or ''}{run_in[2]}", block, intro=is_intro)
            yield Part(0, run_in[3], block)
            explicit_intro |= is_intro
            continue
        if not explicit_intro and (numbered_intro := _NUMBERED_INTRO.fullmatch(text)):
            yield Part(1, f"{numbered_intro[1]}Introduction", block, intro=True)
            yield Part(0, numbered_intro[2], block)
            explicit_intro = True
            continue
        level = _level(text, clean, pending, number, standalone)
        is_intro = bool(level and INTRO_PATTERN.fullmatch(clean))
        if is_intro:
            text = f"{number[0] if number else ''}Introduction"
            explicit_intro = True
        yield Part(level, text, block, intro=is_intro)


@dataclass
class Section:
    """One addressable section of the outline. Lines count from 1 and `lines` is inclusive."""

    id: str
    title: str
    level: int
    kind: str
    start: int  # first line, counting from 0
    own_end: int  # the line where the next section of any level starts
    end: int = 0  # the line where this section and its subsections end
    parent: str | None = None
    children: list[str] = field(default_factory=list)


class Outline:
    """The sections of one paper's Markdown, with character offsets for reading them."""

    def __init__(self, text: str, sections: list[Section], lines: int):
        self.text = text
        self.sections = sections
        self.lines = lines
        self.by_id = {section.id: section for section in sections}
        self._line_offsets = [0]
        for line in text.split("\n"):
            self._line_offsets.append(min(len(text), self._line_offsets[-1] + len(line) + 1))
        self._units = {section.id: self._split(section) for section in sections}

    def offset(self, line: int) -> int:
        return self._line_offsets[min(line, len(self._line_offsets) - 1)]

    def span(self, section: Section) -> tuple[int, int]:
        return self.offset(section.start), self.offset(section.end)

    def _split(self, section: Section) -> list[tuple[int, int]]:
        """The section's own text (without subsections) as character spans of at most PART_CHARS."""
        start, end = self.offset(section.start), self.offset(section.own_end)
        parts = []
        while end - start > PART_CHARS:
            limit = start + PART_CHARS
            cut = self.text.rfind("\n\n", start, limit) + 2
            if cut < start + PART_CHARS // 2:
                cut = self.text.rfind("\n", start, limit) + 1
            if cut < start + PART_CHARS // 2:
                cut = limit
            parts.append((start, cut))
            start = cut
        parts.append((start, end))
        return parts

    def descendants(self, section: Section) -> Iterator[Section]:
        for child in section.children:
            yield self.by_id[child]
            yield from self.descendants(self.by_id[child])

    def units(self, section: Section) -> list[str]:
        """Unit ids of the section's own text: `id#1`, `id#2`, ... in reading order."""
        return [f"{section.id}#{index}" for index in range(1, len(self._units[section.id]) + 1)]

    def unit_span(self, unit: str) -> tuple[int, int]:
        section_id, _, index = unit.rpartition("#")
        return self._units[section_id][int(index) - 1]

    def main_ranges(self) -> list[tuple[int, int]]:
        """Line ranges (from 0, end exclusive) of the front matter and main text, merged."""
        ranges: list[tuple[int, int]] = []
        for section in self.sections:
            if section.kind in {"front", "main"}:
                if ranges and ranges[-1][1] == section.start:
                    ranges[-1] = (ranges[-1][0], section.own_end)
                else:
                    ranges.append((section.start, section.own_end))
        return ranges

    def entry(self, section: Section) -> dict:
        start, end = self.span(section)
        return {
            "id": section.id, "title": section.title, "level": section.level, "kind": section.kind,
            "lines": [section.start + 1, max(section.start + 1, section.end)], "offset": start,
            "chars": end - start, "tokens": tokens(end - start),
        }

    def to_json(self) -> str:
        """`to_dict` as JSON with one section per line, for outline.json."""
        data = self.to_dict()
        rows = ",\n".join(f"  {json.dumps(entry, ensure_ascii=False)}" for entry in data.pop("sections"))
        head = json.dumps(data, ensure_ascii=False)[:-1]
        return f'{head}, "sections": [\n{rows}\n]}}\n'

    def to_dict(self) -> dict:
        main = self.main_ranges()
        return {
            "chars": len(self.text), "tokens": tokens(len(self.text)), "lines": self.lines,
            "main_lines": [[start + 1, max(start + 1, end)] for start, end in main],
            "main_chars": sum(self.offset(end) - self.offset(start) for start, end in main),
            "sections": [self.entry(section) for section in self.sections],
        }


def _slug(title: str) -> str:
    slug = ""
    for word in re.findall(r"[a-z0-9]+", normalized(title))[:3]:
        if slug and len(slug) + len(word) + 1 > 24:
            break
        slug = f"{slug}-{word}" if slug else word[:24]
    return slug or "section"


def _section_title(text: str) -> str:
    """A heading without its number, or without `Appendix B` when a title follows it."""
    title = heading_title(text)
    if (match := _APPENDIX_ID.match(title)) and (rest := title[match.end():].strip(" .:")):
        return rest
    return title or text


def _number(text: str) -> str | None:
    if match := _APPENDIX_ID.match(text):
        return match[1]
    if match := SECTION_PREFIX.match(text):
        return match[1]
    return None


@dataclass
class _Heading:
    level: int
    text: str
    start: int
    references: bool = False


def _headings(markdown: str, title: str) -> tuple[list[_Heading], int | None]:
    """Headings in order, and the line where the abstract starts, if the parser found one."""
    headings: list[_Heading] = []
    abstract = None
    for part in parse(markdown, title=title, keep_references=True):
        if part.level == -1:
            abstract = part.block.start if abstract is None else abstract
        elif part.level > 0 and not part.in_references:
            text = (heading_title(plain(part.block.raw)) or "References") if part.references else part.text
            headings.append(_Heading(part.level, text, part.block.start, part.references))
    return headings, abstract


def _starts_main(heading: _Heading) -> bool:
    clean = heading_title(heading.text)
    return bool(
        heading.references or SECTION_PREFIX.match(heading.text) or MAIN_PATTERN.fullmatch(clean)
        or INTRO_PATTERN.fullmatch(clean) or is_conclusion(clean) or _APPENDIX_TITLE.match(clean)
    )


def _body_start(headings: list[_Heading], abstract: int | None) -> int:
    """Index of the first heading after the front matter (title block, authors, abstract)."""
    intro = next((i for i, heading in enumerate(headings) if INTRO_PATTERN.fullmatch(heading_title(heading.text))), None)
    if intro is not None:
        return intro
    if abstract is not None:
        return next((index for index, heading in enumerate(headings) if heading.start > abstract), len(headings))
    return next((index for index, heading in enumerate(headings) if _starts_main(heading)), 0)


def outline(markdown: str, *, title: str = "") -> Outline:
    """Build the outline of a paper's Markdown; `title` (the paper's title) keeps its heading out of it.

    Ids are section numbers (`3`, `3.2`, `B`, `B.1`) when the heading has one, else a short slug; the
    front matter (title block and abstract) is `front` and the reference list `references`. Kinds are
    `front`, `main`, `back` (acknowledgements and statements), `references` and `appendix`.
    """
    markdown = markdown.replace("\r\n", "\n").replace("\r", "\n")
    lines = markdown.split("\n")
    total = len(lines) - 1 if markdown.endswith("\n") else len(lines)
    headings, abstract = _headings(markdown, title)
    body = headings[_body_start(headings, abstract):]
    front_end = body[0].start if body else total
    sections: list[Section] = []
    if "\n".join(lines[:front_end]).strip():
        sections.append(Section("front", "Front matter", 1, "front", 0, front_end))

    def own_text(index: int, until: int) -> str:
        following = drafts[index + 1][0].start if index + 1 < len(drafts) else until
        return "\n".join(lines[drafts[index][0].start + 1:following]).strip()

    reserved = {*PRESETS, "front", "references"}
    drafts: list[tuple[_Heading, str]] = []
    for heading in body:
        if heading.references:
            base = "references"
        else:
            base = _number(heading.text) or _slug(heading_title(heading.text))
            base = f"{base}-section" if base in reserved else base
        taken = {identifier for _, identifier in drafts} | {"front"}
        if base in taken and not heading.references:
            index = next(i for i, (_, identifier) in enumerate(drafts) if identifier == base)
            text = own_text(index, heading.start)
            same_title = normalized(_section_title(drafts[index][0].text)) == normalized(_section_title(heading.text))
            if not re.sub(r"[\W\d_]+", "", text) or same_title and len(text) < 1_000:
                drafts.pop(index)  # a table-of-contents line gives its id to the real section
                taken.discard(base)
        identifier, suffix = base, 2
        while identifier in taken:
            identifier, suffix = f"{base}-{suffix}", suffix + 1
        drafts.append((heading, identifier))

    named = [
        (heading, Section(identifier, _section_title(heading.text), heading.level, "", heading.start, 0))
        for heading, identifier in drafts
    ]
    _assign_kinds(named)
    sections.extend(section for _, section in named)
    for index, section in enumerate(sections):
        section.own_end = sections[index + 1].start if index + 1 < len(sections) else total
    _link(sections)
    return Outline(markdown, sections, total)


def _assign_kinds(drafts: list[tuple[_Heading, Section]]) -> None:
    mode = "main"
    concluded = False
    stack: list[Section] = []
    for heading, section in drafts:
        while stack and stack[-1].level >= section.level:
            stack.pop()
        parent = stack[-1] if stack else None
        clean = heading_title(heading.text)
        letter = section.level == 1 and _LETTER_ID.fullmatch(section.id.split("-")[0])
        if heading.references:
            kind, mode = "references", "after"
            stack.clear()  # nothing after the reference list belongs to a section before it
        elif _APPENDIX_TITLE.match(clean) or letter and (mode != "main" or concluded) and _number(heading.text):
            kind, mode = "appendix", "appendix"
        elif parent is not None and parent.kind == "appendix":
            kind = "appendix"
        elif BACK_PATTERN.fullmatch(clean) or _STATEMENT.fullmatch(clean):
            kind = "back"
        elif mode == "after" and _LATE_MAIN.fullmatch(clean):
            kind, mode = "main", "main"
        elif parent is not None and parent.kind == "back":
            kind = "back"
        else:
            kind = "main" if mode == "main" else "appendix"
        concluded |= kind == "main" and is_conclusion(clean)
        section.kind = kind
        if kind != "references":
            stack.append(section)


def _link(sections: list[Section]) -> None:
    """Set parents, children and where each section's subtree ends; front and references stay leaves."""
    by_id = {section.id: section for section in sections}
    stack: list[Section] = []
    for section in sections:
        if section.kind in {"front", "references"}:
            stack.clear()
            continue
        while stack and stack[-1].level >= section.level:
            stack.pop()
        if stack:
            section.parent = stack[-1].id
            stack[-1].children.append(section.id)
        stack.append(section)
    for section in reversed(sections):
        ends = [section.own_end, *(by_id[child].end for child in section.children)]
        section.end = max(ends)


@dataclass
class Selection:
    """Text read for one request: the units returned and the ids still to read."""

    text: str
    sections: list[str]
    next_sections: list[str]
    chars: int


def _compress(outline: Outline, units: Iterable[str]) -> list[str]:
    """Name a whole section by its id, and anything less by its unit ids (`id#n`), in reading order."""
    wanted = set(units)
    names: list[str] = []

    def visit(section: Section) -> None:
        subtree = [*outline.units(section), *(u for d in outline.descendants(section) for u in outline.units(d))]
        if subtree and all(unit in wanted for unit in subtree):
            names.append(section.id)
            return
        own = outline.units(section)
        names.extend(unit if len(own) > 1 or section.children else section.id for unit in own if unit in wanted)
        for child in section.children:
            visit(outline.by_id[child])

    for section in outline.sections:
        if section.parent is None:
            visit(section)
    return names


def resolve(outline: Outline, request: Sequence[str]) -> list[str]:
    """Turn ids, ranges (`2..4`), unit ids (`B.2#2`) and the preset `main` into units in reading order.

    The reference list is read only when its own id is asked for.
    """
    order = {section.id: index for index, section in enumerate(outline.sections)}
    chosen: list[str] = []

    def subtree(section: Section) -> list[str]:
        members = [section, *outline.descendants(section)]
        return [unit for member in members if member.kind != "references" for unit in outline.units(member)]

    for item in request:
        item = str(item).strip()
        if item == "main":
            chosen.extend(u for s in outline.sections if s.kind in {"front", "main"} for u in outline.units(s))
        elif ".." in item:
            first, _, last = item.partition("..")
            for name in (first, last):
                if name not in outline.by_id:
                    raise ValueError(_unknown(name))
            start, stop = outline.by_id[first], outline.by_id[last]
            if order[stop.id] < order[start.id]:
                raise ValueError(f"Range {item} runs backwards; give the earlier id first")
            last_index = max([order[stop.id], *(order[d.id] for d in outline.descendants(stop))])
            for section in outline.sections[order[start.id]:last_index + 1]:
                if section.kind != "references":
                    chosen.extend(outline.units(section))
        elif "#" in item:
            section_id, _, index = item.rpartition("#")
            section = outline.by_id.get(section_id)
            if section is None:
                raise ValueError(_unknown(section_id))
            if not index.isdigit() or not 1 <= int(index) <= len(outline.units(section)):
                raise ValueError(f"{section_id} has parts #1 to #{len(outline.units(section))}")
            chosen.append(f"{section_id}#{int(index)}")
        elif item in outline.by_id:
            section = outline.by_id[item]
            chosen.extend(outline.units(section) if section.kind == "references" else subtree(section))
        else:
            raise ValueError(_unknown(item))
    position = {unit: index for index, unit in enumerate(u for s in outline.sections for u in outline.units(s))}
    return sorted(dict.fromkeys(chosen), key=position.__getitem__)


def _unknown(name: str) -> str:
    return f"No section {name!r} in the outline; use an outline id, a range such as 2..4, or main"


def first_units(outline: Outline) -> list[str]:
    """What a first look covers: the front matter and the introduction (else the first main section)."""
    main = [section for section in outline.sections if section.kind == "main"]
    intro = next((s for s in main if s.parent is None and INTRO_PATTERN.fullmatch(s.title)), None)
    chosen = [s for s in outline.sections if s.kind == "front"]
    if intro is not None:
        chosen.append(intro)
    elif main and not chosen:
        chosen.append(main[0])
    if not chosen:
        chosen = outline.sections[:1]
    return resolve(outline, [section.id for section in chosen])


def select(outline: Outline, units: Sequence[str], budget: int, *, then: Sequence[str] = ()) -> Selection:
    """Read units in order until the next one would pass `budget` characters.

    Units left over, then `then` (units the caller wants read next), become `next_sections`.
    """
    taken: list[str] = []
    pieces: list[str] = []
    used = 0
    previous_end = None
    for unit in units:
        start, end = outline.unit_span(unit)
        section_id, _, index = unit.rpartition("#")
        prefix = ""
        if previous_end is not None and start != previous_end:
            prefix = "[…]\n\n"  # every piece ends at a line break
        if index != "1":
            prefix += f"[{section_id} continued, part {index} of {len(outline.units(outline.by_id[section_id]))}]\n\n"
        piece = prefix + outline.text[start:end]
        if used + len(piece) > budget:
            break
        pieces.append(piece)
        taken.append(unit)
        used += len(piece)
        previous_end = end
    done = set(taken)
    left = list(dict.fromkeys(unit for unit in [*units, *then] if unit not in done))
    text = "".join(pieces)
    return Selection(text, _compress(outline, taken), _compress(outline, left), len(text))


def read(outline: Outline, request: Sequence[str] | None, budget: int) -> Selection:
    """Read a request within `budget` characters.

    With no request (a first look), read the front matter and introduction and name the rest of the main text
    in `next_sections`. `main` reads the main text from the front matter on, as far as it fits.
    """
    if request:
        return select(outline, resolve(outline, request), budget)
    return select(outline, first_units(outline), budget, then=resolve(outline, ["main"]))
