"""Convert JATS XML (PMC, bioRxiv) to the Markdown the outline parser reads.

The title becomes `# Title`, the abstract one paragraph under `## Abstract`, and each body section a
numbered heading one level deeper per nesting (`## 2 Results`, `### 2.1 ...`). Body text before the
first titled section is the introduction, as is a first section that has no title or is titled "Main"
(Nature journals): it is written under `## 1 Introduction`. Back matter (acknowledgements, notes,
statements, the reference list) follows under unnumbered headings. Figure and table captions are kept
as `Fig. 1: ...` and `Table 1: ...` paragraphs, tables as Markdown tables and formulas as TeX when the
XML carries it.
"""

import re
from dataclasses import dataclass
from xml.etree import ElementTree

from .download import ExtractionError
from .sections import BACK_PATTERN

_SKIPPED_ABSTRACTS = {
    "graphical", "teaser", "toc", "author-highlights", "highlights", "precis", "editor", "editor-summary",
    "key-points", "web-summary", "short", "summary-for-lay-public", "lay-summary",
}
_INTRO_TITLES = {"", "main"}
_NOT_FULL_TEXT = {"full text availability"}
_SKIP = {
    "label", "title", "graphic", "inline-graphic", "media", "supplementary-material", "alternatives-off",
    "object-id", "processing-meta", "permissions", "funding-group",
}
_BLOCKS = {
    "p", "sec", "fig", "fig-group", "table-wrap", "table-wrap-group", "list", "disp-formula", "disp-quote",
    "boxed-text", "statement", "preformat", "code", "def-list", "ref-list", "array",
}
_CITATION = re.compile(r"[\d\s,–—-]+")


def _local(tag: object) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _children(node: ElementTree.Element, name: str) -> list[ElementTree.Element]:
    return [child for child in node if _local(child.tag) == name]


def _child(node: ElementTree.Element | None, name: str) -> ElementTree.Element | None:
    if node is None:
        return None
    return next((child for child in node if _local(child.tag) == name), None)


def _find(node: ElementTree.Element, path: str) -> ElementTree.Element | None:
    for name in path.split("/"):
        node = _child(node, name)
        if node is None:
            return None
    return node


def _squash(text: str) -> str:
    return " ".join(text.split())


def _tex(node: ElementTree.Element) -> str | None:
    """The TeX of a formula: its `tex-math`, without PMC's `\\documentclass` wrapper, else MathML alttext."""
    for item in node.iter():
        if _local(item.tag) == "tex-math" and (text := "".join(item.itertext()).strip()):
            if match := re.search(r"\\begin\{document\}(.*)\\end\{document\}", text, re.S):
                text = match[1]
            return text.strip().strip("$").strip()
    for item in node.iter():
        if _local(item.tag) == "math" and (alternate := item.get("alttext")):
            return alternate.strip()
    return None


def _inline(node: ElementTree.Element) -> str:
    """The node's text with inline markup, without its block children."""
    parts = [node.text or ""]
    for child in node:
        parts.append(_inline_element(child))
        parts.append(child.tail or "")
    return "".join(parts)


def _inline_element(node: ElementTree.Element) -> str:
    name = _local(node.tag)
    if name in _SKIP or name in _BLOCKS:
        return ""
    if name == "inline-formula":
        tex = _tex(node)
        return f"${tex}$" if tex else _squash("".join(node.itertext()))
    if name in {"italic", "bold"}:
        body = _inline(node).strip()
        marker = "*" if name == "italic" else "**"
        return f"{marker}{body}{marker}" if body else ""
    if name == "sup":
        body = _squash(_inline(node))
        citations = [child for child in node if _local(child.tag) == "xref" and child.get("ref-type") == "bibr"]
        if citations and _CITATION.fullmatch(body):
            return f"[{body}]"
        return f"^{body}" if body else ""
    if name == "sub":
        body = _squash(_inline(node))
        return f"_{body}" if body else ""
    if name == "break":
        return " "
    if name in {"math", "tex-math"}:
        tex = _tex(node)
        return f"${tex}$" if tex else ""
    if name == "alternatives":
        tex = _tex(node)
        return f"${tex}$" if tex else ""
    return _inline(node)


def _paragraphs(node: ElementTree.Element, level: int, number: list[int]) -> list[str]:
    """Blocks of Markdown for a node whose children may mix inline text and blocks (a `p` with a list)."""
    blocks: list[str] = []
    run = [node.text or ""]

    def flush() -> None:
        text = _squash("".join(run))
        if text:
            blocks.append(text)
        run.clear()

    for child in node:
        if _local(child.tag) in _BLOCKS:
            flush()
            blocks.extend(_block(child, level, number))
        else:
            run.append(_inline_element(child))
        run.append(child.tail or "")
    flush()
    return blocks


def _caption(node: ElementTree.Element, default: str) -> str:
    label = _squash("".join(_child(node, "label").itertext())) if _child(node, "label") is not None else default
    caption = _child(node, "caption")
    text = ""
    if caption is not None:
        title = _child(caption, "title")
        text = " ".join(filter(None, [
            _squash(_inline(title)) if title is not None else "",
            *(_squash(_inline(paragraph)) for paragraph in _children(caption, "p")),
        ]))
    label = label.rstrip(".:|") if label else default
    return f"{label}: {text}" if text else ""


def _cell(node: ElementTree.Element) -> str:
    return _squash(_inline(node) + " ".join(
        _squash(_inline(child)) for child in node if _local(child.tag) in {"p", "list"}
    )).replace("|", r"\|")


def _table(node: ElementTree.Element) -> str:
    rows = []
    header = False
    for row in node.iter():
        if _local(row.tag) != "tr":
            continue
        cells = [cell for cell in row if _local(cell.tag) in {"td", "th"}]
        if not cells:
            continue
        if not rows:
            header = any(_local(cell.tag) == "th" for cell in cells)
        rows.append([_cell(cell) for cell in cells])
    if not rows:
        return ""
    width = max(map(len, rows))
    if not header:
        rows.insert(0, [""] * width)
    rows.insert(1, ["---"] * width)
    return "\n".join("| " + " | ".join(row + [""] * (width - len(row))) + " |" for row in rows)


def _block(node: ElementTree.Element, level: int, number: list[int]) -> list[str]:
    name = _local(node.tag)
    if name == "p":
        return _paragraphs(node, level, number)
    if name == "sec":
        return _section(node, level, number)
    if name in {"fig", "table-wrap"}:
        blocks = [caption] if (caption := _caption(node, "Figure" if name == "fig" else "Table")) else []
        if name == "table-wrap":
            blocks.extend(table for item in node.iter() if _local(item.tag) == "table" and (table := _table(item)))
            for foot in node.iter():
                if _local(foot.tag) == "table-wrap-foot":
                    blocks.extend(text for paragraph in foot.iter() if _local(paragraph.tag) == "p"
                                  and (text := _squash(_inline(paragraph))))
        return blocks
    if name in {"fig-group", "table-wrap-group", "disp-quote", "boxed-text", "statement"}:
        return [text for child in node for text in _block(child, level, number)]
    if name == "list":
        ordered = node.get("list-type") in {"order", "alpha-lower", "alpha-upper", "roman-lower", "roman-upper"}
        items = []
        for index, item in enumerate(_children(node, "list-item"), start=1):
            text = " ".join(_block_text(child, level, number) for child in item if _local(child.tag) != "label")
            items.append(f"{f'{index}.' if ordered else '-'} {_squash(text)}")
        return ["\n".join(items)] if items else []
    if name == "def-list":
        return [f"{_squash(''.join(item.itertext()))}" for item in _children(node, "def-item")]
    if name == "disp-formula":
        tex = _tex(node)
        return [f"$${tex}$$"] if tex else []
    if name in {"preformat", "code"}:
        return ["```\n" + "".join(node.itertext()).strip("\n") + "\n```"]
    if name in _SKIP:
        return []
    return _paragraphs(node, level, number)


def _block_text(node: ElementTree.Element, level: int, number: list[int]) -> str:
    return " ".join(_block(node, level, number)) if _local(node.tag) in _BLOCKS else _squash(_inline_element(node))


def _title(node: ElementTree.Element) -> str:
    title = _child(node, "title")
    return _squash(_inline(title)) if title is not None else ""


def _numbered(title: str) -> bool:
    return not BACK_PATTERN.fullmatch(title)


def _section(node: ElementTree.Element, level: int, number: list[int], title: str | None = None) -> list[str]:
    """A section's heading and content; subsections are numbered below it."""
    title = _title(node) if title is None else title
    blocks: list[str] = []
    if title:
        label = ".".join(map(str, number)) if number else ""
        blocks.append(f"{'#' * min(level, 6)} {label + ' ' if label else ''}{title}")
    blocks.extend(_contents([child for child in node if _local(child.tag) != "title"], level + 1, number))
    return blocks


def _contents(children: list[ElementTree.Element], level: int, number: list[int]) -> list[str]:
    """Blocks and subsections in order; titled subsections of a numbered section are numbered below it."""
    blocks: list[str] = []
    counter = 0
    for child in children:
        name = _local(child.tag)
        if name == "sec":
            title = _title(child)
            if title and number and _numbered(title):
                counter += 1
                blocks.extend(_section(child, level, [*number, counter], title))
            else:
                blocks.extend(_section(child, level, [], title))
        elif name not in _SKIP:
            blocks.extend(_block(child, level, number))
    return blocks


def _body(body: ElementTree.Element) -> list[str]:
    """The body's sections, with an untitled lead (or a first section titled Main) as the introduction."""
    lead: list[ElementTree.Element] = []
    sections: list[ElementTree.Element] = []
    for child in body:
        if _local(child.tag) == "sec" and (sections or _title(child).casefold() not in _INTRO_TITLES):
            sections.append(child)
        elif sections and _local(child.tag) != "sec":
            sections.append(child)
        else:
            lead.append(child)
    blocks: list[str] = []
    counter = 0
    if lead:
        counter = 1
        blocks.append("## 1 Introduction")
        blocks.extend(_contents(
            [item for child in lead for item in (
                [grandchild for grandchild in child if _local(grandchild.tag) != "title"]
                if _local(child.tag) == "sec" else [child]
            )], 3, [1],
        ))
    for child in sections:
        if _local(child.tag) != "sec":
            blocks.extend(_block(child, 3, []))
            continue
        title = _title(child)
        if title and _numbered(title):
            counter += 1
            blocks.extend(_section(child, 2, [counter], title))
        else:
            blocks.extend(_section(child, 2, [], title))
    return blocks


def _back(back: ElementTree.Element) -> list[str]:
    blocks: list[str] = []
    for child in back:
        name = _local(child.tag)
        if name == "ack":
            blocks.extend(_section(child, 2, [], _title(child) or "Acknowledgements"))
        elif name == "ref-list":
            blocks.append(f"## {_title(child) or 'References'}")
            for reference in child.iter():
                if _local(reference.tag) != "ref":
                    continue
                citation = next((item for item in reference if _local(item.tag) in {
                    "mixed-citation", "element-citation", "citation", "nlm-citation",
                }), None)
                if citation is None:
                    continue
                label = _child(reference, "label")
                text = _squash("".join(citation.itertext()))
                prefix = f"{_squash(''.join(label.itertext())).rstrip('.')}. " if label is not None else ""
                if text:
                    blocks.append(f"{prefix}{text}")
        elif name in {"sec", "notes", "app", "glossary", "fn-group", "app-group", "bio"}:
            title = _title(child)
            if name == "app-group":
                blocks.extend(text for app in child for text in (
                    _section(app, 2, [], _title(app) or "Appendix") if _local(app.tag) in {"app", "sec"} else []
                ))
                continue
            if name == "fn-group" and not title:
                title = "Notes"
            if name == "glossary":
                continue
            blocks.extend(_section(child, 2, [], title or ("Appendix" if name == "app" else "")))
    return blocks


def _abstract(meta: ElementTree.Element | None) -> str:
    if meta is None:
        return ""
    for abstract in _children(meta, "abstract"):
        if (abstract.get("abstract-type") or "").casefold() in _SKIPPED_ABSTRACTS:
            continue
        parts = []
        for child in abstract:
            name = _local(child.tag)
            if name == "sec":
                # A structured abstract's labels (Background, Results, ...) would read as headings; keep its text.
                if _title(child).casefold().startswith("supplementary"):
                    continue
                parts.append(" ".join(_squash(_inline(item)) for item in child if _local(item.tag) == "p"))
            elif name == "p":
                parts.append(_squash(_inline(child)))
        if text := _squash(" ".join(parts)):
            return text
    return ""


def _article(root: ElementTree.Element) -> ElementTree.Element:
    if _local(root.tag) == "article":
        return root
    found = next((item for item in root.iter() if _local(item.tag) == "article"), None)
    if found is None:
        raise ExtractionError("XML holds no JATS article")
    return found


def is_full_text(body: ElementTree.Element | None) -> bool:
    """Whether a JATS body holds the article: not missing, and not only PMC's "Full Text Availability" notice."""
    if body is None:
        return False
    sections = _children(body, "sec")
    titles = {_title(section).casefold() for section in sections}
    if sections and titles <= _NOT_FULL_TEXT and len(sections) == len(list(body)):
        return False
    return bool(_squash("".join(body.itertext())))


@dataclass(frozen=True)
class Converted:
    """An article's Markdown, its title, and whether the XML describes a preprint (bioRxiv, PMC's preprints)."""

    markdown: str
    title: str
    preprint: bool


_PREPRINT_SERVERS = re.compile(r"biorxiv|medrxiv|research square|arxiv|preprints", re.I)


def _is_preprint(article: ElementTree.Element) -> bool:
    if (article.get("article-type") or "").casefold() == "preprint":
        return True
    journal = _find(article, "front/journal-meta")
    names = " ".join(_squash("".join(node.itertext())) for node in (journal.iter() if journal is not None else ())
                     if _local(node.tag) in {"journal-title", "journal-id", "publisher-name"})
    return bool(_PREPRINT_SERVERS.search(names))


def jats_markdown(content: bytes) -> Converted:
    """The article as Markdown, with its title; raise `ExtractionError` when the XML holds no full text."""
    try:
        root = ElementTree.fromstring(content)
    except ElementTree.ParseError as exc:
        raise ExtractionError(f"could not parse JATS XML ({exc})") from None
    article = _article(root)
    body = _child(article, "body")
    if not is_full_text(body):
        raise ExtractionError("XML has no full text (no body, or only a full-text availability notice)")
    meta = _find(article, "front/article-meta")
    title_node = _find(meta, "title-group/article-title") if meta is not None else None
    title = _squash(_inline(title_node)) if title_node is not None else ""
    blocks = [f"# {title}"] if title else []
    if abstract := _abstract(meta):
        blocks += ["## Abstract", abstract]
    blocks += _body(body)
    if (back := _child(article, "back")) is not None:
        blocks += _back(back)
    markdown = "\n\n".join(block for block in blocks if block.strip())
    return Converted(markdown + "\n", title, _is_preprint(article))
