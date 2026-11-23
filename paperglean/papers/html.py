"""Convert arXiv LaTeXML articles to readable Markdown."""

import re

from lxml import etree
from lxml import html

from paperglean.papers.download import ExtractionError

_SKIP = {"nav", "script", "style", "footer", "svg", "img"}
_HEADINGS = {f"h{level}": level for level in range(1, 7)}


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", r"\|")


def _table(node) -> str:
    rows = []
    header = False
    for row in node.xpath("./tr | ./thead/tr | ./tbody/tr | ./tfoot/tr"):
        cells = row.xpath("./th | ./td")
        if cells:
            if not rows:
                header = any(cell.tag == "th" for cell in cells)
            rows.append([_cell(_children(cell)) for cell in cells])
    if not rows:
        return ""
    width = max(map(len, rows))
    if not header:
        rows.insert(0, [])
    rows.insert(1, ["---"] * width)
    return "\n\n" + "\n".join(
        "| " + " | ".join(row + [""] * (width - len(row))) + " |" for row in rows
    ) + "\n\n"


def _list(node) -> str:
    ordered = node.tag == "ol" or "ltx_enumerate" in node.get("class", "").split()
    lines = []
    for index, item in enumerate(node.findall("li"), start=1):
        marker = f"{index}. " if ordered else "- "
        body = _children(item).strip()
        body = body.replace("\n", "\n" + " " * len(marker))
        lines.append(marker + body)
    return "\n\n" + "\n".join(lines) + "\n\n"


def _children(node) -> str:
    content = [re.sub(r"\s+", " ", node.text or "")]
    for child in node:
        content.extend((_render(child), re.sub(r"\s+", " ", child.tail or "")))
    return "".join(content)


def _render(node) -> str:
    tag = node.tag
    classes = set(node.get("class", "").split())
    if tag in _SKIP or classes & {"ltx_TOC", "ltx_page_footer", "ltx_tag_item"}:
        return ""
    if tag == "math" and (alternate := node.get("alttext")):
        if node.get("display") == "block" or classes & {"ltx_Math_display"}:
            return f"\n\n$${alternate}$$\n\n"
        return f"${alternate}$"
    if tag == "table":
        if any(item.startswith("ltx_eqn") for item in classes):
            for math in node.iter("math"):
                if math.get("alttext"):
                    math.set("display", "block")
            return _children(node)
        return _table(node)
    if tag in {"ul", "ol"}:
        return _list(node)
    if tag == "br":
        return "\n"
    if tag == "pre":
        return "\n\n```\n" + node.text_content().strip("\n") + "\n```\n\n"
    body = _children(node)
    if tag in _HEADINGS:
        return f"\n\n{'#' * _HEADINGS[tag]} {' '.join(body.split())}\n\n"
    if tag in {"figcaption", "caption"}:
        return f"\n\n{' '.join(body.split())}\n\n"
    if tag in {"article", "section", "p", "div", "figure", "header", "blockquote", "tr"}:
        return f"\n\n{body.strip()}\n\n" if body.strip() else ""
    if tag in {"em", "i", "strong", "b", "code"} and body.strip():
        marker = {"em": "*", "i": "*", "strong": "**", "b": "**", "code": "`"}[tag]
        return f"{marker}{body.strip()}{marker}"
    return body


def html_markdown(document: bytes) -> str:
    try:
        page = html.document_fromstring(document, parser=html.HTMLParser(encoding="utf-8", remove_comments=True))
        article = page.find(".//article")
        if article is None:
            raise ExtractionError("HTML has no article body")
        body = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)*", "\n\n", _render(article)).strip()
    except (etree.ParserError, RecursionError) as exc:
        raise ExtractionError("could not parse HTML article") from exc
    if not body:
        raise ExtractionError("HTML article contains no text")
    return body
