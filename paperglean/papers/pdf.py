"""Parse paper PDFs and render pages containing figure captions."""

import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from liteparse import LiteParse

_CAPTION = re.compile(
    r"^[ \t]*(?:Figure|Fig\.)[ \t]+([0-9]+[a-z]?)"
    r"(?:[ \t]*[.:–—-][ \t]*|[ \t]+|$)(.*)$", re.I,
)
_SENTENCE_END = re.compile(r"[.!?][\"”’]?(?=\s|$)")
_ABBREVIATIONS = ("fig.", "eq.", "ref.", "et al.", "e.g.", "i.e.", "no.", "vs.")


def pdf_parser() -> LiteParse:
    return LiteParse(
        output_format="markdown", ocr_enabled=False, keep_headers_footers=False,
        num_workers=1, extract_images=False, quiet=True, dpi=150,
    )


def page_markdown(pages) -> str:
    return "\n\n".join(f"<!-- page {page.page_num} -->\n\n{(page.markdown or '').strip()}" for page in pages)


def _sentence_end(text: str) -> int | None:
    for match in _SENTENCE_END.finditer(text):
        prefix = text[:match.end()]
        if not prefix.lower().endswith(_ABBREVIATIONS):
            return match.end()
    return None


def figure_index(pages) -> list[dict]:
    entries = []
    for page in pages:
        lines = page.text.splitlines()
        for index, line in enumerate(lines):
            match = _CAPTION.match(line)
            if not match:
                continue
            caption = match[2].strip()
            for continuation in lines[index + 1:]:
                if _sentence_end(caption) or not continuation.strip() or _CAPTION.match(continuation):
                    break
                caption = f"{caption} {continuation.strip()}".lstrip()
            entries.append({
                "figure": f"Figure {match[1]}", "page": page.page_num,
                "caption": caption[:_sentence_end(caption)],
                "file": f"figures/page-{page.page_num}.png",
            })
    return entries


def render_figures(
    parser: LiteParse, document: bytes, entries: list[dict], directory: Path,
) -> dict[int, bytes]:
    if not entries:
        return {}
    numbers = sorted({entry["page"] for entry in entries})
    with NamedTemporaryFile(suffix=".pdf", dir=directory) as pending:
        pending.write(document)
        pending.flush()
        images = parser.screenshot(pending.name, page_numbers=numbers)
    return {image.page_num: image.image_bytes for image in images}
