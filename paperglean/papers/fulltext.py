"""Find a paper's full text for screening and deep reading, outline it, and render its figure pages.

The fetchers in `fetchers` each try one source; settings (`fetch_order`) pick which run and in what order.
"""

import dataclasses
import json
import logging
import re
import shutil
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path

import httpx
from liteparse import ParseError

from .config import DEFAULT_FETCH_ORDER
from .config import PaperSettings as Settings
from .download import ExtractionError, TransientPDFError
from .errors import SourceError
from .fetchers import Document, FetchContext, get_fetcher, is_transient, validate_order
from .locks import lock_directory
from .models import SourceRecord
from .pdf import figure_index, page_markdown, pdf_parser, render_figures
from .rate import source_client
from .sections import outline

__all__ = [
    "Document", "FetchContext", "documents", "fetch", "fetch_order", "http_client", "is_transient", "read_documents",
]

_FAILURES = (ExtractionError, SourceError, ParseError, RecursionError)
_log = logging.getLogger(__name__)


def http_client(settings: Settings) -> httpx.Client:
    """Open a client that observes the shared paper source rate limits."""
    return source_client(timeout=60, follow_redirects=True)


def fetch_order(settings: Settings, order: Sequence[str] | None = None) -> tuple[str, ...]:
    """The fetchers to run: an explicit order, else the settings' order, checked against the registry."""
    return validate_order(list(order) if order else list(getattr(settings, "fetch_order", DEFAULT_FETCH_ORDER)))


def read_documents(
    ctx: FetchContext, failures: dict[str, Exception], *, order: Sequence[str] | None = None,
) -> Iterator[Document]:
    """Yield readable versions from each fetcher in order, recording each failure under the fetcher's name.

    A fetcher that raises an unexpected exception is logged and recorded as a transient
    failure, so the run continues and a later day retries the paper.
    """
    parser = None
    for name in fetch_order(ctx.settings, order):
        attempt = get_fetcher(name)
        try:
            result = attempt(ctx)
            if result is None:
                continue
            if isinstance(result, Document):
                document = result if result.source == name else dataclasses.replace(result, source=name)
            elif isinstance(result, bytes | bytearray):
                parser = parser or pdf_parser()
                pages = tuple(parser.parse(bytes(result)).pages)
                if not any(page.markdown and page.markdown.strip() for page in pages):
                    raise ExtractionError("PDF contains no text")
                document = Document(name, page_markdown(pages), bytes(result), pages)
            else:
                raise TypeError(f"returned {type(result).__name__}, not PDF bytes, a Document or None")
        except _FAILURES as exc:
            failures[name] = exc
            continue
        except Exception as exc:  # a fetcher bug must not stop the chain or fail the paper for good
            _log.warning("Full-text fetcher %s failed unexpectedly: %s: %s", name, type(exc).__name__, exc,
                         exc_info=True)
            failures[name] = TransientPDFError(f"fetcher error ({type(exc).__name__}: {exc})")
            continue
        yield document


def documents(
    client: httpx.Client, record: SourceRecord, settings: Settings, failures: dict[str, Exception], *,
    order: Sequence[str] | None = None,
) -> Iterator[Document]:
    """Yield readable versions in fetch order (`order`, else `settings.fetch_order`), recording each failure."""
    return read_documents(FetchContext(client, record, settings), failures, order=order)


def _default_directory(record: SourceRecord, identifier: str | None) -> Path:
    label, value = next(
        ((kind, value) for kind, value in (
            ("arxiv", identifier), ("openreview", record.openreview_id), ("doi", record.doi),
            ("openalex", record.openalex_id), ("s2", record.s2_id),
        ) if value),
        (record.source, record.source_id),
    )
    key = re.sub(r"[^a-zA-Z0-9._-]+", "-", f"{label}-{value}")[:200]
    return Path(tempfile.gettempdir()) / "paperglean" / key


def _write_output(directory: Path, markdown: str, metadata: dict, parser, document, pages) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with lock_directory(directory), tempfile.TemporaryDirectory(dir=directory, prefix=".fetch-") as staging:
        pending = Path(staging)
        entries = figure_index(pages)
        try:
            images = render_figures(parser, document, entries, pending)
        except (ParseError, OSError) as exc:
            metadata["failures"]["figures"] = f"render failed ({type(exc).__name__})"
            images = {}
        if entries and {entry["page"] for entry in entries} - images.keys():
            metadata["failures"].setdefault("figures", "some requested pages could not be rendered")
        entries = [entry for entry in entries if entry["page"] in images]
        if not entries:
            metadata["failures"].setdefault("figures", "no figure captions found" if pages else "no usable PDF")
        figures = pending / "figures"
        if pages:
            figures.mkdir()
            for number, image in images.items():
                (figures / f"page-{number}.png").write_bytes(image)
            (figures / "index.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        text = markdown.rstrip() + "\n"
        (pending / "paper.md").write_text(text, encoding="utf-8")
        (pending / "outline.json").write_text(outline(text, title=metadata.get("title") or "").to_json(), encoding="utf-8")
        (pending / "meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        previous = directory / "figures"
        if previous.is_dir() and not previous.is_symlink():
            shutil.rmtree(previous)
        else:
            previous.unlink(missing_ok=True)
        if pages:
            figures.replace(previous)
        for filename in ("paper.md", "outline.json", "meta.json"):
            (pending / filename).replace(directory / filename)


def fetch(
    record: SourceRecord, metadata: dict, settings: Settings, out: Path | None, *,
    metadata_failures: dict[str, str] | None = None, order: Sequence[str] | None = None,
) -> Path:
    """Save the first readable text, plus figure pages from the first usable PDF.

    `order` runs only those fetchers, in that order, instead of the settings' order.
    """
    failures: dict[str, Exception] = {}
    text = figures = None
    selected = fetch_order(settings, order)
    with http_client(settings) as client:
        ctx = FetchContext(client, record, settings)
        for document in read_documents(ctx, failures, order=selected):
            text = text or document
            if document.pdf:
                figures = document
                break
    identifier = ctx.resolved_arxiv_id
    if identifier and not record.arxiv_id:
        metadata.setdefault("ids", {})["arxiv"] = identifier
    if text is None:
        details = "; ".join(f"{step}: {reason}" for step, reason in failures.items())
        raise ExtractionError(f"No full text found. {details}")
    directory = out or _default_directory(record, identifier)
    _write_output(directory, text.markdown, {
        **metadata, "text_source": text.source, "figure_source": figures and figures.source,
        "failures": {**(metadata_failures or {}), **{step: str(reason) for step, reason in failures.items()}},
    }, pdf_parser(), figures.pdf if figures else b"", figures.pages if figures else [])
    return directory.resolve()
