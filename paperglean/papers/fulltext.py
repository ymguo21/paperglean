"""Find a paper's full text for screening and deep reading, outline it, and render its figure pages.

The fetchers in `fetchers` each try one source. Every fetch runs one route, `ml` or `ai4bio`, and settings
(`fetch_routes`) say which fetchers each route runs and in what order.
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

from .config import DEFAULT_FETCH_ROUTES, ROUTE_PAPERS, check_route, other_route
from .config import PaperSettings as Settings
from .download import ExtractionError, TransientPDFError
from .errors import SourceError
from .fetchers import Document, FetchContext, fetcher_version, get_fetcher, is_transient, validate_order
from .locks import lock_directory
from .models import SourceRecord
from .pdf import figure_index, page_markdown, pdf_parser, render_figures
from .rate import source_client
from .sections import outline

__all__ = [
    "Document", "FetchContext", "documents", "fetch", "fetch_order", "http_client", "is_transient", "not_found",
    "read_documents",
]

_FAILURES = (ExtractionError, SourceError, ParseError, RecursionError)
_log = logging.getLogger(__name__)


def http_client(settings: Settings) -> httpx.Client:
    """Open a client that observes the shared paper source rate limits."""
    return source_client(timeout=60, follow_redirects=True)


def fetch_order(settings: Settings, route: str, order: Sequence[str] | None = None) -> tuple[str, ...]:
    """The fetchers to run: an explicit order, else the route's order in settings, checked against the registry."""
    route = check_route(route)
    if order:
        return validate_order(list(order))
    routes = getattr(settings, "fetch_routes", DEFAULT_FETCH_ROUTES)
    return validate_order(list(routes[route]))


def read_documents(
    ctx: FetchContext, failures: dict[str, Exception], *, order: Sequence[str] | None = None,
) -> Iterator[Document]:
    """Yield readable versions from each fetcher in order, recording each failure under the fetcher's name.

    A fetcher that raises an unexpected exception is logged and recorded as a transient
    failure, so the run continues and a later day retries the paper.
    """
    parser = None
    for name in fetch_order(ctx.settings, ctx.route, order):
        attempt = get_fetcher(name)
        try:
            result = attempt(ctx)
            if result is None:
                continue
            if isinstance(result, Document):
                document = result if result.source == name else dataclasses.replace(result, source=name)
                if document.pdf and not document.pages:
                    parser = parser or pdf_parser()
                    try:
                        document = dataclasses.replace(document, pages=tuple(parser.parse(document.pdf).pages))
                    except ParseError:
                        document = dataclasses.replace(document, pdf=b"")  # keep the text without figure pages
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
        if document.version is None:
            document = dataclasses.replace(document, version=fetcher_version(name))
        yield document


def documents(
    client: httpx.Client, record: SourceRecord, settings: Settings, failures: dict[str, Exception], *,
    route: str, order: Sequence[str] | None = None, figures: bool = True,
) -> Iterator[Document]:
    """Yield readable versions in the route's order (or `order`), recording each failure.

    `figures=False` tells fetchers that only the text is wanted, as screening needs.
    """
    return read_documents(FetchContext(client, record, settings, check_route(route), figures), failures, order=order)


def not_found(route: str, failures: dict[str, Exception]) -> str:
    """Why a route found no text, and which papers the other route is for."""
    details = "; ".join(f"{step}: {reason}" for step, reason in failures.items())
    other = other_route(route)
    return (f"No full text found on the {route} route. {details}. "
            f"The {other} route is for {ROUTE_PAPERS[other]}; try --route {other} if the paper is one of those.")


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
    record: SourceRecord, metadata: dict, settings: Settings, out: Path | None, *, route: str,
    metadata_failures: dict[str, str] | None = None, order: Sequence[str] | None = None,
) -> Path:
    """Save the first readable text, plus figure pages from the first usable PDF.

    `route` (`ml` or `ai4bio`) chooses the fetchers; `order` runs only those fetchers, in that order,
    instead of the route's. meta.json records the route, the text's source and whether that text is the
    published version or a preprint (`text_version`, null when the source does not say).
    """
    failures: dict[str, Exception] = {}
    text = figures = None
    route = check_route(route)
    selected = fetch_order(settings, route, order)
    with http_client(settings) as client:
        ctx = FetchContext(client, record, settings, route)
        for document in read_documents(ctx, failures, order=selected):
            text = text or document
            if document.pdf:
                figures = document
                break
    identifier = ctx.resolved_arxiv_id
    if identifier and not record.arxiv_id:
        metadata.setdefault("ids", {})["arxiv"] = identifier
    if text is None:
        raise ExtractionError(not_found(route, failures))
    directory = out or _default_directory(record, identifier)
    _write_output(directory, text.markdown, {
        **metadata, "route": route, "text_source": text.source, "text_version": text.version,
        "figure_source": figures and figures.source,
        "failures": {**(metadata_failures or {}), **{step: str(reason) for step, reason in failures.items()}},
    }, pdf_parser(), figures.pdf if figures else b"", figures.pages if figures else [])
    return directory.resolve()
