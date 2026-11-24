"""Find a paper's full text for screening and deep reading, and render its figure pages."""

import gzip
import io
import json
import re
import shutil
import tarfile
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import httpx
from liteparse import ParseError

from paperglean.config import Settings
from paperglean.models import SourceRecord
from paperglean.papers import arxiv, openreview, pubmed, s2
from paperglean.papers.download import ExtractionError, TransientPDFError, download_bytes, download_pdf, fetch_html
from paperglean.papers.errors import SourceError, retryable_status, source_errors
from paperglean.papers.html import html_markdown
from paperglean.papers.pdf import figure_index, page_markdown, pdf_parser, render_figures
from paperglean.papers.rate import PacingError, source_client
from paperglean.paths import lock_directory
from paperglean.sources.openreview_auth import LOGIN_COMMAND, OpenReviewAuthError
from paperglean.store.db import normalize_title

_PDF_FAILURES = (ExtractionError, SourceError, ParseError, RecursionError)


def _pdf_from_tgz(package: bytes, max_bytes: int) -> bytes:
    unpacked_limit = 2 * max_bytes
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(package)) as archive:
            contents = archive.read(unpacked_limit + 1)
        if len(contents) > unpacked_limit:
            raise ExtractionError(f"Unpacked PMC package exceeds {unpacked_limit} bytes")
        with tarfile.open(fileobj=io.BytesIO(contents), mode="r:") as archive:
            members = archive.getmembers()
            stems = {Path(member.name).stem for member in members if member.name.lower().endswith(".nxml")}
            pdfs = [
                member for member in members
                if member.isfile() and member.name.lower().endswith(".pdf") and member.size <= max_bytes
            ]
            for member in sorted(pdfs, key=lambda member: (Path(member.name).stem not in stems, member.name)):
                with archive.extractfile(member) as stream:
                    document = stream.read(max_bytes + 1)
                if len(document) <= max_bytes and document.startswith(b"%PDF"):
                    return document
    except (OSError, EOFError, tarfile.TarError):
        raise ExtractionError("Invalid PMC package") from None
    raise ExtractionError("No usable PDF in the PMC package")


def _pmc_pdf(client: httpx.Client, record: SourceRecord, settings: Settings) -> bytes:
    key = settings.env.get("NCBI_API_KEY")
    identifier = pubmed.pmcid(record, key)
    if not identifier:
        raise ExtractionError("no PMCID found")
    problems: list[Exception] = []
    try:
        if url := pubmed.oa_bucket_pdf(identifier, key):
            return download_pdf(client, url, settings.pdf)
    except PacingError:
        raise
    except (SourceError, ExtractionError) as exc:
        problems.append(exc)
    try:
        links = pubmed.oa_links(identifier, key)
    except PacingError:
        raise
    except SourceError as exc:
        links = {}
        problems.append(exc)
    for kind in ("pdf", "tgz"):
        if not (url := links.get(kind)):
            continue
        try:
            if kind == "pdf":
                return download_pdf(client, url, settings.pdf)
            package = download_bytes(client, url, settings.pdf, pdf=False)
            return _pdf_from_tgz(package, settings.pdf.max_bytes)
        except ExtractionError as exc:
            problems.append(exc)
    error = TransientPDFError if any(map(is_transient, problems)) else ExtractionError
    raise error("; ".join(map(str, problems)) or "no open-access PDF or package")


def _s2_url(record: SourceRecord, settings: Settings) -> str | None:
    if url := record.raw.get("s2_pdf"):
        return url
    if record.s2_id:
        return None
    key = settings.env.get("S2_API_KEY")
    if identifier := s2.record_id(record):
        match = s2.lookup(identifier, key)
    else:
        match = s2.lookup_title(record.title, key, for_seed=False)
    return match.raw.get("s2_pdf") if match else None


@dataclass(frozen=True)
class Document:
    """One readable version of a paper; PDF versions keep their bytes and parsed pages."""

    source: str
    markdown: str
    pdf: bytes = b""
    pages: tuple = ()


def http_client(settings: Settings) -> httpx.Client:
    """Open a client that observes the shared paper source rate limits."""
    return source_client(timeout=60, follow_redirects=True, ncbi_api_key=settings.env.get("NCBI_API_KEY"))


def find_arxiv_id(client: httpx.Client, record: SourceRecord, failures: dict[str, Exception]) -> str | None:
    """Return the record's arXiv ID or an exact title match, recording a miss as an arXiv HTML failure."""
    try:
        with source_errors("arXiv"):
            identifier = record.arxiv_id or arxiv.lookup_title_id(client, record.title, normalize_title(record.title))
    except SourceError as exc:
        failures["arxiv_html"] = exc
        return None
    if not identifier:
        failures["arxiv_html"] = ExtractionError("no exact arXiv title match")
    return identifier


def documents(
    client: httpx.Client, record: SourceRecord, identifier: str | None, settings: Settings,
    failures: dict[str, Exception],
) -> Iterator[Document]:
    """Yield readable versions in preference order, recording each failed step in failures.

    Order: arXiv HTML, then PDFs from arXiv, the venue listing (`raw["venue_pdf"]`),
    the authenticated OpenReview API, PubMed Central, and Semantic Scholar.
    Skip OpenReview website links from the venue listing and URLs already tried.
    """
    if identifier:
        try:
            with source_errors("arXiv HTML"):
                html = fetch_html(client, identifier)
            markdown = html_markdown(html)
        except (ExtractionError, SourceError) as exc:
            failures["arxiv_html"] = exc
        else:
            yield Document("arxiv_html", markdown)

    tried = set()

    def download(url: str | None, missing: str, *, headers: dict[str, str] | None = None) -> bytes | None:
        if not url:
            raise ExtractionError(missing)
        if url in tried:
            return None
        tried.add(url)
        return download_pdf(client, url, settings.pdf, headers=headers)

    def venue_pdf() -> bytes | None:
        url = record.raw.get("venue_pdf")
        try:
            if url and httpx.URL(url).host in {"openreview.net", "www.openreview.net"}:
                return None
        except httpx.InvalidURL as exc:
            raise ExtractionError(type(exc).__name__) from exc
        return download(url, "no venue PDF URL")

    def openreview_pdf() -> bytes | None:
        if not record.openreview_id:
            raise ExtractionError("no OpenReview ID")
        try:
            url, headers = openreview.pdf_request(record.openreview_id)
        except OpenReviewAuthError as exc:
            message = str(exc)
            if LOGIN_COMMAND not in message:
                message = f"{message} {LOGIN_COMMAND}"
            raise TransientPDFError(message) from exc
        try:
            return download(url, "no OpenReview ID", headers=headers)
        except ExtractionError as exc:
            if exc.status in {401, 403}:
                raise TransientPDFError(f"OpenReview rejected the PDF request ({exc}). {LOGIN_COMMAND}") from exc
            raise

    steps = (
        ("arxiv_pdf", lambda: download(identifier and f"https://arxiv.org/pdf/{identifier}", "no arXiv ID found")),
        ("venue_pdf", venue_pdf),
        ("openreview_pdf", openreview_pdf),
        ("pmc_pdf", lambda: _pmc_pdf(client, record, settings)),
        ("s2_pdf", lambda: download(_s2_url(record, settings), "no openAccessPdf URL")),
    )
    parser = pdf_parser()
    for step, attempt in steps:
        try:
            if (document := attempt()) is None:
                continue
            pages = tuple(parser.parse(document).pages)
            if not any(page.markdown and page.markdown.strip() for page in pages):
                raise ExtractionError("PDF contains no text")
        except _PDF_FAILURES as exc:
            failures[step] = exc
            continue
        yield Document(step, page_markdown(pages), document, pages)


def is_transient(failure: Exception) -> bool:
    """Whether a failed step may succeed on a later day."""
    if isinstance(failure, PacingError):
        return True
    if isinstance(failure, SourceError):
        return retryable_status(failure.status)
    return isinstance(failure, TransientPDFError)


def _default_directory(record: SourceRecord, identifier: str | None) -> Path:
    label, value = next(
        ((kind, value) for kind, value in (
            ("arxiv", identifier), ("openreview", record.openreview_id), ("pmid", record.pmid),
            ("doi", record.doi), ("s2", record.s2_id),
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
        (pending / "paper.md").write_text(markdown.rstrip() + "\n", encoding="utf-8")
        (pending / "meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        previous = directory / "figures"
        if previous.is_dir() and not previous.is_symlink():
            shutil.rmtree(previous)
        else:
            previous.unlink(missing_ok=True)
        if pages:
            figures.replace(previous)
        for filename in ("paper.md", "meta.json"):
            (pending / filename).replace(directory / filename)


def fetch(
    record: SourceRecord, metadata: dict, settings: Settings, out: Path | None, *,
    metadata_failures: dict[str, str] | None = None,
) -> Path:
    """Save the first readable text, plus figure pages from the first usable PDF."""
    failures: dict[str, Exception] = {}
    text = figures = None
    with http_client(settings) as client:
        identifier = find_arxiv_id(client, record, failures)
        if identifier and not record.arxiv_id:
            metadata["ids"]["arxiv"] = identifier
        for document in documents(client, record, identifier, settings, failures):
            text = text or document
            if document.pdf:
                figures = document
                break
    if text is None:
        details = "; ".join(f"{step}: {reason}" for step, reason in failures.items())
        raise ExtractionError(f"No full text found. {details}")
    directory = out or _default_directory(record, identifier)
    _write_output(directory, text.markdown, {
        **metadata, "text_source": text.source, "figure_source": figures and figures.source,
        "failures": {**(metadata_failures or {}), **{step: str(reason) for step, reason in failures.items()}},
    }, pdf_parser(), figures.pdf if figures else b"", figures.pages if figures else [])
    return directory.resolve()
