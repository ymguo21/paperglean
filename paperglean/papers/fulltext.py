"""Fetch a paper's full text and render its figure pages."""

import gzip
import io
import json
import re
import shutil
import tarfile
import tempfile
from functools import partial
from pathlib import Path

import httpx
from liteparse import ParseError

from paperglean.config import Settings
from paperglean.models import SourceRecord
from paperglean.papers import arxiv, pubmed, s2
from paperglean.papers.download import ExtractionError, download_bytes, download_pdf, fetch_html
from paperglean.papers.errors import SourceError, source_errors
from paperglean.papers.html import html_markdown
from paperglean.papers.pdf import figure_index, page_markdown, pdf_parser, render_figures
from paperglean.papers.rate import USER_AGENT, arxiv_request_hooks, ncbi_request_hooks
from paperglean.paths import lock_directory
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
    problems = []
    try:
        if url := pubmed.oa_bucket_pdf(identifier, key):
            return download_pdf(client, url, settings.pdf)
    except (SourceError, ExtractionError) as exc:
        problems.append(str(exc))
    try:
        links = pubmed.oa_links(identifier, key)
    except SourceError as exc:
        links = {}
        problems.append(str(exc))
    for kind in ("pdf", "tgz"):
        if not (url := links.get(kind)):
            continue
        try:
            if kind == "pdf":
                return download_pdf(client, url, settings.pdf)
            package = download_bytes(client, url, settings.pdf, pdf=False)
            return _pdf_from_tgz(package, settings.pdf.max_bytes)
        except ExtractionError as exc:
            problems.append(f"{kind}: {exc}")
    raise ExtractionError("; ".join(problems) or "no open-access PDF or package")


def _s2_pdf(client: httpx.Client, record: SourceRecord, settings: Settings) -> bytes:
    key = settings.env.get("S2_API_KEY")
    url = record.raw.get("s2_pdf")
    if not url and not record.s2_id:
        if identifier := s2.record_id(record):
            match = s2.lookup(identifier, key)
        else:
            match = s2.lookup_title(record.title, key, for_seed=False)
        url = match.raw.get("s2_pdf") if match else None
    if not url:
        raise ExtractionError("no openAccessPdf URL")
    return download_pdf(client, url, settings.pdf)


def _openreview_pdf(client: httpx.Client, record: SourceRecord, settings: Settings) -> bytes:
    if not record.openreview_id:
        raise ExtractionError("no OpenReview ID")
    url = f"https://openreview.net/pdf?id={record.openreview_id}"
    if record.source == "openreview" and record.pdf_url and httpx.URL(record.pdf_url).host == "openreview.net":
        url = record.pdf_url
    return download_pdf(client, url, settings.pdf)


def _arxiv_lookup(client: httpx.Client, record: SourceRecord) -> str | None:
    with source_errors("arXiv"):
        return record.arxiv_id or arxiv.lookup_title_id(client, record.title, normalize_title(record.title))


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
    parser = pdf_parser()
    failures = {}
    markdown = ""
    text_source = figure_source = None
    document, pages = b"", []
    arxiv_interval = settings.arxiv["request_interval_seconds"]
    key = settings.env.get("NCBI_API_KEY")
    hooks = {"request": [*arxiv_request_hooks(arxiv_interval)["request"], *ncbi_request_hooks(key)["request"]]}
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True, event_hooks=hooks) as client:
        identifier = None
        try:
            identifier = _arxiv_lookup(client, record)
            if not identifier:
                raise ExtractionError("no exact arXiv title match")
            if not record.arxiv_id:
                metadata["ids"]["arxiv"] = identifier
            with source_errors("arXiv HTML"):
                html = fetch_html(client, identifier)
            markdown = html_markdown(html)
            text_source = "arxiv_html"
        except (ExtractionError, SourceError) as exc:
            failures["arxiv_html"] = str(exc)

        pdf_steps = [
            ("arxiv_pdf", partial(download_pdf, client, f"https://arxiv.org/pdf/{identifier}", settings.pdf)
             if identifier else None),
            ("openreview_pdf", partial(_openreview_pdf, client, record, settings)),
            ("pmc_pdf", partial(_pmc_pdf, client, record, settings)),
            ("s2_pdf", partial(_s2_pdf, client, record, settings)),
        ]
        for step, download in pdf_steps:
            try:
                if download is None:
                    raise ExtractionError("no arXiv ID found")
                candidate = download()
                parsed = parser.parse(candidate).pages
                if not any(page.markdown and page.markdown.strip() for page in parsed):
                    raise ExtractionError("PDF contains no text")
                document, pages = candidate, parsed
                if not markdown:
                    markdown = page_markdown(pages)
                    text_source = step
                figure_source = step
                break
            except _PDF_FAILURES as exc:
                failures[step] = str(exc)
    if not markdown:
        details = "; ".join(f"{step}: {reason}" for step, reason in failures.items())
        raise ExtractionError(f"No full text found. {details}")
    directory = out or _default_directory(record, identifier)
    _write_output(directory, markdown, {
        **metadata, "text_source": text_source, "figure_source": figure_source,
        "failures": {**(metadata_failures or {}), **failures},
    }, parser, document, pages)
    return directory.resolve()
