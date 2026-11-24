"""Shared HTML and bounded PDF downloads for both paper reading paths."""

from collections.abc import Mapping

import httpx

from paperglean.config import PDFSettings
from paperglean.papers.errors import retryable_status

_PDF_TYPES = {"application/pdf", "application/x-pdf", "application/octet-stream", "binary/octet-stream"}


class ExtractionError(ValueError):
    """A document could not be downloaded or parsed."""

    def __init__(self, message: str, *, status: int | None = None):
        super().__init__(message)
        self.status = status


class TransientPDFError(ExtractionError):
    """A PDF download can be retried on a later day."""


def fetch_html(client: httpx.Client, identifier: str) -> bytes:
    response = client.get(f"https://arxiv.org/html/{identifier}")
    response.raise_for_status()
    return response.content


def download_bytes(
    client: httpx.Client, url: str, settings: PDFSettings, *, pdf: bool, headers: Mapping[str, str] | None = None,
) -> bytes:
    label = "PDF" if pdf else "PMC package"
    request_headers = httpx.Headers(headers)
    request_headers["Accept-Encoding"] = "identity"
    try:
        with client.stream(
            "GET", url, follow_redirects=True, timeout=settings.timeout_seconds,
            headers=request_headers,
        ) as response:
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").partition(";")[0].strip().lower()
            if pdf and content_type and content_type not in _PDF_TYPES:
                raise ExtractionError(f"Expected a PDF content type, received {content_type}")
            content_length = response.headers.get("content-length", "")
            if content_length.isdecimal() and int(content_length) > settings.max_bytes:
                raise ExtractionError(f"{label} exceeds {settings.max_bytes} bytes")
            document = bytearray()
            for chunk in response.iter_bytes(chunk_size=65536):
                if len(document) + len(chunk) > settings.max_bytes:
                    raise ExtractionError(f"{label} exceeds {settings.max_bytes} bytes")
                document.extend(chunk)
                if pdf and len(document) >= 4 and document[:4] != b"%PDF":
                    raise ExtractionError("Response lacks the PDF signature")
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        error = TransientPDFError if retryable_status(status) else ExtractionError
        raise error(f"HTTP {status}", status=status) from exc
    except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError) as exc:
        raise TransientPDFError(type(exc).__name__) from exc
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise ExtractionError(type(exc).__name__) from exc
    if pdf and not document.startswith(b"%PDF"):
        raise ExtractionError("Response lacks the PDF signature")
    return bytes(document)


def download_pdf(
    client: httpx.Client, url: str, settings: PDFSettings, *, headers: Mapping[str, str] | None = None,
) -> bytes:
    """Download a PDF through the caller's request hooks, with a bounded body."""
    return download_bytes(client, url, settings, pdf=True, headers=headers)
