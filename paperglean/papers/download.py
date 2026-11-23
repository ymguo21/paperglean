"""Shared HTML and bounded PDF downloads for both paper reading paths."""

import httpx

from paperglean.config import PDFSettings

_PDF_TYPES = {"application/pdf", "application/x-pdf", "application/octet-stream", "binary/octet-stream"}


class ExtractionError(ValueError):
    """A document could not be downloaded or parsed."""


class TransientPDFError(ExtractionError):
    """A PDF download can be retried on a later day."""


def fetch_html(client: httpx.Client, identifier: str) -> bytes:
    response = client.get(f"https://arxiv.org/html/{identifier}")
    response.raise_for_status()
    return response.content


def download_bytes(client: httpx.Client, url: str, settings: PDFSettings, *, pdf: bool) -> bytes:
    label = "PDF" if pdf else "PMC package"
    try:
        with client.stream(
            "GET", url, follow_redirects=True, timeout=settings.timeout_seconds,
            headers={"Accept-Encoding": "identity"},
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
        error = TransientPDFError if status == 429 or status >= 500 else ExtractionError
        raise error(f"HTTP {status}") from exc
    except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError) as exc:
        raise TransientPDFError(type(exc).__name__) from exc
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise ExtractionError(type(exc).__name__) from exc
    if pdf and not document.startswith(b"%PDF"):
        raise ExtractionError("Response lacks the PDF signature")
    return bytes(document)


def download_pdf(client: httpx.Client, url: str, settings: PDFSettings) -> bytes:
    """Download a PDF through the caller's request hooks, with a bounded body."""
    return download_bytes(client, url, settings, pdf=True)
