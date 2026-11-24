"""Space out requests to each service across PaperGlean processes."""

import fcntl
import logging
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from functools import partial
from typing import TypeVar
from urllib.parse import urlsplit

import httpx

from paperglean.papers.errors import SourceError, retryable_status
from paperglean.paths import shared_paths
from paperglean.retry import retry_after


NCBI_HOSTS = frozenset({
    "eutils.ncbi.nlm.nih.gov", "www.ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov",
    "ftp.ncbi.nlm.nih.gov", "pmc-oa-opendata.s3.amazonaws.com",
})
USER_AGENT = "paperglean/0.1"
MAX_WAIT_SECONDS = 300
MAX_RETRIES = 2
SERVICES = {
    "arxiv_api": ({"export.arxiv.org"}, 5),
    "arxiv_web": ({"arxiv.org", "www.arxiv.org"}, 20),
    "s2": ({"api.semanticscholar.org"}, 1.5),
    "ncbi": (NCBI_HOSTS, 0.5),
    "openreview": ({"api2.openreview.net"}, 1),
    "journals": ({
        "jmlr.org", "www.jmlr.org", "nature.com", "www.nature.com",
        "proceedings.mlr.press", "api.crossref.org",
    }, 1),
}
_SERVICE_BY_HOST = {host: name for name, (hosts, _) in SERVICES.items() for host in hosts}
ARXIV_HOSTS = SERVICES["arxiv_api"][0] | SERVICES["arxiv_web"][0]
_log = logging.getLogger(__name__)
_Result = TypeVar("_Result")


class PacingError(SourceError):
    """The service is blocked or cooling down too long to wait in this run."""


@contextmanager
def _locked_schedule(service: str):
    path = shared_paths().directory / f"{service}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="ascii") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lock.seek(0)
        yield lock, float(lock.read() or 0)


def _write_schedule(lock, value: float) -> None:
    lock.seek(0)
    lock.truncate()
    lock.write(str(value))


def _extend_schedule(service: str, until: float) -> None:
    with _locked_schedule(service) as (lock, next_allowed):
        if until > next_allowed:
            _write_schedule(lock, until)


def pace_request(url: str | httpx.URL, *, ncbi_api_key: str | None = None) -> None:
    host = url.host if isinstance(url, httpx.URL) else urlsplit(url).hostname
    service = _SERVICE_BY_HOST.get(host)
    if service is None:
        return
    _, interval = SERVICES[service]
    if service == "ncbi" and ncbi_api_key:
        interval = 0.15
    while True:
        with _locked_schedule(service) as (lock, next_allowed):
            now = time.time()
            delay = next_allowed - now
            if delay <= 0:
                _write_schedule(lock, now + interval)
                return
            if delay > MAX_WAIT_SECONDS:
                raise PacingError(service, f"cooldown for {delay:.0f} more seconds; retry later", 429)
        time.sleep(delay)


def record_cooldown(url: str | httpx.URL, status: int, headers: Mapping[str, str]) -> None:
    host = url.host if isinstance(url, httpx.URL) else urlsplit(url).hostname
    service = _SERVICE_BY_HOST.get(host)
    if service is None:
        return
    now = time.time()
    if status == 403 and service in {"arxiv_api", "arxiv_web"}:
        for name in ("arxiv_api", "arxiv_web"):
            _extend_schedule(name, now + 6 * 60 * 60)
        _log.warning("arXiv returned HTTP 403. Pausing arXiv API and website requests for at least six hours.")
        raise PacingError("arXiv", "HTTP 403; requests paused for at least six hours", 403)
    if retryable_status(status):
        delay = retry_after(headers.get("Retry-After"), now=now)
        _extend_schedule(service, now + (60 if delay is None else delay))


def _request_hook(request: httpx.Request, *, ncbi_api_key: str | None) -> None:
    pace_request(request.url, ncbi_api_key=ncbi_api_key)


def _response_hook(response: httpx.Response) -> None:
    record_cooldown(response.url, response.status_code, response.headers)


def source_client(
    *, ncbi_api_key: str | None = None, headers: Mapping[str, str] | None = None, **kwargs,
) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": USER_AGENT, **(headers or {})},
        event_hooks={
            "request": [partial(_request_hook, ncbi_api_key=ncbi_api_key)],
            "response": [_response_hook],
        },
        **kwargs,
    )


def retry_api_get(get: Callable[[], _Result]) -> _Result:
    for _ in range(MAX_RETRIES):
        try:
            return get()
        except (httpx.HTTPStatusError, SourceError) as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else exc.status
            if isinstance(exc, PacingError) or not retryable_status(status):
                raise
    return get()


def api_get(client: httpx.Client, url: str, **kwargs) -> httpx.Response:
    def get() -> httpx.Response:
        response = client.get(url, **kwargs)
        response.raise_for_status()
        return response

    return retry_api_get(get)
