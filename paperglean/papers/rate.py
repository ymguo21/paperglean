"""Space out requests to each service across processes."""

import fcntl
import logging
import math
import re
import time
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from typing import TypeVar
from urllib.parse import urlsplit

import httpx

from .errors import SourceError, retryable_status
from .host import state_dir
from .retry import retry_after

USER_AGENT = "paperglean/0.1"
MAX_WAIT_SECONDS = 300
MAX_RETRIES = 2
SERVICES = {
    "arxiv_api": ({"export.arxiv.org"}, 5),
    "arxiv_web": ({"arxiv.org", "www.arxiv.org"}, 20),
    "s2": ({"api.semanticscholar.org"}, 1.5),
    "openreview": ({"api2.openreview.net"}, 1),
    "openalex": ({"api.openalex.org"}, 0.2),
    # NCBI allows 3 requests a second without an API key, for E-utilities and the PMC ID converter alike.
    "ncbi": ({"eutils.ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov"}, 0.34),
    "biorxiv_s3": ({"biorxiv-src-monthly.s3.amazonaws.com"}, 0.1),
    "journals": ({
        "jmlr.org", "www.jmlr.org", "nature.com", "www.nature.com",
        "proceedings.mlr.press", "api.crossref.org", "genomebiology.biomedcentral.com",
    }, 1),
}
# Seconds to hold a service after a 429 or 5xx that sends neither Retry-After nor, for a 429,
# RateLimit-Reset. Semantic Scholar throttles keyed traffic too, sends neither header and
# recovers within a few seconds. OpenReview counts 180 requests a minute and OpenAlex and
# Crossref limit requests per second, so a short wait covers a 5xx or a burst; arXiv blocks
# clients that retry quickly. Services a plugin adds use DEFAULT_COOLDOWN.
COOLDOWNS = {
    "arxiv_api": 60,
    "arxiv_web": 60,
    "s2": 5,
    "openreview": 5,
    "openalex": 2,
    "ncbi": 5,
    "biorxiv_s3": 5,
    "journals": 5,
}
DEFAULT_COOLDOWN = 60
_SERVICE_BY_HOST = {host: name for name, (hosts, _) in SERVICES.items() for host in hosts}
ARXIV_HOSTS = SERVICES["arxiv_api"][0] | SERVICES["arxiv_web"][0]
_log = logging.getLogger(__name__)
_Result = TypeVar("_Result")


class PacingError(SourceError):
    """The service is blocked or cooling down too long to wait in this run."""


def register_service(name: str, hosts: Iterable[str], interval: float) -> None:
    """Pace requests to more hosts as one service, such as a source added by a plugin.

    Registering the same hosts and interval again does nothing. A host already paced by
    another service, or a name already used with other hosts or another interval, is an error.
    """
    hosts = frozenset(hosts)
    if not re.fullmatch(r"[a-z0-9][a-z0-9_]*", name):
        raise ValueError(f"Invalid service name {name!r}")
    if not hosts or any(not isinstance(host, str) or not host or host != host.lower() for host in hosts):
        raise ValueError(f"Service {name} needs lowercase host names")
    if type(interval) not in (int, float) or not math.isfinite(interval) or interval <= 0:
        raise ValueError(f"Service {name} needs a positive request interval")
    if name in SERVICES:
        known_hosts, known_interval = SERVICES[name]
        if set(known_hosts) == hosts and known_interval == interval:
            return
        raise ValueError(f"Service {name} is already registered with other hosts or another interval")
    for host in sorted(hosts):
        owner = _SERVICE_BY_HOST.get(host)
        if owner is not None:
            raise ValueError(f"Host {host} is already paced by service {owner}")
    SERVICES[name] = (set(hosts), interval)
    _SERVICE_BY_HOST.update(dict.fromkeys(hosts, name))


def pace_hosts(service: str, hosts: Mapping[str, float], owner: str) -> None:
    """Pace the hosts no service paces yet as one `service`, at the largest interval given.

    `hosts` maps each host to the minimum seconds between requests; `owner` names the venue,
    fetcher or search source in error messages. Hosts another service already paces (arXiv,
    OpenReview, Semantic Scholar, ...) keep their shared schedule.
    """
    owned = {host for other, (known, _) in SERVICES.items() if other != service for host in known}
    new, interval = [], 0.0
    for host, seconds in hosts.items():
        if not isinstance(host, str) or not host.strip():
            raise ValueError(f"{owner} lists an invalid host {host!r}")
        if type(seconds) not in (int, float) or not 0 < seconds < float("inf"):
            raise ValueError(f"{owner} needs a positive interval for host {host}")
        if host.lower() not in owned:
            new.append(host.lower())
            interval = max(interval, float(seconds))
    if new:
        register_service(service, new, interval)


@contextmanager
def _locked_schedule(service: str):
    path = state_dir() / f"{service}.lock"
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


def pace_request(url: str | httpx.URL) -> None:
    host = url.host if isinstance(url, httpx.URL) else urlsplit(url).hostname
    service = _SERVICE_BY_HOST.get(host)
    if service is None:
        return
    _, interval = SERVICES[service]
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
        if delay is None and status == 429:
            delay = _window_reset(headers.get("RateLimit-Reset"))
        if delay is None:
            delay = COOLDOWNS.get(service, DEFAULT_COOLDOWN)
        _extend_schedule(service, now + delay)


def _window_reset(value: str | None) -> float | None:
    """Seconds until the rate-limit window resets (IETF RateLimit-Reset, not an epoch time)."""
    try:
        seconds = float(value or "")
    except ValueError:
        return None
    return seconds if 0 <= seconds <= MAX_WAIT_SECONDS * 2 else None


def _request_hook(request: httpx.Request) -> None:
    pace_request(request.url)


def _response_hook(response: httpx.Response) -> None:
    record_cooldown(response.url, response.status_code, response.headers)


def source_client(*, headers: Mapping[str, str] | None = None, **kwargs) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": USER_AGENT, **(headers or {})},
        event_hooks={
            "request": [_request_hook],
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
