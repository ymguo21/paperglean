"""Named full-text fetchers: each tries one source for a paper's text or PDF.

A fetcher is a callable `(ctx: FetchContext) -> bytes | Document | None`. It returns PDF bytes
to parse, a text-only `Document`, or None to step aside without a failure. It raises
`ExtractionError` when its source will never have the paper, and `TransientPDFError`, a
retryable `SourceError` or `PacingError` when a later attempt may succeed.

Register a fetcher with `@fetcher("name")` or `register_fetcher("name", func)`. Settings choose
which registered fetchers run and in what order (`fetch_order`); unlisted fetchers stay off.
`env=("NAME", ...)` declares the environment variables a fetcher reads from `ctx.env`; they are
then loaded from the process environment or the `.env` file along with the built-in keys.
"""

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import httpx

from . import arxiv, openalex, openreview, plugins, s2
from .config import PaperSettings
from .download import ExtractionError, TransientPDFError, download_pdf, fetch_html
from .errors import SourceError, retryable_status, source_errors
from .html import html_markdown
from .models import SourceRecord
from .openreview_auth import LOGIN_COMMAND, OpenReviewAuthError
from .rate import SERVICES, PacingError, register_service
from .titles import normalize_title

_NAME = re.compile(r"[a-z][a-z0-9_]*")
_OPENREVIEW_HOSTS = frozenset({"openreview.net", "www.openreview.net"})
OPENALEX_CANDIDATES = 3


@dataclass(frozen=True)
class Document:
    """One readable version of a paper; PDF versions keep their bytes and parsed pages."""

    source: str
    markdown: str
    pdf: bytes = b""
    pages: tuple = ()


Fetcher = Callable[["FetchContext"], "bytes | Document | None"]
_REGISTRY: dict[str, Fetcher] = {}
_UNSET = object()


@dataclass
class FetchContext:
    """What one fetch chain shares: the paced client, the paper, settings, and chain-wide memory."""

    client: httpx.Client
    record: SourceRecord
    settings: PaperSettings
    _tried: set[str] = field(default_factory=set, init=False, repr=False)
    _arxiv: object = field(default=_UNSET, init=False, repr=False)

    @property
    def env(self) -> Mapping[str, str]:
        return self.settings.env

    @property
    def resolved_arxiv_id(self) -> str | None:
        """The arXiv ID found so far, without starting a title lookup."""
        if isinstance(self._arxiv, str):
            return self._arxiv
        return self.record.arxiv_id

    def arxiv_id(self) -> str | None:
        """Return the record's arXiv ID or an exact arXiv title match, looking it up at most once.

        A failed lookup raises (a `SourceError`) for every fetcher that asks, and only for those.
        """
        if self._arxiv is _UNSET:
            try:
                with source_errors("arXiv"):
                    self._arxiv = self.record.arxiv_id or arxiv.lookup_title_id(
                        self.client, self.record.title, normalize_title(self.record.title),
                    )
            except SourceError as exc:
                self._arxiv = exc
        if isinstance(self._arxiv, Exception):
            raise self._arxiv
        return self._arxiv

    def download(self, url: str | None, missing: str, *, headers: dict[str, str] | None = None) -> bytes | None:
        """Download a PDF, or return None when this chain already tried the URL.

        Raise `ExtractionError(missing)` when there is no URL.
        """
        if not url:
            raise ExtractionError(missing)
        if url in self._tried:
            return None
        self._tried.add(url)
        return download_pdf(self.client, url, self.settings.pdf, headers=headers)


def _pace(name: str, hosts: Mapping[str, float]) -> None:
    """Pace the hosts no service paces yet as one service `fetcher_<name>`, at the largest interval given.

    Hosts PaperGlean already paces (arXiv, OpenReview, Semantic Scholar, ...) keep their shared schedule.
    """
    service = f"fetcher_{name}"
    owned = {host for other, (known, _) in SERVICES.items() if other != service for host in known}
    new, interval = [], 0.0
    for host, seconds in hosts.items():
        if not isinstance(host, str) or not host.strip():
            raise ValueError(f"Fetcher {name} lists an invalid host {host!r}")
        if type(seconds) not in (int, float) or not 0 < seconds < float("inf"):
            raise ValueError(f"Fetcher {name} needs a positive interval for host {host}")
        if host.lower() not in owned:
            new.append(host.lower())
            interval = max(interval, float(seconds))
    if new:
        register_service(service, new, interval)


def register_fetcher(
    name: str, func: Fetcher, *, hosts: Mapping[str, float] | None = None, env: Iterable[str] = (),
) -> Fetcher:
    """Add a fetcher under a new lowercase name; settings refer to it by that name.

    `hosts` maps each host the fetcher requests to the minimum seconds between requests. Requests
    through `ctx.client` (and `ctx.download`) to a host nobody paces are not spaced out at all.
    `env` names the environment variables the fetcher reads from `ctx.env`.
    """
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError(f"Invalid fetcher name {name!r}; use lowercase letters, digits and underscores")
    if name in _REGISTRY:
        known = plugins.registration("fetcher", name)
        raise ValueError(f"A fetcher named {name!r} is already registered "
                         f"({plugins.describe(known.origin if known else plugins.BUILTIN)})")
    if not callable(func):
        raise TypeError(f"Fetcher {name!r} must be callable")
    declared = plugins.env_names(env, f"Fetcher {name}")
    _pace(name, hosts or {})
    _REGISTRY[name] = func
    origin = plugins.BUILTIN if getattr(func, "__module__", None) == __name__ else plugins.origin_for(func)
    plugins.add("fetcher", name, origin=origin, env=declared, undo=lambda: unregister_fetcher(name))
    return func


def fetcher(
    name: str, *, hosts: Mapping[str, float] | None = None, env: Iterable[str] = (),
) -> Callable[[Fetcher], Fetcher]:
    """Decorator form of `register_fetcher`."""
    return lambda func: register_fetcher(name, func, hosts=hosts, env=env)


def unregister_fetcher(name: str) -> None:
    """Remove a registered fetcher (for tests and plugins that unload)."""
    del _REGISTRY[name]
    plugins.remove("fetcher", name)


def registered_fetchers() -> tuple[str, ...]:
    """Names of every registered fetcher, in registration order."""
    return tuple(_REGISTRY)


def get_fetcher(name: str) -> Fetcher:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(_unknown(name)) from None


def _unknown(name: str) -> str:
    return f"Unknown full-text fetcher {name!r}; registered fetchers: {', '.join(_REGISTRY)}"


def validate_order(names: Iterable[str]) -> tuple[str, ...]:
    """Return the fetch order as a tuple after checking it is a nonempty list of unique registered names."""
    if isinstance(names, str | bytes) or not isinstance(names, list | tuple):
        raise ValueError("must be a nonempty list of fetcher names")
    order = tuple(names)
    if not order:
        raise ValueError("must be a nonempty list of fetcher names")
    seen = set()
    for name in order:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("must list fetcher names as nonempty strings")
        if name in seen:
            raise ValueError(f"lists fetcher {name!r} more than once")
        if name not in _REGISTRY:
            raise ValueError(_unknown(name))
        seen.add(name)
    return order


def is_transient(failure: Exception) -> bool:
    """Whether a failed fetcher may succeed on a later day."""
    if isinstance(failure, PacingError):
        return True
    if isinstance(failure, SourceError):
        return retryable_status(failure.status)
    return isinstance(failure, TransientPDFError)


def _host(url: str) -> str | None:
    try:
        return httpx.URL(url).host
    except httpx.InvalidURL:
        return None


@fetcher("arxiv_html")
def arxiv_html(ctx: FetchContext) -> Document:
    if not (identifier := ctx.arxiv_id()):
        raise ExtractionError("no exact arXiv title match")
    with source_errors("arXiv HTML"):
        html = fetch_html(ctx.client, identifier)
    return Document("arxiv_html", html_markdown(html))


@fetcher("arxiv_pdf")
def arxiv_pdf(ctx: FetchContext) -> bytes | None:
    identifier = ctx.arxiv_id()
    return ctx.download(identifier and f"https://arxiv.org/pdf/{identifier}", "no arXiv ID found")


@fetcher("venue_pdf")
def venue_pdf(ctx: FetchContext) -> bytes | None:
    """The PDF link the venue listing gave (`raw["venue_pdf"]`); OpenReview links are left to openreview_pdf."""
    url = ctx.record.raw.get("venue_pdf")
    try:
        if url and httpx.URL(url).host in _OPENREVIEW_HOSTS:
            return None
    except httpx.InvalidURL as exc:
        raise ExtractionError(type(exc).__name__) from exc
    return ctx.download(url, "no venue PDF URL")


@fetcher("openreview_pdf")
def openreview_pdf(ctx: FetchContext) -> bytes | None:
    """The PDF from the authenticated OpenReview API."""
    if not ctx.record.openreview_id:
        raise ExtractionError("no OpenReview ID")
    try:
        url, headers = openreview.pdf_request(ctx.record.openreview_id)
    except OpenReviewAuthError as exc:
        message = str(exc)
        if LOGIN_COMMAND not in message:
            message = f"{message} {LOGIN_COMMAND}"
        raise TransientPDFError(message) from exc
    try:
        return ctx.download(url, "no OpenReview ID", headers=headers)
    except ExtractionError as exc:
        if exc.status in {401, 403}:
            raise TransientPDFError(f"OpenReview rejected the PDF request ({exc}). {LOGIN_COMMAND}") from exc
        raise


@fetcher("openalex_pdf")
def openalex_pdf(ctx: FetchContext) -> bytes | None:
    """An open-access PDF location that OpenAlex lists for the work (by DOI, arXiv DOI, or exact title)."""
    work = openalex.find_work(ctx.client, ctx.record, ctx.env.get("OPENALEX_API_KEY"))
    if work is None:
        raise ExtractionError("no matching OpenAlex work")
    candidates = [url for url in openalex.pdf_urls(work) if _host(url) not in _OPENREVIEW_HOSTS]
    if not candidates:
        raise ExtractionError("no open-access PDF in OpenAlex")
    problems: list[ExtractionError] = []
    for url in candidates:
        if len(problems) >= OPENALEX_CANDIDATES:
            break
        try:
            if (document := ctx.download(url, "no open-access PDF in OpenAlex")) is not None:
                return document
        except ExtractionError as exc:
            problems.append(exc)
    if not problems:
        return None
    error = TransientPDFError if any(map(is_transient, problems)) else ExtractionError
    raise error("; ".join(map(str, problems)))


def _s2_url(ctx: FetchContext) -> str | None:
    record = ctx.record
    if url := record.raw.get("s2_pdf"):
        return url
    if record.s2_id:
        return None
    key = ctx.env.get("S2_API_KEY")
    if identifier := s2.record_id(record):
        match = s2.lookup(identifier, key)
    else:
        match = s2.lookup_title(record.title, key, for_seed=False)
    return match.raw.get("s2_pdf") if match else None


@fetcher("s2_pdf")
def s2_pdf(ctx: FetchContext) -> bytes | None:
    """The open-access PDF link Semantic Scholar lists."""
    return ctx.download(_s2_url(ctx), "no openAccessPdf URL")
