"""Named full-text fetchers: each tries one source for a paper's text or PDF.

A fetcher is a callable `(ctx: FetchContext) -> bytes | Document | None`. It returns PDF bytes
to parse, a text-only `Document`, or None to step aside without a failure. It raises
`ExtractionError` when its source will never have the paper, and `TransientPDFError`, a
retryable `SourceError` or `PacingError` when a later attempt may succeed.

Register a fetcher with `@fetcher("name")` or `register_fetcher("name", func)`. Settings choose
which registered fetchers run and in what order for each route (`fetch_routes`: `ml` and `ai4bio`);
unlisted fetchers stay off. A fetcher that lacks the identifier it needs fails at once with
`ExtractionError`, without a network request. `version` says whether the text a fetcher finds is the
published version (`"published"`) or a preprint of it (`"preprint"`); leave it None when it may be either.
`env=("NAME", ...)` declares the environment variables a fetcher reads from `ctx.env`; they are
then loaded from the process environment or the `.env` file along with the built-in keys.
`description` names the source for people and agents (the MCP `fetch` tool lists the chain by it).
"""

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import httpx

from . import arxiv, biorxiv, host, openalex, openreview, plugins, pmc, s2
from .config import PaperSettings
from .download import ExtractionError, TransientPDFError, download_pdf, fetch_html
from .errors import SourceError, retryable_status, source_errors
from .html import html_markdown
from .jats import jats_markdown
from .models import SourceRecord
from .openreview_auth import LOGIN_COMMAND, OpenReviewAuthError
from .rate import PacingError, pace_hosts
from .s3 import S3, read_member
from .titles import normalize_title

_NAME = re.compile(r"[a-z][a-z0-9_]*")
_OPENREVIEW_HOSTS = frozenset({"openreview.net", "www.openreview.net"})
OPENALEX_CANDIDATES = 3
VERSIONS = ("published", "preprint")


@dataclass(frozen=True)
class Document:
    """One readable version of a paper; PDF versions keep their bytes and parsed pages.

    A text-only document may carry the PDF of the same version in `pdf` (for figure pages); the chain
    parses its pages. `version` is "published" or "preprint" when the fetcher knows which version the text
    is (default: what the fetcher registered), and `jats` marks text converted from JATS XML.
    """

    source: str
    markdown: str
    pdf: bytes = b""
    pages: tuple = ()
    version: str | None = None
    jats: bool = False


Fetcher = Callable[["FetchContext"], "bytes | Document | None"]
_REGISTRY: dict[str, Fetcher] = {}
_DESCRIPTIONS: dict[str, str] = {}
_VERSIONS: dict[str, str | None] = {}
_UNSET = object()


@dataclass
class FetchContext:
    """What one fetch chain shares: the paced client, the paper, settings, and chain-wide memory.

    `route` is the route the chain runs (`ml` or `ai4bio`), and `figures` whether the caller wants figure
    pages, so a fetcher that finds text elsewhere may skip downloading a PDF when it is False.
    """

    client: httpx.Client
    record: SourceRecord
    settings: PaperSettings
    route: str = "ml"
    figures: bool = True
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


def register_fetcher(
    name: str, func: Fetcher, *, hosts: Mapping[str, float] | None = None, env: Iterable[str] = (),
    description: str = "", version: str | None = None,
) -> Fetcher:
    """Add a fetcher under a new lowercase name; settings refer to it by that name.

    `hosts` maps each host the fetcher requests to the minimum seconds between requests. Requests
    through `ctx.client` (and `ctx.download`) to a host nobody paces are not spaced out at all.
    `env` names the environment variables the fetcher reads from `ctx.env`. `description` is a
    short phrase naming where the text comes from, such as "arXiv PDF" (default: the name). `version` is
    "published" when the source holds the version of record, "preprint" when it holds a preprint, or None.
    """
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError(f"Invalid fetcher name {name!r}; use lowercase letters, digits and underscores")
    if name in _REGISTRY:
        known = plugins.registration("fetcher", name)
        raise ValueError(f"A fetcher named {name!r} is already registered "
                         f"({plugins.describe(known.origin if known else plugins.BUILTIN)})")
    if not callable(func):
        raise TypeError(f"Fetcher {name!r} must be callable")
    if not isinstance(description, str):
        raise TypeError(f"Fetcher {name!r} needs a description string")
    if version is not None and version not in VERSIONS:
        raise ValueError(f"Fetcher {name!r}: version must be published, preprint or None")
    declared = plugins.env_names(env, f"Fetcher {name}")
    pace_hosts(f"fetcher_{name}", hosts or {}, f"Fetcher {name}")
    _REGISTRY[name] = func
    _DESCRIPTIONS[name] = " ".join(description.split()) or name
    _VERSIONS[name] = version
    origin = plugins.BUILTIN if getattr(func, "__module__", None) == __name__ else plugins.origin_for(func)
    plugins.add("fetcher", name, origin=origin, env=declared, undo=lambda: unregister_fetcher(name))
    return func


def fetcher(
    name: str, *, hosts: Mapping[str, float] | None = None, env: Iterable[str] = (), description: str = "",
    version: str | None = None,
) -> Callable[[Fetcher], Fetcher]:
    """Decorator form of `register_fetcher`."""
    return lambda func: register_fetcher(name, func, hosts=hosts, env=env, description=description, version=version)


def unregister_fetcher(name: str) -> None:
    """Remove a registered fetcher (for tests and plugins that unload)."""
    del _REGISTRY[name]
    _DESCRIPTIONS.pop(name, None)
    _VERSIONS.pop(name, None)
    plugins.remove("fetcher", name)


def fetcher_description(name: str) -> str:
    """The registered fetcher's description (its name when it gave none)."""
    get_fetcher(name)
    return _DESCRIPTIONS.get(name, name)


def fetcher_version(name: str) -> str | None:
    """Which version of a paper the fetcher's source holds, as registered: published, preprint or None."""
    return _VERSIONS.get(name)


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


@fetcher("arxiv_html", description="arXiv HTML", version="preprint")
def arxiv_html(ctx: FetchContext) -> Document:
    if not (identifier := ctx.arxiv_id()):
        raise ExtractionError("no exact arXiv title match")
    with source_errors("arXiv HTML"):
        html = fetch_html(ctx.client, identifier)
    return Document("arxiv_html", html_markdown(html))


@fetcher("arxiv_pdf", description="arXiv PDF", version="preprint")
def arxiv_pdf(ctx: FetchContext) -> bytes | None:
    identifier = ctx.arxiv_id()
    return ctx.download(identifier and f"https://arxiv.org/pdf/{identifier}", "no arXiv ID found")


@fetcher("venue_pdf", description="the venue's PDF", version="published")
def venue_pdf(ctx: FetchContext) -> bytes | None:
    """The PDF link the venue listing gave (`raw["venue_pdf"]`); OpenReview links are left to openreview_pdf."""
    url = ctx.record.raw.get("venue_pdf")
    try:
        if url and httpx.URL(url).host in _OPENREVIEW_HOSTS:
            return None
    except httpx.InvalidURL as exc:
        raise ExtractionError(type(exc).__name__) from exc
    return ctx.download(url, "no venue PDF URL")


@fetcher("openreview_pdf", description="OpenReview PDF", version="published")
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


@fetcher("openalex_pdf", description="open-access PDF found by OpenAlex")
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


@fetcher("s2_pdf", description="open-access PDF found by Semantic Scholar")
def s2_pdf(ctx: FetchContext) -> bytes | None:
    """The open-access PDF link Semantic Scholar lists."""
    return ctx.download(_s2_url(ctx), "no openAccessPdf URL")


@fetcher("pmc", description="PubMed Central (JATS XML, with its PDF for figure pages)", version="published",
         env=(pmc.KEY,))
def pmc_text(ctx: FetchContext) -> Document:
    """The article's JATS XML from PMC, found by PMC ID, DOI or PMID; its PDF too when figures are wanted."""
    record = ctx.record
    if not (record.pmcid or record.doi or record.pmid):
        raise ExtractionError("no PMC ID, DOI or PMID")
    key = ctx.env.get(pmc.KEY)
    pmcid = pmc.find_pmcid(ctx.client, pmcid=record.pmcid, doi=record.doi, pmid=record.pmid, key=key)
    if pmcid is None:
        raise ExtractionError("not in PMC")
    article = pmc.open_copy(ctx.client, pmcid)
    converted = jats_markdown(pmc.xml(ctx.client, article, pmcid, key))
    pdf = b""
    if ctx.figures and article is not None and article.pdf_url:
        try:
            pdf = ctx.download(article.pdf_url, "no PDF in PMC") or b""
        except ExtractionError:
            pdf = b""  # figure pages are optional; the text stands without them
    return Document("pmc", converted.markdown, pdf, version="preprint" if converted.preprint else "published",
                    jats=True)


@fetcher("biorxiv", description="bioRxiv full text from its requester-pays S3 bucket (needs AWS keys)",
         version="preprint", env=biorxiv.KEYS)
def biorxiv_text(ctx: FetchContext) -> Document:
    """A bioRxiv preprint's JATS XML from bioRxiv's bucket, for bioRxiv records and journal articles whose preprint
    is known; its PDF too when figures are wanted. The bucket's layout is not verified yet (see `biorxiv`)."""
    doi = biorxiv.preprint_doi(ctx.record)
    if doi is None:
        raise ExtractionError("no bioRxiv DOI")
    bucket = S3(ctx.client, biorxiv.BUCKET, biorxiv.REGION, biorxiv.credentials(ctx.env), requester_pays=True)
    index = biorxiv.MecaIndex(bucket, host.state_dir() / "biorxiv-index.json")
    archive = index.find(doi, biorxiv.posted_on(doi, ctx.record.paper_date))
    if archive is None or archive.xml is None:
        raise ExtractionError("not found in bioRxiv's bucket")
    reader = bucket.reader(archive.key, archive.size)
    converted = jats_markdown(read_member(reader, archive.xml))
    pdf = b""
    if ctx.figures and archive.pdf:
        try:
            pdf = read_member(reader, archive.pdf, limit=ctx.settings.pdf.max_bytes)
        except ExtractionError:
            pdf = b""  # figure pages are optional
    return Document("biorxiv", converted.markdown, pdf, version="preprint", jats=True)
