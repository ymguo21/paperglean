"""Named search sources: each finds papers by keywords in one index.

A search source is a callable `(ctx: SearchContext) -> Iterable[SourceRecord]`. It returns the
index's best hits for `ctx.keywords`, most relevant first; only the first `ctx.max_results` are
read. It may pass `ctx.since` (a year) to the index to narrow the request. The service then does
the same for every source: it drops records published before `since`, adds citation counts,
sorts, keeps `limit` records and reports notices.

Register a source with `@search_source("name", description=...)` or `register_source`. Everything
that lists sources reads this registry: `paperglean paper search`, the MCP `search` tool and its
instructions, and the unknown-source error. `hosts` maps each host the source requests through
`ctx.client` to the minimum seconds between requests, and `env=("NAME", ...)` declares the
environment variables it reads from `ctx.env`; they are then loaded along with the built-in keys.
"""

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from itertools import islice
from types import MappingProxyType
from typing import Any

import httpx

from . import arxiv, openreview, plugins, pubmed, s2
from .errors import SourceError
from .models import Bucket, SourceRecord
from .rate import SERVICES, register_service, source_client

__all__ = [
    "Bucket", "SearchContext", "SearchSource", "SourceError", "SourceRecord", "get_source", "register_source",
    "registered_sources", "search_source", "unregister_source",
]

KIND = "search source"  # how registrations are named in plugin records and `check`
MAX_RESULTS = 100  # hits the service reads from a source; sorting reorders only these
DEFAULT_SOURCE = "s2"  # the MCP search tool's default
_NAME = re.compile(r"[a-z][a-z0-9_]*")
_EMPTY: Mapping[str, str] = MappingProxyType({})


@dataclass
class SearchContext:
    """What one search passes to a source.

    `keywords` are the user's plain keywords, `since` the earliest publication year wanted (or
    None), and `env` the provider keys and the variables sources declare. Use `client` for HTTP
    requests: it is created on first use and paces requests per host.
    """

    source: str
    keywords: str
    since: int | None = None
    env: Mapping[str, str] = _EMPTY
    max_results: int = MAX_RESULTS
    _client: httpx.Client | None = field(default=None, repr=False)

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = source_client(follow_redirects=True, timeout=30)
        return self._client

    def record(self, *, title: str, url: str, **fields: Any) -> SourceRecord:
        """A `SourceRecord` from this source. `source_id` defaults to `url`; other fields may be omitted."""
        base: dict[str, Any] = {
            "source": self.source, "source_id": url, "bucket": Bucket.JOURNAL, "abstract": "", "authors": (),
            "paper_date": None,
        }
        merged = {**base, **fields, "title": title, "url": url}
        merged["authors"] = tuple(merged["authors"])
        return SourceRecord(**merged)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


Search = Callable[[SearchContext], "Iterable[SourceRecord] | None"]


@dataclass(frozen=True)
class SearchSource:
    """One registered search source. `description` names the index and what it covers, e.g. "PubMed (biomedicine)"."""

    name: str
    search: Search
    description: str
    hosts: Mapping[str, float]
    env: tuple[str, ...]
    origin: str


_REGISTRY: dict[str, SearchSource] = {}


def pace_hosts(service: str, hosts: Mapping[str, float], owner: str) -> None:
    """Pace the hosts no service paces yet as one `service`, at the largest interval given.

    Hosts PaperGlean already paces (arXiv, OpenReview, Semantic Scholar, ...) keep their shared schedule.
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


def register_source(
    name: str, func: Search, *, description: str = "", hosts: Mapping[str, float] | None = None,
    env: Iterable[str] = (),
) -> Search:
    """Add a search source under a new lowercase name; `paperglean paper search <name>` then uses it.

    `description` is a short phrase naming the index and what it covers, shown to agents and in
    help (default: the name). `hosts` maps each host the source requests to the minimum seconds
    between requests; requests through `ctx.client` to a host nobody paces are not spaced out.
    `env` names the environment variables the source reads from `ctx.env`.
    """
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError(f"Invalid search source name {name!r}; use lowercase letters, digits and underscores")
    if name in _REGISTRY:
        raise ValueError(f"A search source named {name!r} is already registered "
                         f"({plugins.describe(_REGISTRY[name].origin)})")
    if not callable(func):
        raise TypeError(f"Search source {name!r} must be callable")
    if not isinstance(description, str):
        raise TypeError(f"Search source {name!r} needs a description string")
    declared = plugins.env_names(env, f"Search source {name}")
    hosts = dict(hosts or {})
    pace_hosts(f"search_{name}", hosts, f"Search source {name}")
    origin = plugins.BUILTIN if getattr(func, "__module__", None) == __name__ else plugins.origin_for(func)
    _REGISTRY[name] = SearchSource(
        name, func, " ".join(description.split()) or name, MappingProxyType(hosts), declared, origin,
    )
    plugins.add(KIND, name, origin=origin, env=declared, undo=lambda: unregister_source(name))
    return func


def search_source(
    name: str, *, description: str = "", hosts: Mapping[str, float] | None = None, env: Iterable[str] = (),
) -> Callable[[Search], Search]:
    """Decorator form of `register_source`."""
    return lambda func: register_source(name, func, description=description, hosts=hosts, env=env)


def unregister_source(name: str) -> None:
    """Remove a registered search source (for tests and plugins that unload); its pacing service stays."""
    del _REGISTRY[name]
    plugins.remove(KIND, name)


def registered_sources() -> tuple[str, ...]:
    """Names of every registered search source, in registration order (the built-ins first)."""
    return tuple(_REGISTRY)


def get_source(name: str) -> SearchSource:
    try:
        return _REGISTRY[name]
    except (KeyError, TypeError):
        raise ValueError(_unknown(name)) from None


def _unknown(name: object) -> str:
    message = f"Unknown source {name}; use one of {', '.join(_REGISTRY)}"
    failed = [str(plugin.origin) for plugin in plugins.loaded_plugins() if plugin.error]
    return message + (f" (plugins failed to load: {'; '.join(failed)})" if failed else "")


def by_default_first() -> list[SearchSource]:
    """Registered sources with the default first, as the MCP tool lists them."""
    return sorted(_REGISTRY.values(), key=lambda source: source.name != DEFAULT_SOURCE)


def run_source(ctx: SearchContext) -> list[SourceRecord]:
    """Run the source `ctx.source` names and return at most `ctx.max_results` of its records.

    HTTP failures become `SourceError`s that name the source but not the URL (which may hold a key).
    """
    source = get_source(ctx.source)
    try:
        records = list(islice(source.search(ctx) or (), max(ctx.max_results, 0)))
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        raise SourceError(source.name, f"HTTP {status}", status) from None
    except httpx.HTTPError as exc:
        raise SourceError(source.name, f"request failed ({type(exc).__name__})") from None
    finally:
        ctx.close()
    for record in records:
        if not isinstance(record, SourceRecord):
            raise TypeError(f"Search source {source.name} returned {type(record).__name__}; "
                            "return SourceRecord objects (ctx.record(...) builds one)")
    return records


# The built-in sources keep their own clients, which send source-specific headers, tokens and pacing
# keys. The hosts they request are paced by the services in `rate.SERVICES`, and the keys they read
# are in `config.ENV_KEYS`, so they declare neither.

@search_source("arxiv", description="arXiv (preprints)")
def _arxiv(ctx: SearchContext) -> list[SourceRecord]:
    return arxiv.search(ctx.keywords, ctx.since)


@search_source("openreview", description="OpenReview (conference submissions, including under review)")
def _openreview(ctx: SearchContext) -> list[SourceRecord]:
    return openreview.search(ctx.keywords)


@search_source("s2", description="Semantic Scholar (broad)")
def _s2(ctx: SearchContext) -> list[SourceRecord]:
    return s2.search(ctx.keywords, ctx.since, ctx.env.get("S2_API_KEY"))


@search_source("pubmed", description="PubMed (biomedicine)")
def _pubmed(ctx: SearchContext) -> list[SourceRecord]:
    return pubmed.search(ctx.keywords, ctx.since, ctx.env.get("NCBI_API_KEY"))
