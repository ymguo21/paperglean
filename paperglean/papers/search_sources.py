"""Named search sources: each finds papers by keywords in one index.

A search source is a callable `(ctx: SearchContext) -> Iterable[SourceRecord]`. It returns the
index's best hits for `ctx.keywords`, most relevant first; only the first `ctx.max_results` are
read. It may pass `ctx.since` (a year) to the index to narrow the request. The service then does
the same for every source: it drops records published before `since`, adds citation counts,
sorts, keeps `limit` records and reports notices.

Register a source with `@search_source("name", description=...)` or `register_source`. Settings
choose which registered sources are offered (`search_sources`, the first being the default), as
`fetch_order` does for full-text fetchers; a registered source that is not listed is refused.
`hosts` maps each host the source requests through `ctx.client` to the minimum seconds between
requests, and `env=("NAME", ...)` declares the environment variables it reads from `ctx.env`; they
are then loaded along with the built-in keys.
"""

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from itertools import islice
from types import MappingProxyType
from typing import Any

import httpx

from . import arxiv, host, openalex, openreview, plugins, pubmed, s2
from .errors import SourceError
from .models import Bucket, SourceRecord
from .rate import pace_hosts, source_client

__all__ = [
    "Bucket", "SearchContext", "SearchSource", "SourceError", "SourceRecord", "enabled_source", "get_source",
    "register_source", "registered_sources", "search_source", "unregister_source", "validate_sources",
]

KIND = "search source"  # how registrations are named in plugin records and `check`
MAX_RESULTS = 100  # hits the service reads from a source; sorting reorders only these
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
    """One registered search source. `description` names the index and what it covers, e.g. "arXiv (preprints)"."""

    name: str
    search: Search
    description: str
    hosts: Mapping[str, float]
    env: tuple[str, ...]
    origin: str


_REGISTRY: dict[str, SearchSource] = {}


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
    """A registered source, enabled or not (tests and `run_source` run any registered source)."""
    try:
        return _REGISTRY[name]
    except (KeyError, TypeError):
        raise ValueError(_unknown(name, _REGISTRY)) from None


def _unknown(name: object, offered: Iterable[str]) -> str:
    message = f"Unknown source {name}; use one of {', '.join(offered)}"
    failed = [str(plugin.origin) for plugin in plugins.loaded_plugins() if plugin.error]
    return message + (f" (plugins failed to load: {'; '.join(failed)})" if failed else "")


def validate_sources(names: Iterable[str]) -> tuple[str, ...]:
    """Return the enabled sources as a tuple after checking it is a nonempty list of unique registered names."""
    if isinstance(names, str | bytes) or not isinstance(names, list | tuple):
        raise ValueError("must be a nonempty list of search source names")
    enabled = tuple(names)
    if not enabled:
        raise ValueError("must be a nonempty list of search source names")
    seen = set()
    for name in enabled:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("must list search source names as nonempty strings")
        if name in seen:
            raise ValueError(f"lists search source {name!r} more than once")
        if name not in _REGISTRY:
            raise ValueError(f"Unknown search source {name!r}; registered sources: {', '.join(_REGISTRY)}")
        seen.add(name)
    return enabled


def enabled_source(name: str, enabled: Iterable[str]) -> SearchSource:
    """The source `name` if settings enable it; otherwise a ValueError that says how to enable it."""
    enabled = tuple(enabled)
    if name in enabled and name in _REGISTRY:
        return _REGISTRY[name]
    if isinstance(name, str) and name in _REGISTRY:
        raise ValueError(f"Search source {name} is not enabled; add it to {host.search_setting()} to use it "
                         f"(enabled: {', '.join(enabled)})")
    raise ValueError(_unknown(name, enabled))


def enabled_sources(enabled: Iterable[str]) -> list[SearchSource]:
    """The enabled sources that are registered, in settings order (the default first)."""
    return [_REGISTRY[name] for name in enabled if name in _REGISTRY]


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
# are in `config.ENV_KEYS` or, for PubMed's optional key, declared with `env=`.

@search_source("arxiv", description="arXiv (preprints)")
def _arxiv(ctx: SearchContext) -> list[SourceRecord]:
    return arxiv.search(ctx.keywords, ctx.since)


@search_source("openreview", description="OpenReview (conference submissions, including under review)")
def _openreview(ctx: SearchContext) -> list[SourceRecord]:
    return openreview.search(ctx.keywords)


@search_source("s2", description="Semantic Scholar (broad)")
def _s2(ctx: SearchContext) -> list[SourceRecord]:
    return s2.search(ctx.keywords, ctx.since, ctx.env.get("S2_API_KEY"))


@search_source("openalex", description="OpenAlex (broad, all fields)")
def _openalex(ctx: SearchContext) -> list[SourceRecord]:
    return openalex.search(ctx.keywords, ctx.since, ctx.env.get("OPENALEX_API_KEY"))


@search_source("pubmed", description="PubMed (biomedicine)", env=(pubmed.KEY,))
def _pubmed(ctx: SearchContext) -> list[SourceRecord]:
    return [
        pubmed.source_record(found, source="pubmed")
        for found in pubmed.search(ctx.keywords, ctx.since, ctx.env.get(pubmed.KEY), ctx.max_results)
    ]
