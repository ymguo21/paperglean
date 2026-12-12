"""Test venue, feed, full-text fetcher and search source plugins offline, with canned HTTP responses.

    from datetime import date
    from paperglean.testing import plugin_scope, run_venue

    def test_my_journal():
        with plugin_scope() as scope:
            scope.load("my_journal.py")                    # a file path or an importable module name
            run = run_venue("my_journal", http={"https://journal.example.org/rss.xml": FEED},
                            since=date(2026, 1, 1), today=date(2026, 11, 27))
        assert [record.title for record in run.records] == ["..."]
        assert run.stats == {"skipped_no_abstract": 1}

`run_feed("my_feed", http=..., today=...)` runs a daily feed the same way, with the daily run's
`since` and date filtering.

Everything registered inside `plugin_scope` (venues, fetchers, search sources, embedding providers,
LLM backends, rubrics and contribution profiles, pacing services, plugin modules)
is removed when the scope exits, so tests do not leak registrations into each other. The runners
give the plugin a client that answers from `http` and never touches the network or sleeps for
pacing; a request nothing matches fails the test with `UnexpectedRequest`.

`http` is a `MockHTTP`, a mapping from URL to response, or a handler `(httpx.Request) ->
httpx.Response`. A mapping key is a full URL, optionally prefixed with a method (`"POST https://..."`);
a key without a query string also matches requests with any query string. A value is a string
(text), bytes (PDF bytes get `application/pdf`), a dict or list (JSON), an int (an empty response
with that status), an `httpx.Response`, or a handler.

This module needs neither pytest nor respx.
"""

import importlib
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from itertools import islice
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any

import httpx

from paperglean.embed import registry as embedding_registry
from paperglean.llm import registry as llm_registry
from paperglean.models import Bucket, DecisionType, SourceRecord
from paperglean.papers import fetchers, plugins, rate, search_sources
from paperglean.papers.config import DEFAULT_PDF, PaperSettings, PDFSettings
from paperglean.papers.fetchers import Document
from paperglean.screen import rubrics
from paperglean.sources import registry
from paperglean.sources.registry import IngestContext

__all__ = [
    "FetcherRun", "MockHTTP", "PluginScope", "SearchRun", "UnexpectedRequest", "VenueRun", "plugin_scope", "run_feed",
    "run_fetcher", "run_search", "run_venue", "source_record",
]

Handler = Callable[[httpx.Request], httpx.Response]
TEST_PACKAGE = "paperglean_test_plugins"


class UnexpectedRequest(AssertionError):
    """The plugin made a request that no canned response matches."""


def _response(value: Any, request: httpx.Request) -> httpx.Response:
    if callable(value) and not isinstance(value, httpx.Response):
        value = value(request)
    if isinstance(value, httpx.Response):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return httpx.Response(value)
    if isinstance(value, bytes):
        headers = {"content-type": "application/pdf"} if value.startswith(b"%PDF") else {}
        return httpx.Response(200, content=value, headers=headers)
    if isinstance(value, str):
        return httpx.Response(200, text=value)
    if isinstance(value, dict | list):
        return httpx.Response(200, json=value)
    raise TypeError(f"Cannot turn {type(value).__name__} into a response for {request.url}")


class MockHTTP:
    """Canned HTTP responses; `requests` lists every request made, in order."""

    def __init__(self, routes: "Mapping[str, Any] | Handler | MockHTTP | None" = None):
        self.requests: list[httpx.Request] = []
        self._handler: Handler | None = None
        self._routes: dict[tuple[str | None, str], Any] = {}
        if callable(routes):
            self._handler = routes
        else:
            for key, value in (routes or {}).items():
                method, _, url = key.strip().rpartition(" ")
                self._routes[method.strip().upper() or None, url] = value

    def _match(self, request: httpx.Request) -> Any:
        url = str(request.url)
        bare = url.partition("?")[0]
        for method in (request.method, None):
            for candidate in (url, bare):
                if (method, candidate) in self._routes:
                    return self._routes[method, candidate]
        known = ", ".join(f"{method or ''} {url}".strip() for method, url in self._routes) or "none"
        raise UnexpectedRequest(f"No canned response for {request.method} {url} (canned: {known})")

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self._handler is not None:
            return _response(self._handler(request), request)
        return _response(self._match(request), request)

    def client(self) -> httpx.Client:
        """An unpaced client that answers every request from the canned responses."""
        return httpx.Client(
            transport=httpx.MockTransport(self.handle), follow_redirects=True, headers={"User-Agent": rate.USER_AGENT},
        )


def _mock(http: "MockHTTP | Mapping[str, Any] | Handler | None") -> MockHTTP:
    return http if isinstance(http, MockHTTP) else MockHTTP(http)


class PluginScope:
    """Loads plugins for one test; created by `plugin_scope`."""

    def __init__(self) -> None:
        self._modules: dict[str, ModuleType | None] = {}

    def load(self, plugin: str | Path) -> ModuleType:
        """Import a plugin file (a path ending in `.py`) or module (a dotted name) and return the module.

        Unlike PaperGlean's loader, an error in the plugin is raised, so the test shows its traceback.
        A module imported before is imported again, so it registers inside this scope.
        """
        path = Path(plugin)
        if isinstance(plugin, Path) or str(plugin).endswith(".py"):
            name = f"{TEST_PACKAGE}.{path.stem}"
            self._remember(name)
            return plugins.import_file(path, name)
        name = str(plugin)
        self._remember(name)
        sys.modules.pop(name, None)
        origin = f"module {name}"
        return plugins.import_plugin(origin, lambda: importlib.import_module(name))

    def _remember(self, name: str) -> None:
        if name not in self._modules:
            self._modules[name] = sys.modules.get(name)

    def _restore(self) -> None:
        for name, module in self._modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


@contextmanager
def plugin_scope() -> Iterator[PluginScope]:
    """Undo every venue, fetcher, embedding provider, LLM backend, rubric, profile, pacing service and plugin load."""
    registry.venues()  # register the built-ins first, so they survive the scope
    embedding_registry.providers()
    llm_registry.backends()
    rubrics.rubrics()
    tables = (
        registry._specs, fetchers._REGISTRY, embedding_registry._providers, plugins._registrations, plugins._loaded,
        rate._SERVICE_BY_HOST, llm_registry._backends, rubrics._rubrics, rubrics._profiles,
    )
    tables += (search_sources._REGISTRY, fetchers._DESCRIPTIONS)
    saved = [dict(table) for table in tables]
    services = {name: (set(hosts), interval) for name, (hosts, interval) in rate.SERVICES.items()}
    errors = list(registry._plugin_errors)
    scope = PluginScope()
    try:
        yield scope
    finally:
        scope._restore()
        for table, before in zip((*tables, rate.SERVICES), (*saved, services), strict=True):
            table.clear()
            table.update(before)
        registry._plugin_errors[:] = errors


@dataclass
class VenueRun:
    """What one offline ingest produced."""

    records: list[SourceRecord]
    stats: dict[str, Any]
    requests: list[httpx.Request]
    year: int | None = None
    editions: list[int] | None = None
    options: Mapping[str, Any] = field(default_factory=dict)


def run_venue(
    venue_id: str, *, http: "MockHTTP | Mapping[str, Any] | Handler | None" = None, year: int | None = None,
    since: date | None = None, limit: int | None = None, options: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None, decision_overrides: Mapping[str, str] | None = None,
    today: date | None = None,
) -> VenueRun:
    """Run a registered venue the way `paperglean ingest` does, offline.

    `options` is the raw `sources.<id>` mapping, validated by the venue's `options`. A conference
    runs `editions` first and ingests `year`, or the newest edition, within the supported window.
    `since` and `limit` filter as ingest does (unlike ingest, a journal without `since` is not
    limited to the backfill window). `decision_overrides` maps raw labels to decision types.
    Errors from the plugin are raised unchanged.
    """
    spec = registry.get(venue_id)
    if spec is None:
        raise ValueError(f"No venue {venue_id!r} is registered; load its plugin in plugin_scope() first")
    mock = _mock(http)
    ctx = IngestContext(
        venue=spec, today=today or date.today(), since=since, limit=limit,
        options=spec.validate_options(options), env=MappingProxyType(dict(env or {})),
        decision_overrides=MappingProxyType({label: DecisionType(tier)
                                             for label, tier in (decision_overrides or {}).items()}),
        _client=mock.client(),
    )
    found = None
    try:
        if spec.bucket == Bucket.CONFERENCE:
            found = list(spec.editions(ctx))
            if not found:
                raise ValueError(f"{spec.name} has no published editions")
            latest = max(found)
            year = latest if year is None else year
            if not latest - registry.SUPPORTED_EDITIONS < year <= latest:
                raise ValueError(f"{spec.name} {year} is outside the supported editions "
                                 f"{latest - registry.SUPPORTED_EDITIONS + 1}–{latest}")
            ctx.year = year
        records = iter(spec.fetch(ctx) or ())
        if spec.bucket in (Bucket.CONFERENCE, Bucket.JOURNAL):
            records = registry.apply_decision_overrides(records, ctx.decision_overrides)
        found_records = list(records if limit is None else islice(records, limit))
    finally:
        ctx.close()
    for record in found_records:
        if not isinstance(record, SourceRecord):
            raise TypeError(f"{venue_id} yielded {type(record).__name__}, not a record")
    return VenueRun(found_records, dict(ctx.stats), list(mock.requests), ctx.year, found, ctx.options)


def run_feed(
    feed_id: str, *, http: "MockHTTP | Mapping[str, Any] | Handler | None" = None, since: date | None = None,
    today: date | None = None, limit: int | None = None, options: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> VenueRun:
    """Run a registered feed the way a daily run collects it, offline.

    `since` defaults to where a feed's first daily collection starts (the weekday before `today`);
    records published before `since` or after `today` are dropped, as the daily run drops them.
    `options` is the raw `sources.<id>` mapping. Errors from the plugin are raised unchanged.
    """
    from paperglean.sources.ingest import first_feed_day

    spec = registry.get(feed_id)
    if spec is None or spec.bucket != Bucket.FEED:
        raise ValueError(f"No feed {feed_id!r} is registered; load its plugin in plugin_scope() first")
    today = today or date.today()
    since = first_feed_day(today) if since is None else since
    mock = _mock(http)
    ctx = IngestContext(
        venue=spec, today=today, since=since, limit=limit, options=spec.validate_options(options),
        env=MappingProxyType(dict(env or {})), _client=mock.client(),
    )
    try:
        records = (
            record for record in iter(spec.fetch(ctx) or ())
            if not isinstance(record, SourceRecord) or since <= record.paper_date <= today
        )
        found = list(records if limit is None else islice(records, limit))
    finally:
        ctx.close()
    for record in found:
        if not isinstance(record, SourceRecord):
            raise TypeError(f"{feed_id} yielded {type(record).__name__}, not a record")
    return VenueRun(found, dict(ctx.stats), list(mock.requests), options=ctx.options)


@dataclass
class FetcherRun:
    """What one fetcher returned: PDF bytes, a `Document` or None, and the requests it made."""

    result: bytes | Document | None
    requests: list[httpx.Request]


def run_fetcher(
    name: str, record: SourceRecord, *, http: "MockHTTP | Mapping[str, Any] | Handler | None" = None,
    env: Mapping[str, str] | None = None, pdf: PDFSettings = DEFAULT_PDF, route: str = "ml", figures: bool = True,
) -> FetcherRun:
    """Run one registered fetcher on `record`, offline; `ExtractionError` and other errors are raised unchanged.

    `route` and `figures` are what the fetcher sees in `ctx.route` and `ctx.figures`. Pass a `MockHTTP` as
    `http` to inspect its `requests` after an error.
    """
    func = fetchers.get_fetcher(name)
    mock = _mock(http)
    settings = PaperSettings(pdf=pdf, env=MappingProxyType(dict(env or {})))
    with mock.client() as client:
        result = func(fetchers.FetchContext(
            client=client, record=record, settings=settings, route=route, figures=figures,
        ))
    return FetcherRun(result, list(mock.requests))


@dataclass
class SearchRun:
    """What one search source returned, and the requests it made."""

    records: list[SourceRecord]
    requests: list[httpx.Request]


def run_search(
    name: str, keywords: str, *, http: "MockHTTP | Mapping[str, Any] | Handler | None" = None,
    since: int | None = None, env: Mapping[str, str] | None = None,
    max_results: int = search_sources.MAX_RESULTS,
) -> SearchRun:
    """Run one registered search source offline, as `paperglean paper search` runs it before ranking.

    Returns at most `max_results` records in the source's order; PaperGlean's own steps (the `since`
    filter, citation counts, sorting and the limit) are not applied. HTTP errors become
    `SourceError`s as in PaperGlean; other errors are raised unchanged.
    """
    if name not in search_sources.registered_sources():
        raise ValueError(f"No search source {name!r} is registered; load its plugin in plugin_scope() first")
    mock = _mock(http)
    ctx = search_sources.SearchContext(
        name, keywords, since=since, env=MappingProxyType(dict(env or {})), max_results=max_results,
        _client=mock.client(),
    )
    records = search_sources.run_source(ctx)
    return SearchRun(records, list(mock.requests))


def source_record(**fields: Any) -> SourceRecord:
    """A `SourceRecord` for fetcher tests; any field may be given, the rest get placeholder values."""
    base: dict[str, Any] = {
        "source": "test", "source_id": "1", "bucket": Bucket.JOURNAL, "title": "A Test Paper", "abstract": "",
        "authors": (), "paper_date": date(2026, 1, 1), "url": "https://example.org/paper/1",
    }
    return SourceRecord(**{**base, **fields})
