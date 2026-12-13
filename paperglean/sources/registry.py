"""Registry of the venues PaperGlean can ingest: built-ins and plugins.

A venue is a conference, a journal or a feed. Conferences and journals are ingested on request;
feeds (arXiv and any a plugin adds) are collected by every daily run and follow the recency window.
"""

import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any

import httpx

from paperglean.models import PUBLISHED, Bucket, DecisionType, SourceRecord
from paperglean.papers import plugins as _plugins
from paperglean.papers.config import ROUTE_PAPERS, ROUTES
from paperglean.papers.rate import pace_hosts, source_client

VENUE_ID = re.compile(r"[a-z][a-z0-9_]*")
ENTRY_POINT_GROUP = "paperglean.plugins"  # installed distributions advertise plugin modules here
SUPPORTED_EDITIONS = 5  # conference editions ingest accepts: the newest year and the four before it
BUILTIN_ORDER = (
    "arxiv", "biorxiv", "iclr", "icml", "neurips", "colt", "jmlr", "natmi",
    "natmeth", "natbiotech", "natgenet", "genomebiol", "cellsyst", "natcomm",
)
_EMPTY: Mapping[str, Any] = MappingProxyType({})


@dataclass
class IngestContext:
    """What a venue's `fetch` and `editions` receive for one ingest.

    `year` is the conference edition (None for journals, feeds and edition discovery), `since` the
    earliest publication date to return, and `limit` the largest number of records to yield. A
    feed returns papers published from `since` to `today`.
    `options` holds the validated `sources.<id>` settings. Use `client` for HTTP requests:
    it is created on first use and paces requests per host.
    """

    venue: "VenueSpec"
    today: date
    year: int | None = None
    since: date | None = None
    limit: int | None = None
    options: Mapping[str, Any] = _EMPTY
    env: Mapping[str, str] = _EMPTY
    decision_overrides: Mapping[str, DecisionType] = _EMPTY
    editions: int = SUPPORTED_EDITIONS
    stats: dict[str, Any] = field(default_factory=dict)
    _client: httpx.Client | None = field(default=None, repr=False)

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = source_client(follow_redirects=True, timeout=30)
        return self._client

    def count(self, name: str, amount: int = 1) -> None:
        """Add to a counter reported in the ingest stats."""
        self.stats[name] = self.stats.get(name, 0) + amount

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


Fetch = Callable[[IngestContext], Iterator[SourceRecord]]


@dataclass(frozen=True)
class VenueSpec:
    """One ingestable venue. `name` is stored as `papers.venue` and identifies its papers.

    `bucket` is `Bucket.CONFERENCE`, `Bucket.JOURNAL` or `Bucket.FEED` (a source collected on every
    daily run; arXiv's papers alone are stored without a venue name). `env` names the environment
    variables the venue reads from `ctx.env` besides PaperGlean's own keys. `route` is the full-text
    route its papers are read through: `ml` (arXiv first) or `ai4bio` (PubMed Central and the publisher
    first, preprints after); every venue names one.
    """

    id: str
    name: str
    bucket: Bucket
    fetch: Fetch | None
    editions: Callable[[IngestContext], list[int]] | None = None
    hosts: Mapping[str, float] = field(default_factory=dict)
    options: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None
    origin: str = "builtin"
    env: tuple[str, ...] = ()
    route: str = ""

    @property
    def kind(self) -> str:
        """`conference`, `journal` or `feed`, as messages name the venue's kind."""
        return {Bucket.CONFERENCE: "conference", Bucket.JOURNAL: "journal"}.get(self.bucket, "feed")

    def validate_options(self, raw: Mapping[str, Any] | None) -> Mapping[str, Any]:
        raw = {} if raw is None else raw
        if not isinstance(raw, Mapping):
            raise ValueError("must be a mapping")
        if self.options is None:
            if raw:
                raise ValueError(f"{self.id} accepts no options (got {', '.join(map(str, raw))})")
            return {}
        return self.options(dict(raw))


_specs: dict[str, VenueSpec] = {}
_plugin_errors: list[_plugins.PluginError] = []
_builtins_loaded = False


def _ensure_builtins() -> None:
    """Register the built-in venues on first use (they import this module)."""
    global _builtins_loaded
    if not _builtins_loaded:
        _builtins_loaded = True
        from paperglean.sources.builtin import register_builtins

        register_builtins()


def register(spec: VenueSpec) -> VenueSpec:
    """Add a venue.

    Hosts in `spec.hosts` that no existing service paces are paced together as service
    `venue_<id>` at the largest interval given; hosts PaperGlean already paces (OpenReview,
    Crossref, PMLR, ...) keep their shared schedule.
    """
    _ensure_builtins()
    if not isinstance(spec.id, str) or not VENUE_ID.fullmatch(spec.id):
        raise ValueError(f"Invalid venue id {spec.id!r}: use lowercase letters, digits and _ (start with a letter)")
    if spec.id == PUBLISHED:
        raise ValueError(
            f"Venue id {PUBLISHED!r} is reserved: a topic's `interest.{PUBLISHED}` names its published papers"
        )
    if spec.id in _specs:
        existing = _specs[spec.id]
        raise ValueError(f"Venue id {spec.id!r} is already registered ({_describe(existing)})")
    try:
        bucket = Bucket(spec.bucket)
    except ValueError:
        raise ValueError(f"Venue {spec.id} has an invalid bucket {spec.bucket!r}") from None
    if not isinstance(spec.name, str) or not spec.name.strip():
        raise ValueError(f"Venue {spec.id} needs a name")
    if not callable(spec.fetch):
        raise ValueError(f"Venue {spec.id} needs a fetch function")
    if spec.route not in ROUTES:
        raise ValueError(
            f"Venue {spec.id} needs route='ml' or route='ai4bio' (the full-text route for its papers: "
            f"ml for {ROUTE_PAPERS['ml']}; ai4bio for {ROUTE_PAPERS['ai4bio']}), not {spec.route!r}"
        )
    if bucket == Bucket.CONFERENCE and not callable(spec.editions):
        raise ValueError(f"Conference {spec.id} needs an editions function")
    for other in _specs.values():
        if other.bucket == bucket and other.name == spec.name:
            raise ValueError(f"Venue name {spec.name!r} is already used by {other.id} ({_describe(other)})")
    env = _plugins.env_names(spec.env, f"Venue {spec.id}")
    pace_hosts(f"venue_{spec.id}", spec.hosts, f"Venue {spec.id}")
    spec = replace(spec, bucket=bucket, hosts=MappingProxyType(dict(spec.hosts)), env=env)
    _specs[spec.id] = spec
    _plugins.add("venue", spec.id, origin=spec.origin, env=env, undo=lambda: unregister(spec.id))
    return spec


def unregister(venue_id: str) -> VenueSpec | None:
    """Remove a venue (its pacing service stays registered)."""
    _ensure_builtins()
    _plugins.remove("venue", venue_id)
    return _specs.pop(venue_id, None)


def _describe(spec: VenueSpec) -> str:
    return _plugins.describe(spec.origin)


def _order(spec: VenueSpec) -> tuple[int, int]:
    position = list(_specs).index(spec.id)
    if spec.origin == "builtin" and spec.id in BUILTIN_ORDER:
        return 0, BUILTIN_ORDER.index(spec.id)
    return 1, position


def venues() -> list[VenueSpec]:
    """All venues: built-ins in their fixed order, then the rest in registration order."""
    _ensure_builtins()
    return sorted(_specs.values(), key=_order)


def get(venue_id: str) -> VenueSpec | None:
    _ensure_builtins()
    return _specs.get(venue_id)


def conferences() -> list[VenueSpec]:
    return [spec for spec in venues() if spec.bucket == Bucket.CONFERENCE]


def journals() -> list[VenueSpec]:
    return [spec for spec in venues() if spec.bucket == Bucket.JOURNAL]


def feeds() -> list[VenueSpec]:
    return [spec for spec in venues() if spec.bucket == Bucket.FEED]


def id_for(bucket: str | None, name: str | None) -> str | None:
    """The venue id of a stored paper's bucket and venue name.

    Papers of plugin feeds carry the feed's name. Any other paper in the feed bucket is arXiv's:
    arXiv papers are stored without a venue name, and databases from before feeds may hold others.
    """
    _ensure_builtins()
    for spec in _specs.values():
        if spec.bucket == bucket and spec.name == name:
            return spec.id
    if bucket == Bucket.FEED:
        return "arxiv" if "arxiv" in _specs else None
    return None


def route_for(bucket: str | None, name: str | None) -> str:
    """The full-text route of a stored paper's venue; `ml` for a venue no longer registered."""
    spec = get(id_for(bucket, name) or "")
    return spec.route if spec is not None else "ml"


def load_plugins(directory: Path | None = None, *, entry_points: bool = True) -> list[_plugins.PluginError]:
    """Import every plugin: files in `directory` (default: the shared plugin directory), then installed entry points.

    Every command loads plugins through this function before it validates settings or profiles.
    Failures are remembered for `check` and for unknown-id errors.
    """
    if directory is None:
        from paperglean.paths import shared_paths

        directory = shared_paths().plugins
    errors = _plugins.load_all(directory, group=ENTRY_POINT_GROUP if entry_points else None)
    for error in errors:
        if error not in _plugin_errors:
            _plugin_errors.append(error)
    return errors


def plugin_errors() -> list[_plugins.PluginError]:
    return list(_plugin_errors)


def plugin_hint() -> str:
    """A suffix for unknown-venue errors that may come from a plugin that failed to load."""
    if not _plugin_errors:
        return ""
    return " (plugins failed to load: " + "; ".join(map(str, _plugin_errors)) + ")"


def apply_decision_overrides(
    records: Iterator[SourceRecord], overrides: Mapping[str, DecisionType],
) -> Iterator[SourceRecord]:
    """Map a raw decision label by exact match, then `*`, else keep the adapter's tier."""
    for record in records:
        if overrides:
            decision = overrides.get(record.decision_raw) if record.decision_raw is not None else None
            decision = decision or overrides.get("*")
            if decision is not None and decision != record.decision_type:
                record = replace(record, decision_type=decision)
        yield record

