"""Collect the daily feeds and embed on-demand venue, journal and feed additions."""

import json
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import nullcontext
from datetime import date, timedelta
from hashlib import sha256
from itertools import islice
from time import time
from typing import Any

from paperglean.config import ConfigError, Settings
from paperglean.embed.base import EmbeddingClient
from paperglean.embed.service import embed_papers
from paperglean.models import Bucket, DecisionType, SourceRecord, Status
from paperglean.paths import shared_paths
from paperglean.profile import Profile
from paperglean.sources import registry
from paperglean.sources.registry import IngestContext, VenueSpec
from paperglean.sources.settings import edition_overrides
from paperglean.store.db import Database, normalize_title
from paperglean.store.venue_cache import VenueCache, decode_record, encode_record, open_venue_cache
from paperglean.venues import venue_id_for

DRY_RUN_LIMIT = 5
CONFERENCE_CACHE_SECONDS = 24 * 60 * 60
JOURNAL_CACHE_SECONDS = 6 * 60 * 60


def collect(db: Database, records: Iterable[SourceRecord], stats: dict) -> set[int]:
    """Store each record, counting `fetched`, `added` and `match_conflicts`; return the papers that need embedding.

    A record whose matching rules point at different stored papers is attached to one of them and counted
    under `match_conflicts`, with the titles involved under `match_conflict_titles` (see `upsert_paper_match`).
    """
    pending = set()
    seen = set()
    stats.update(fetched=0, added=0, decision_types={}, decision_raw={})
    for record in records:
        key = normalize_title(record.title)
        if not key or key in seen:
            continue
        seen.add(key)
        with db.transaction(immediate=True):
            stored = db.upsert_paper_match(record)
        paper_id = stored.paper_id
        stats["fetched"] += 1
        stats["added"] += stored.added
        if stored.conflicts:
            stats["match_conflicts"] = stats.get("match_conflicts", 0) + 1
            titles = db.paper_titles([paper_id, *stored.conflicts])
            stats.setdefault("match_conflict_titles", []).append(
                {"record": record.title, "attached_to": titles.get(paper_id),
                 "left_alone": [titles.get(other) for other in stored.conflicts]},
            )
        if stored.added or stored.status == Status.INGESTED:
            pending.add(paper_id)
        for name, value in (
            ("decision_types", record.decision_type or "unclassified"),
            ("decision_raw", record.decision_raw or "(none)"),
        ):
            counts = stats[name]
            counts[value] = counts.get(value, 0) + 1
    return pending


def feed_errors(data: dict[str, Any]) -> dict[str, str]:
    """The feeds whose collection failed in a daily run's stats; runs from before feeds kept arXiv's under `arxiv`."""
    feeds = data["feeds"] if "feeds" in data else {"arxiv": data.get("arxiv") or {}}
    return {feed_id: entry["error"] for feed_id, entry in feeds.items() if (entry or {}).get("error")}


def feed_options(spec: VenueSpec, settings: Settings, profile: Profile | None) -> Mapping[str, Any]:
    """A feed's validated options: arXiv's categories come from the profile, other feeds' from `sources.<id>`."""
    if spec.id == "arxiv" and spec.origin == "builtin":
        if profile is None or not profile.arxiv_categories:
            raise ConfigError("arXiv's categories come from arxiv_categories in profile.yaml, which needs arxiv in feeds")
        return spec.validate_options({"categories": list(profile.arxiv_categories)})
    options = settings.sources.get(spec.id)
    return spec.validate_options(None) if options is None else options


def first_feed_day(run_date: date) -> date:
    """Where a feed's first daily collection starts: yesterday, or Thursday when yesterday was Friday to Sunday."""
    first_day = run_date - timedelta(days=1)
    while first_day.weekday() >= 4:
        first_day -= timedelta(days=1)
    return first_day


def _feed_since(db: Database, settings: Settings, feed_id: str, run_date: date) -> date:
    """Resume after the feed's last completed collection, or from an interrupted one, within the window."""
    previous = db.feed_completed_on(feed_id, run_date)
    oldest_day = run_date - timedelta(days=settings.arxiv_window_days)
    if previous:
        return max(oldest_day, date.fromisoformat(previous) - timedelta(days=1))
    first_day = first_feed_day(run_date)
    interrupted_since = db.feed_interrupted_since(feed_id, run_date)
    if interrupted_since:
        first_day = max(oldest_day, min(first_day, date.fromisoformat(interrupted_since)))
    return first_day


def collect_feed(
    db: Database, settings: Settings, profile: Profile | None, spec: VenueSpec, run_date: date, stats: dict,
) -> None:
    """Collect one feed's papers since its recorded progress into the pool, counting them in `stats`.

    A failing plugin raises `PluginFailure`; a built-in source's outage raises `SourceError`.
    """
    ctx = IngestContext(
        venue=spec, today=run_date, since=_feed_since(db, settings, spec.id, run_date),
        options=feed_options(spec, settings, profile), env=settings.env,
    )
    stats["since"] = ctx.since.isoformat()
    try:
        collect(db, _feed_records(ctx), stats)
    finally:
        ctx.close()
        stats.pop("decision_types", None)
        stats.pop("decision_raw", None)
        stats.update(ctx.stats)
    stats["completed"] = True


def _feed_records(ctx: IngestContext) -> Iterator[SourceRecord]:
    """A feed's records published from `ctx.since` to `ctx.today`."""
    for record in _source_records(ctx):
        if record.paper_date is None or ctx.since <= record.paper_date:
            yield record


def _backfill_start(today: date, years: int) -> date:
    target_year = today.year - years
    try:
        return today.replace(year=target_year)
    except ValueError:
        return today.replace(year=target_year, day=28)


def venue_spec(venue_id: str, *, year: int | None = None, since: date | None = None) -> VenueSpec:
    """The registered conference, journal or feed for `paperglean ingest <id>`.

    Raises a ValueError listing the ids for an unknown one, or naming the option that fits its kind:
    `year` picks a conference edition, `since` a journal's or feed's start date.
    """
    spec = registry.get(venue_id)
    if spec is None:
        choices = ", ".join(spec.id for spec in registry.venues())
        raise ValueError(f"Unknown venue {venue_id!r}; choose one of {choices}{registry.plugin_hint()}")
    if spec.bucket == Bucket.CONFERENCE and since is not None:
        raise ValueError(f"{spec.name} is a conference: choose an edition with --year, not --since")
    if spec.bucket != Bucket.CONFERENCE and year is not None:
        raise ValueError(f"{spec.name} is a {spec.kind}: start from a date with --since, not --year")
    return spec


class PluginFailure(RuntimeError):
    """A venue plugin's code raised or yielded something other than records."""


def _guarded(spec: VenueSpec, call):
    """Run a plugin's code, naming the venue and plugin file in any error."""
    if spec.origin == "builtin":
        return call()
    try:
        return call()
    except Exception as exc:  # plugins may raise anything
        raise PluginFailure(f"Venue {spec.id} (plugin {spec.origin}) failed: {type(exc).__name__}: {exc}") from exc


_END = object()


def _guarded_records(spec: VenueSpec, records: Iterable[SourceRecord]) -> Iterator[SourceRecord]:
    iterator = _guarded(spec, lambda: iter(records))
    while True:
        record = _guarded(spec, lambda: next(iterator, _END))
        if record is _END:
            return
        if not isinstance(record, SourceRecord):
            raise PluginFailure(f"Venue {spec.id} ({spec.origin}) yielded {type(record).__name__}, not a record")
        yield record


def _context(
    db: Database, settings: Settings, spec: VenueSpec,
    *, today: date, since: date | None, limit: int | None, profile: Profile | None,
) -> IngestContext:
    """Resolve the reader's fetch options and the start date for a journal or feed."""
    if spec.bucket == Bucket.FEED:
        since = since or today - timedelta(days=settings.arxiv_window_days)
        options = feed_options(spec, settings, profile)
    else:
        options = settings.sources.get(spec.id)
        if options is None:
            options = spec.validate_options(None)
    if spec.bucket == Bucket.JOURNAL and since is None:
        previous = db.last_successful_run(f"ingest:{spec.id}")
        since = (
            date.fromisoformat(previous["finished_at"][:10]) + timedelta(days=1) if previous
            else _backfill_start(today, settings.ingest.journal_backfill_years)
        )
    return IngestContext(
        venue=spec, today=today, since=since, limit=limit, options=options, env=settings.env,
    )


def _cache_configuration(ctx: IngestContext) -> str | None:
    """Identify queries with the same source options without storing option or credential values."""
    spec = ctx.venue
    inputs = [spec.name, spec.bucket, spec.origin, dict(ctx.options)]
    if spec.origin != "builtin":
        inputs.extend((ctx.today.isoformat(), {name: ctx.env.get(name) for name in spec.env}))
    try:
        encoded = json.dumps(inputs, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        # Plugin validators can return objects with no stable JSON representation.
        return None
    return sha256(encoded.encode()).hexdigest()


def _edition(
    ctx: IngestContext, settings: Settings, year: int | None,
    cache: VenueCache | None, configuration: str, fresh_after: float,
) -> str:
    spec = ctx.venue
    if spec.bucket != Bucket.CONFERENCE:
        # A journal's records span years, so its venue-level labels are the ones known before fetching.
        ctx.decision_overrides = edition_overrides(settings.decision_overrides, spec.id, None)
        return spec.id
    snapshot = cache.lookup("editions", configuration, fresh_after) if cache is not None else None
    if snapshot is None:
        found = _guarded(spec, lambda: list(spec.editions(ctx)))
        if not found:
            raise ValueError(f"{spec.name} has no published editions")
        if cache is not None and ctx.limit is None:
            cache.save("editions", configuration, time(), found, ctx.stats)
    else:
        found, stats = snapshot
        ctx.stats.update(stats)
    latest = max(found)
    year = latest if year is None else year
    window = registry.SUPPORTED_EDITIONS
    if not latest - window < year <= latest:
        raise ValueError(
            f"{spec.name} {year} has no accepted papers yet; the newest is {latest}" if year > latest
            else f"{spec.name} ingest supports {latest - window + 1}–{latest}"
        )
    ctx.year = year
    edition = f"{spec.id}-{year}"
    ctx.decision_overrides = edition_overrides(settings.decision_overrides, spec.id, year)
    return edition


def _source_records(ctx: IngestContext) -> Iterator[SourceRecord]:
    spec = ctx.venue
    records = _guarded_records(spec, _guarded(spec, lambda: spec.fetch(ctx)))
    if spec.bucket == Bucket.FEED:
        records = (record for record in records if record.paper_date is None or record.paper_date <= ctx.today)
    return records if ctx.limit is None else islice(records, ctx.limit)


def _journal_overrides(
    records: Iterator[SourceRecord], overrides: Mapping[str, Mapping[str, DecisionType]], venue: str,
) -> Iterator[SourceRecord]:
    """Apply a journal's decision overrides to each record by the record's own year."""
    for record in records:
        yield from registry.apply_decision_overrides(
            iter([record]), edition_overrides(overrides, venue, record.venue_year),
        )


def _ingest_records(
    ctx: IngestContext, cache: VenueCache | None, configuration: str, fresh_after: float,
    overrides: Mapping[str, Mapping[str, DecisionType]],
) -> Iterator[SourceRecord]:
    spec = ctx.venue
    if cache is None:
        records = _source_records(ctx)
    else:
        scope = f"year:{ctx.year}" if spec.bucket == Bucket.CONFERENCE else f"since:{ctx.since.isoformat()}"
        if spec.origin != "builtin" and ctx.decision_overrides:
            # Plugins may read the overrides while fetching. Built-in adapters apply them only after lookup.
            overrides = json.dumps(dict(ctx.decision_overrides), sort_keys=True)
            configuration = sha256(f"{configuration}/{overrides}".encode()).hexdigest()
        snapshot = cache.lookup(scope, configuration, fresh_after)
        if snapshot is not None:
            stored, stats = snapshot
            if ctx.limit is None:
                ctx.stats.update(stats)
            records = map(decode_record, islice(stored, ctx.limit))
        elif ctx.limit is None:
            complete = list(_source_records(ctx))
            fetched_at = time()
            cache.save(
                scope, configuration, fetched_at, [encode_record(record) for record in complete], ctx.stats,
                prune_before=fetched_at - JOURNAL_CACHE_SECONDS if spec.bucket == Bucket.JOURNAL else None,
            )
            records = iter(complete)
        else:
            # Keep the venue locked until a sampled fetch has used the source.
            records = iter(list(_source_records(ctx)))
    if spec.bucket == Bucket.CONFERENCE:
        records = registry.apply_decision_overrides(records, ctx.decision_overrides)
    elif spec.bucket == Bucket.JOURNAL and any(key == spec.id or key.startswith(f"{spec.id}-") for key in overrides):
        records = _journal_overrides(records, overrides, spec.id)
    return records


def ingest(
    db: Database, settings: Settings, client: EmbeddingClient | None, source_id: str,
    *, today: date, year: int | None = None, since: date | None = None, limit: int | None = None,
    dry_run: bool = False, refresh: bool = False, profile: Profile | None = None,
) -> dict[str, Any]:
    """Add one conference edition, new journal articles or a feed's recent papers to the pool and embed them.

    A feed starts at `since` (default: the recency window) and leaves the daily run's progress alone;
    `profile` supplies arXiv's categories. With `dry_run`, fetch at most `limit` (default 5) records
    and return them with their decision counts, without updating the pool or embedding. With
    `refresh`, fetch a venue snapshot unless another ingest already refreshed it during this call.
    """
    spec = venue_spec(source_id, year=year, since=since)
    if refresh and spec.bucket == Bucket.FEED:
        raise ValueError("--refresh applies to conferences and journals; feeds always fetch from the source")
    if dry_run and limit is None:
        limit = DRY_RUN_LIMIT
    ctx = _context(db, settings, spec, today=today, since=since, limit=limit, profile=profile)
    configuration = _cache_configuration(ctx) if spec.bucket != Bucket.FEED else None
    cache_path = shared_paths().venue_records
    # A cold sample goes directly to the source and leaves the shared cache alone.
    cache_scope = (
        open_venue_cache(cache_path, spec.id)
        if configuration is not None and (limit is None or cache_path.is_file()) else nullcontext()
    )
    requested_at = time()
    ttl = JOURNAL_CACHE_SECONDS if spec.bucket == Bucket.JOURNAL else CONFERENCE_CACHE_SECONDS
    run_id = None
    stats = {
        "since": ctx.since.isoformat() if ctx.since else None, "embedded": 0,
        "embedding_cache_hits": 0, "embedding_retries": 0,
    }
    try:
        try:
            with cache_scope as cache:
                fresh_after = requested_at if refresh else time() - ttl
                edition = _edition(ctx, settings, year, cache, configuration or "", fresh_after)
                if not dry_run:
                    run_id = db.start_run(f"ingest:{edition}")
                records = _ingest_records(ctx, cache, configuration or "", fresh_after, settings.decision_overrides)
            if dry_run:
                return _preview(ctx, edition, list(records))
            ids = collect(db, records, stats)
        finally:
            ctx.close()
            stats.update(ctx.stats)
        papers = [db.get_paper(paper_id) for paper_id in sorted(ids)]
        stats["embedded"], stats["embedding_cache_hits"] = embed_papers(db, settings, client, papers)
        stats["embedding_retries"] = getattr(client, "retry_count", 0)
        if stats["embedded"] < len(papers):
            raise RuntimeError(f"Embedding incomplete for {len(papers) - stats['embedded']} papers")
    except Exception as exc:
        if run_id is not None:
            db.finish_run(run_id, stats=stats, error=str(exc))
        raise
    db.finish_run(run_id, stats=stats)
    return stats


def _preview(ctx: IngestContext, edition: str, records: list[SourceRecord]) -> dict[str, Any]:
    return {
        "id": edition,
        "origin": ctx.venue.origin,
        "since": ctx.since.isoformat() if ctx.since else None,
        "fetched": len(records),
        **ctx.stats,
        "decision_types": dict(Counter(record.decision_type or "unclassified" for record in records)),
        "decision_raw": dict(Counter(record.decision_raw or "(none)" for record in records)),
        "records": [
            {
                "title": record.title,
                "date": record.paper_date.isoformat() if record.paper_date else None,
                "url": record.url,
                "pdf_url": record.pdf_url,
                "decision_raw": record.decision_raw,
                "decision_type": record.decision_type,
            }
            for record in records
        ],
    }


def ingest_list(db: Database) -> list[dict[str, Any]]:
    counts = Counter()
    for bucket, name, year, papers in db.venue_paper_counts():
        venue = venue_id_for(bucket, name)
        if venue is None:
            continue
        if bucket in (Bucket.JOURNAL, Bucket.FEED):
            counts[venue] += papers
        elif year:
            counts[f"{venue}-{year}"] += papers
    return [
        {"id": venue, "papers": counts[venue], "last_ingested_at": last_ingested_at}
        for venue, last_ingested_at in db.ingest_runs()
    ]
