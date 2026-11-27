"""Collect the daily feeds and embed on-demand venue, journal and feed additions."""

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from datetime import date, timedelta
from itertools import islice
from typing import Any

from paperglean.config import Settings
from paperglean.embed.base import EmbeddingClient
from paperglean.embed.service import embed_papers
from paperglean.models import Bucket, SourceRecord, Status
from paperglean.profile import Profile
from paperglean.sources import registry
from paperglean.sources.registry import IngestContext, VenueSpec
from paperglean.store.db import Database, normalize_title
from paperglean.venues import venue_id_for

DRY_RUN_LIMIT = 5


def collect(db: Database, records: Iterable[SourceRecord], stats: dict) -> set[int]:
    pending = set()
    seen = set()
    stats.update(fetched=0, added=0, decision_types={}, decision_raw={})
    for record in records:
        key = normalize_title(record.title)
        if not key or key in seen:
            continue
        seen.add(key)
        with db.transaction(immediate=True):
            prior = db.find_paper_by_title(record.title)
            paper_id = db.upsert_paper(record)
        stats["fetched"] += 1
        stats["added"] += prior is None
        if prior is None or prior.status == Status.INGESTED:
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
        return spec.validate_options({"categories": list(profile.arxiv_categories)} if profile else None)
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
    path = f"$.feeds.{feed_id}"
    legacy = feed_id == "arxiv"
    previous = db.conn.execute(
        """
        SELECT json_extract(stats_json, '$.run_date') AS run_date
        FROM runs WHERE job IN ('daily', 'extra') AND run_date <= ?
        AND (
            json_extract(stats_json, ?) = 1
            OR (? AND json_extract(stats_json, '$.feeds') IS NULL AND (
                json_extract(stats_json, '$.arxiv.completed') = 1
                OR (status = 'succeeded' AND json_extract(stats_json, '$.arxiv.error') IS NULL)
            ))
        )
        ORDER BY id DESC LIMIT 1
        """, (run_date.isoformat(), f"{path}.completed", legacy),
    ).fetchone()
    oldest_day = run_date - timedelta(days=settings.arxiv_window_days)
    if previous:
        return max(oldest_day, date.fromisoformat(previous["run_date"]) - timedelta(days=1))
    first_day = first_feed_day(run_date)
    interrupted_since = db.conn.execute(
        """
        SELECT MIN(COALESCE(
            json_extract(stats_json, ?),
            CASE WHEN ? AND json_extract(stats_json, '$.feeds') IS NULL
                THEN json_extract(stats_json, '$.arxiv.since') END
        )) FROM runs
        WHERE job IN ('daily', 'extra') AND json_extract(stats_json, '$.run_date') <= ?
        """, (f"{path}.since", legacy, run_date.isoformat()),
    ).fetchone()[0]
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
    for record in _records(ctx):
        if record.paper_date is None or ctx.since <= record.paper_date:
            yield record


def _backfill_start(today: date, years: int) -> date:
    target_year = today.year - years
    try:
        return today.replace(year=target_year)
    except ValueError:
        return today.replace(year=target_year, day=28)


def venue_spec(kind: str, venue_id: str) -> VenueSpec:
    """The registered venue for `paperglean ingest <kind> <id>`, or a ValueError listing the choices."""
    buckets = {"venue": Bucket.CONFERENCE, "journal": Bucket.JOURNAL, "feed": Bucket.FEED}
    if kind not in buckets:
        raise ValueError(f"Unknown ingestion kind {kind!r}")
    bucket = buckets[kind]
    spec = registry.get(venue_id)
    if spec is not None and spec.bucket == bucket:
        return spec
    label = {"venue": "Venue", "journal": "Journal", "feed": "Feed"}[kind]
    choices = ", ".join(spec.id for spec in registry.venues() if spec.bucket == bucket)
    detail = f"; {venue_id} is a {spec.bucket}, run `paperglean ingest {spec.kind} {venue_id}`" if spec else ""
    raise ValueError(f"{label} must be one of {choices}{detail}{registry.plugin_hint() if spec is None else ''}")


class PluginFailure(RuntimeError):
    """A venue plugin's code raised or yielded something other than records."""


def _guarded(spec: VenueSpec, call):
    """Run a plugin's code, naming the venue and plugin file in any error."""
    if spec.origin == "builtin":
        return call()
    try:
        return call()
    except Exception as exc:  # noqa: BLE001  (plugins may raise anything)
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
    db: Database, settings: Settings, kind: str, venue_id: str,
    *, today: date, year: int | None, since: date | None, limit: int | None, profile: Profile | None = None,
) -> tuple[IngestContext, str]:
    """Resolve the venue, edition or start date; return the context and the run's id."""
    spec = venue_spec(kind, venue_id)
    if spec.bucket == Bucket.FEED:
        options = feed_options(spec, settings, profile)
    else:
        options = settings.sources.get(spec.id)
        if options is None:
            options = spec.validate_options(None)
    ctx = IngestContext(
        venue=spec, today=today, since=since, limit=limit, options=options, env=settings.env,
    )
    if spec.bucket == Bucket.CONFERENCE:
        found = _guarded(spec, lambda: list(spec.editions(ctx)))
        if not found:
            raise ValueError(f"{spec.name} has no published editions")
        latest = max(found)
        year = latest if year is None else year
        window = registry.SUPPORTED_EDITIONS
        if not latest - window < year <= latest:
            raise ValueError(
                f"{spec.name} {year} has no accepted papers yet; the newest is {latest}" if year > latest
                else f"{spec.name} ingest supports {latest - window + 1}–{latest}"
            )
        ctx.year = year
        ctx.decision_overrides = settings.decision_overrides.get(f"{spec.id}-{year}", {})
        return ctx, f"{spec.id}-{year}"
    if spec.bucket == Bucket.FEED:
        # A trial or backfill outside the daily run: by default the papers the daily run could still screen.
        ctx.since = since or today - timedelta(days=settings.arxiv_window_days)
        return ctx, spec.id
    if since is None:
        previous = db.last_successful_run(f"ingest:{spec.id}")
        if previous:
            ctx.since = date.fromisoformat(previous["finished_at"][:10]) + timedelta(days=1)
        else:
            ctx.since = _backfill_start(today, settings.ingest.journal_backfill_years)
    return ctx, spec.id


def _records(ctx: IngestContext) -> Iterator[SourceRecord]:
    spec = ctx.venue
    records = _guarded_records(spec, _guarded(spec, lambda: spec.fetch(ctx)))
    if spec.bucket == Bucket.FEED:
        records = (record for record in records if record.paper_date is None or record.paper_date <= ctx.today)
    if spec.bucket == Bucket.CONFERENCE:
        records = registry.apply_decision_overrides(records, ctx.decision_overrides)
    return records if ctx.limit is None else islice(records, ctx.limit)


def ingest(
    db: Database, settings: Settings, client: EmbeddingClient | None, kind: str, source_id: str,
    *, today: date, year: int | None = None, since: date | None = None, limit: int | None = None,
    dry_run: bool = False, profile: Profile | None = None,
) -> dict[str, Any]:
    """Add one conference edition, new journal articles or a feed's recent papers to the pool and embed them.

    A feed starts at `since` (default: the recency window) and leaves the daily run's progress alone;
    `profile` supplies arXiv's categories. With `dry_run`, fetch at most `limit` (default 5) records
    and return them with their decision counts, without writing to the database or embedding.
    """
    if dry_run:
        return _dry_run(db, settings, kind, source_id, today=today, year=year, since=since,
                        limit=DRY_RUN_LIMIT if limit is None else limit, profile=profile)
    ctx, edition = _context(db, settings, kind, source_id, today=today, year=year, since=since, limit=limit,
                            profile=profile)
    run_id = db.start_run(f"ingest:{edition}")
    stats = {
        "since": ctx.since.isoformat() if ctx.since else None, "embedded": 0,
        "embedding_cache_hits": 0, "embedding_retries": 0,
    }
    try:
        try:
            ids = collect(db, _records(ctx), stats)
        finally:
            ctx.close()
            stats.update(ctx.stats)
        papers = [db.get_paper(paper_id) for paper_id in sorted(ids)]
        stats["embedded"], stats["embedding_cache_hits"] = embed_papers(db, settings, client, papers)
        stats["embedding_retries"] = getattr(client, "retry_count", 0)
        if stats["embedded"] < len(papers):
            raise RuntimeError(f"Embedding incomplete for {len(papers) - stats['embedded']} papers")
    except Exception as exc:
        db.finish_run(run_id, stats=stats, error=str(exc))
        raise
    db.finish_run(run_id, stats=stats)
    return stats


def _dry_run(
    db: Database, settings: Settings, kind: str, source_id: str,
    *, today: date, year: int | None, since: date | None, limit: int, profile: Profile | None = None,
) -> dict[str, Any]:
    ctx, edition = _context(db, settings, kind, source_id, today=today, year=year, since=since, limit=limit,
                            profile=profile)
    try:
        records = list(_records(ctx))
    finally:
        ctx.close()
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
    for bucket, name, year, papers in db.conn.execute(
        "SELECT bucket, venue, venue_year, COUNT(*) FROM papers WHERE NOT seed_only GROUP BY bucket, venue, venue_year"
    ):
        venue = venue_id_for(bucket, name)
        if venue is None:
            continue
        if bucket in (Bucket.JOURNAL, Bucket.FEED):
            counts[venue] += papers
        elif year:
            counts[f"{venue}-{year}"] += papers
    return [
        {"id": row["job"].removeprefix("ingest:"),
         "papers": counts[row["job"].removeprefix("ingest:")],
         "last_ingested_at": row["last_ingested_at"]}
        for row in db.conn.execute(
            """
            SELECT job, MAX(finished_at) AS last_ingested_at FROM runs
            WHERE job LIKE 'ingest:%' AND status = 'succeeded' GROUP BY job ORDER BY job
            """
        )
    ]
