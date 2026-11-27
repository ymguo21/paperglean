"""Collect arXiv for daily and embed on-demand venue and journal additions."""

from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import date, timedelta
from itertools import islice
from typing import Any

from paperglean.config import Settings
from paperglean.embed.base import EmbeddingClient
from paperglean.embed.service import embed_papers
from paperglean.models import Bucket, SourceRecord, Status
from paperglean.profile import Profile
from paperglean.papers.arxiv import ArxivAdapter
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


def collect_arxiv(
    db: Database, settings: Settings, profile: Profile, run_date: date, stats: dict,
) -> None:
    previous = db.conn.execute(
        """
        SELECT json_extract(stats_json, '$.run_date') AS run_date
        FROM runs WHERE job IN ('daily', 'extra') AND run_date <= ?
        AND (
            json_extract(stats_json, '$.arxiv.completed') = 1
            OR (status = 'succeeded' AND json_extract(stats_json, '$.arxiv.error') IS NULL)
        )
        ORDER BY id DESC LIMIT 1
        """, (run_date.isoformat(),),
    ).fetchone()
    oldest_day = run_date - timedelta(days=settings.arxiv_window_days)
    if previous:
        first_day = max(oldest_day, date.fromisoformat(previous["run_date"]) - timedelta(days=1))
    else:
        first_day = run_date - timedelta(days=1)
        while first_day.weekday() >= 4:
            first_day -= timedelta(days=1)
        interrupted_since = db.conn.execute(
            """
            SELECT MIN(json_extract(stats_json, '$.arxiv.since')) FROM runs
            WHERE job IN ('daily', 'extra') AND json_extract(stats_json, '$.run_date') <= ?
            """, (run_date.isoformat(),),
        ).fetchone()[0]
        if interrupted_since:
            first_day = max(oldest_day, min(first_day, date.fromisoformat(interrupted_since)))
    stats["since"] = first_day.isoformat()
    adapter = ArxivAdapter(profile.arxiv_categories, until=run_date)
    try:
        collect(db, adapter.fetch(since=first_day), stats)
    finally:
        stats.pop("decision_types", None)
        stats.pop("decision_raw", None)
    stats["completed"] = True


def _backfill_start(today: date, years: int) -> date:
    target_year = today.year - years
    try:
        return today.replace(year=target_year)
    except ValueError:
        return today.replace(year=target_year, day=28)


def venue_spec(kind: str, venue_id: str) -> VenueSpec:
    """The registered venue for `paperglean ingest <kind> <id>`, or a ValueError listing the choices."""
    if kind not in ("venue", "journal"):
        raise ValueError(f"Unknown ingestion kind {kind!r}")
    bucket = Bucket.CONFERENCE if kind == "venue" else Bucket.JOURNAL
    spec = registry.get(venue_id)
    if spec is not None and spec.bucket == bucket:
        return spec
    label = "Venue" if kind == "venue" else "Journal"
    choices = ", ".join(spec.id for spec in registry.venues() if spec.bucket == bucket)
    detail = f"; {venue_id} is a {spec.bucket}, run `paperglean ingest {spec.kind} {venue_id}`" if spec else ""
    raise ValueError(f"{label} must be one of {choices}{detail}{registry.plugin_hint() if spec is None else ''}")


def _guarded(spec: VenueSpec, call):
    """Run a plugin's code, naming the venue and plugin file in any error."""
    if spec.origin == "builtin":
        return call()
    try:
        return call()
    except Exception as exc:  # noqa: BLE001  (plugins may raise anything)
        raise RuntimeError(f"Venue {spec.id} (plugin {spec.origin}) failed: {type(exc).__name__}: {exc}") from exc


_END = object()


def _guarded_records(spec: VenueSpec, records: Iterable[SourceRecord]) -> Iterator[SourceRecord]:
    iterator = _guarded(spec, lambda: iter(records))
    while True:
        record = _guarded(spec, lambda: next(iterator, _END))
        if record is _END:
            return
        if not isinstance(record, SourceRecord):
            raise RuntimeError(f"Venue {spec.id} ({spec.origin}) yielded {type(record).__name__}, not a record")
        yield record


def _context(
    db: Database, settings: Settings, kind: str, venue_id: str,
    *, today: date, year: int | None, since: date | None, limit: int | None,
) -> tuple[IngestContext, str]:
    """Resolve the venue, edition or start date; return the context and the run's id."""
    spec = venue_spec(kind, venue_id)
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
    if spec.bucket == Bucket.CONFERENCE:
        records = registry.apply_decision_overrides(records, ctx.decision_overrides)
    return records if ctx.limit is None else islice(records, ctx.limit)


def ingest(
    db: Database, settings: Settings, client: EmbeddingClient | None, kind: str, source_id: str,
    *, today: date, year: int | None = None, since: date | None = None, limit: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Add one conference edition or new journal articles to the pool and embed them.

    With `dry_run`, fetch at most `limit` (default 5) records and return them with their
    decision counts, without writing to the database or embedding.
    """
    if dry_run:
        return _dry_run(db, settings, kind, source_id, today=today, year=year, since=since,
                        limit=DRY_RUN_LIMIT if limit is None else limit)
    ctx, edition = _context(db, settings, kind, source_id, today=today, year=year, since=since, limit=limit)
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
    *, today: date, year: int | None, since: date | None, limit: int,
) -> dict[str, Any]:
    ctx, edition = _context(db, settings, kind, source_id, today=today, year=year, since=since, limit=limit)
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
    for bucket, name, year in db.conn.execute(
        "SELECT bucket, venue, venue_year FROM papers WHERE bucket != 'arxiv' AND NOT seed_only"
    ):
        venue = venue_id_for(bucket, name)
        if venue is None:
            continue
        if bucket == Bucket.JOURNAL:
            counts[venue] += 1
        elif year:
            counts[f"{venue}-{year}"] += 1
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
