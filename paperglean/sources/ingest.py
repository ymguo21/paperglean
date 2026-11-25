"""Collect arXiv for daily and embed on-demand venue and journal additions."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import replace
from datetime import date, datetime, timedelta
from typing import Any

from paperglean.config import CONFERENCES, Settings
from paperglean.embed.base import EmbeddingClient
from paperglean.embed.service import embed_papers
from paperglean.models import Bucket, DecisionType, SourceRecord, Status
from paperglean.profile import Profile
from paperglean.papers.arxiv import ArxivAdapter
from paperglean.sources.colt import ColtAdapter, latest_colt_year
from paperglean.sources.jmlr import JmlrAdapter
from paperglean.sources.natmi import NatmiAdapter
from paperglean.sources.openreview import OpenReviewAdapter
from paperglean.store.db import Database, normalize_title
from paperglean.venues import venue_id_for

SUPPORTED_EDITIONS = 5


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


def _latest_edition(family: str, today: date) -> int:
    """Return the newest year with accepted papers at the conference's source."""
    if family == "colt":
        return latest_colt_year()
    for year in range(today.year + 1, today.year - SUPPORTED_EDITIONS, -1):
        if next(OpenReviewAdapter(f"{family}-{year}").fetch(limit=1), None) is not None:
            return year
    raise ValueError(
        f"OpenReview lists no accepted {CONFERENCES[family]} papers since {today.year - SUPPORTED_EDITIONS + 1}"
    )


def ingest(
    db: Database, settings: Settings, client: EmbeddingClient, kind: str, source_id: str,
    *, today: date, year: int | None = None, since: date | None = None, limit: int | None = None,
) -> dict[str, Any]:
    if kind == "venue":
        if source_id not in CONFERENCES:
            raise ValueError(f"Venue must be one of {', '.join(CONFERENCES)}")
        family, name = source_id, CONFERENCES[source_id]
        latest = _latest_edition(family, today)
        year = latest if year is None else year
        if not latest - SUPPORTED_EDITIONS < year <= latest:
            raise ValueError(
                f"{name} {year} has no accepted papers yet; the newest is {latest}" if year > latest
                else f"{name} ingest supports {latest - SUPPORTED_EDITIONS + 1}–{latest}"
            )
        source_id = f"{family}-{year}"
        overrides = settings.decision_overrides.get(source_id, {})
        if family == "colt":
            adapter = ColtAdapter(year)
        else:
            adapter = OpenReviewAdapter(source_id, overrides)
    elif kind == "journal":
        if source_id == "jmlr":
            adapter = JmlrAdapter()
        elif source_id == "natmi":
            journal = settings.journals["natmi"]
            adapter = NatmiAdapter(journal["article_types"], issn=journal["issn"])
        else:
            raise ValueError(f"Unknown journal {source_id!r}")
        if since is None:
            previous = db.last_successful_run(f"ingest:{source_id}")
            if previous:
                since = date.fromisoformat(previous["finished_at"][:10]) + timedelta(days=1)
            else:
                since = _backfill_start(today, settings.journals["backfill_years"])
    else:
        raise ValueError(f"Unknown ingestion kind {kind!r}")

    run_id = db.start_run(f"ingest:{source_id}")
    stats = {
        "since": since.isoformat() if since else None, "embedded": 0,
        "embedding_cache_hits": 0, "embedding_retries": 0,
    }
    try:
        records = adapter.fetch(since=since, limit=limit)
        if kind == "venue" and family == "colt":
            records = (
                replace(record, decision_type=overrides.get(
                    record.decision_raw, overrides.get("*", DecisionType.UNTIERED)
                ))
                for record in records
            )
        ids = collect(db, records, stats)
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
