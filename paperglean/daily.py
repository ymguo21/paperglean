"""Run the feed-to-card pipeline and checkpoint its progress."""

import fcntl
import json
import logging
from collections.abc import Callable
from contextlib import suppress
from datetime import date
from functools import partial
from pathlib import Path

from paperglean.cards import assign_card_numbers
from paperglean.config import Settings
from paperglean.decide import decide
from paperglean.discovery import card_cluster_ids, cluster_states, emerging, ensure_map, label_clusters
from paperglean.embed.base import EmbeddingClient
from paperglean.embed.service import embed_pending
from paperglean.extract.sections import extract_paper
from paperglean.gate import resolve_profile_seeds, score_pool, train_gate
from paperglean.models import Candidate, Screening, SourceRecord, Status
from paperglean.paths import shared_paths, user_paths
from paperglean.profile import Profile
from paperglean.screen.llm import ScreeningError, screen_paper
from paperglean.select import quota_queues, select_candidates, slot_key
from paperglean.sources import registry
from paperglean.sources.ingest import PluginFailure, collect_feed
from paperglean.papers.openreview_auth import OpenReviewAuthError, cached_token
from paperglean.papers.errors import SourceError
from paperglean.papers.fulltext import http_client
from paperglean.papers.resolve import resolve as resolve_seed
from paperglean.store.db import Database

_COUNTERS = ("candidates", "extracted", "extract_failed", "screened", "screen_failed",
             "rejected_negative", "rejected_low_quality", "cards", "permanent_extract_failed")
_log = logging.getLogger(__name__)
# Stop a run after this many consecutive provider outages rather than burning through the queue.
MAX_TRANSIENT_FAILURES = 3


def _record_screening(db: Database, candidate: Candidate, screen: Screening, tau_q: int) -> None:
    decision = decide(candidate, screen, tau_q)
    scores = candidate.topic_scores
    best_topic = max(sorted(scores), key=scores.__getitem__) if scores else None
    db.conn.execute(
        """
        INSERT INTO screenings (
            paper_id, run_date, path, queue, queue_topic, queue_pos, gate_score, gate_topic_id,
            llm_model, profile_hash, output_json, quality, score_capped, topic_id,
            suggested_topic, passed, reject_reason, tokens_in, tokens_cached, tokens_out, selection_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            candidate.paper_id, candidate.run_date.isoformat(), candidate.path, candidate.queue,
            candidate.queue_topic, candidate.queue_pos, candidate.gate_score, best_topic, screen.llm_model,
            screen.profile_hash, json.dumps(screen.output, ensure_ascii=False), decision.quality,
            decision.score_capped, decision.topic_id, decision.suggested_topic,
            decision.passed, decision.reject_reason, screen.tokens_in, screen.tokens_cached,
            screen.tokens_out, json.dumps(candidate.selection, ensure_ascii=False) if candidate.selection else None,
        ),
    )
    if decision.reject_reason:
        db.set_status(candidate.paper_id, Status.REJECTED, decision.reject_reason)


def _count_usage(stats: dict, outcome: Screening | ScreeningError) -> None:
    if outcome.calls and not stats["llm"]["calls"]:
        first_usage = outcome.first_usage
        if first_usage is None:
            first_usage = outcome.tokens_in, outcome.tokens_cached, outcome.tokens_out
        stats["llm_first_call"] = dict(zip(("tokens_in", "tokens_cached", "tokens_out"), first_usage, strict=True))
    for key in ("calls", "tokens_in", "tokens_cached", "tokens_out"):
        stats["llm"][key] += getattr(outcome, key)


def _refresh_screening_counts(db: Database, stats: dict) -> None:
    rows = db.conn.execute(
        """
        SELECT queue, queue_topic, COUNT(*) AS screened, SUM(passed) AS cards,
               SUM(reject_reason IS 'negative') AS rejected_negative,
               SUM(reject_reason IS 'low_quality') AS rejected_low_quality
        FROM screenings WHERE run_date = ? GROUP BY queue, queue_topic
        """, (stats["run_date"],),
    )
    for row in rows:
        slot = slot_key(row["queue"], row["queue_topic"])
        if slot in stats["queues"]:
            stats["queues"][slot].update({
                key: row[key] for key in ("screened", "cards", "rejected_negative", "rejected_low_quality")
            })


def _update_map(db: Database, settings: Settings, run_date: date) -> dict:
    """Keep the research map current; Explore falls back to its newest-first order without one."""
    try:
        return ensure_map(db, settings, run_date)
    except (ValueError, MemoryError) as exc:
        _log.warning("Research map update failed: %s", exc)
        return {"status": "failed", "error": str(exc)}


def _collect_feeds(
    db: Database, settings: Settings, profile: Profile, run_date: date, stats: dict, checkpoint: Callable[[], None],
) -> None:
    """Collect every enabled feed; a feed that fails records its error and the others still run."""
    for feed_id in settings.feeds:
        spec = registry.get(feed_id)
        try:
            collect_feed(db, settings, profile, spec, run_date, stats[feed_id])
        except (SourceError, PluginFailure) as exc:
            stats[feed_id]["error"] = str(exc)
            _log.warning("%s collection failed: %s", spec.name, exc)
        checkpoint()


def _run(
    db: Database, settings: Settings, profile: Profile, client: EmbeddingClient,
    run_date: date, *, force: bool, extra: bool, gate_dir: Path,
    seed_resolver: Callable[[str], SourceRecord | None],
) -> dict | None:
    day = run_date.isoformat()
    prior_runs = db.conn.execute(
        """
        SELECT id, job, status, stats_json FROM runs WHERE job IN ('daily', 'extra')
        AND json_extract(stats_json, '$.run_date') = ? ORDER BY id
        """, (day,),
    ).fetchall()
    has_daily_success = any(row["job"] == "daily" and row["status"] == "succeeded" for row in prior_runs)
    if not force and not extra and has_daily_success:
        return None
    # An extra round only makes sense after today's daily run; before that it is the daily run.
    extra = extra and has_daily_success
    settings.require_llm_model()
    prior_queues = json.loads(prior_runs[-1]["stats_json"])["queues"] if prior_runs else {}
    stats = {
        "run_date": day,
        "feeds": {feed_id: {} for feed_id in settings.feeds},
        "embedded": 0,
        "embedding_cache_hits": 0,
        "embedding_retries": 0,
        "queues": {},
        "discovery": {},
        "llm": {"calls": 0, "tokens_in": 0, "tokens_cached": 0, "tokens_out": 0},
    }
    for _, _, queue, quotas in quota_queues(profile):
        for topic, quota in quotas.items():
            slot = slot_key(queue, topic)
            counters = {key: 0 for key in _COUNTERS}
            if slot in prior_queues:
                for key in ("permanent_extract_failed", "screen_failed"):
                    counters[key] = prior_queues[slot][key]
            counters["extract_failed"] = counters["permanent_extract_failed"]
            stats["queues"][slot] = {**counters, "quota": quota}

    def checkpoint() -> None:
        db.conn.execute("UPDATE runs SET stats_json = ? WHERE id = ?", (json.dumps(stats), run_id))

    if not extra:
        for row in prior_runs:
            if row["job"] == "daily" and row["status"] == "running":
                db.finish_run(row["id"], stats=json.loads(row["stats_json"]), error="Interrupted daily run")
    run_id = db.start_run("extra" if extra else "daily")
    try:
        checkpoint()
        if shared_paths().openreview_token.is_file():
            with suppress(OpenReviewAuthError):
                cached_token()
        _collect_feeds(db, settings, profile, run_date, stats["feeds"], checkpoint)
        seeds = resolve_profile_seeds(db, profile, seed_resolver)
        stats["embedded"], stats["embedding_cache_hits"] = embed_pending(db, settings, client)
        stats["embedding_retries"] = getattr(client, "retry_count", 0)
        models = train_gate(db, settings, profile, client, seed_resolver, gate_dir, prepared=seeds)
        scores = score_pool(db, settings, models, run_date)
        stats["discovery"]["map"] = _update_map(db, settings, run_date)
        checkpoint()
        _refresh_screening_counts(db, stats)
        remaining = {}
        targets = {}
        for slot, entry in stats["queues"].items():
            if extra:
                targets[slot] = entry["cards"] + entry["quota"]
                remaining[slot] = entry["quota"] * settings.try_factor
            else:
                targets[slot] = entry["quota"]
                used = entry["screened"] + entry["screen_failed"] + entry["extract_failed"]
                remaining[slot] = max(0, entry["quota"] * settings.try_factor - used)
                if entry["cards"] >= targets[slot]:
                    remaining[slot] = 0
        candidates = select_candidates(db, settings, profile, scores, run_date, remaining=remaining)
        # Candidates are spares in screening order: fetch full text only while a slot still needs cards.
        outages = 0
        with http_client(settings) as http:
            for candidate in candidates:
                slot = slot_key(candidate.queue, candidate.queue_topic)
                entry = stats["queues"][slot]
                if entry["cards"] >= targets[slot]:
                    continue
                entry["candidates"] += 1
                extraction = extract_paper(db, http, settings, candidate.paper_id)
                paper = db.get_paper(candidate.paper_id)
                if extraction is None:
                    entry["extract_failed"] += 1
                    if paper is not None and paper.status == Status.EXTRACT_FAILED:
                        entry["permanent_extract_failed"] += 1
                    checkpoint()
                    continue
                entry["extracted"] += 1
                try:
                    screening = screen_paper(paper, extraction, profile, settings)
                except ScreeningError as exc:
                    _count_usage(stats, exc)
                    if exc.transient:
                        # Leave the paper eligible; a provider outage is not a verdict on it.
                        outages += 1
                        stats["llm_unavailable"] = stats.get("llm_unavailable", 0) + 1
                        checkpoint()
                        if outages >= MAX_TRANSIENT_FAILURES:
                            raise RuntimeError(
                                f"The LLM provider failed {outages} times in a row ({exc}); stopped so a later "
                                "run can retry. Run `paperglean check` to test the endpoint."
                            ) from None
                        continue
                    outages = 0
                    entry["screen_failed"] += 1
                    with db.transaction():
                        db.set_status(paper.id, Status.SCREEN_FAILED, str(exc))
                        checkpoint()
                    continue
                outages = 0
                with db.transaction():
                    _count_usage(stats, screening)
                    _record_screening(db, candidate, screening, profile.tau_q)
                    _refresh_screening_counts(db, stats)
                    checkpoint()
        clusters = set(card_cluster_ids(db, run_date))
        clusters.update(state.id for state, _ in emerging(cluster_states(db, profile)))
        labels = label_clusters(db, settings, profile, clusters)
        stats["discovery"]["labels"] = {key: labels[key] for key in ("labeled", "failed")}
        for key in ("calls", "tokens_in", "tokens_cached", "tokens_out"):
            stats["llm"][key] += labels[key]
        with db.transaction():
            assign_card_numbers(db, run_date)
            db.finish_run(run_id, stats=stats)
    except BaseException as exc:
        db.finish_run(run_id, stats=stats, error=str(exc) or type(exc).__name__)
        raise
    return stats


def run_daily(
    db: Database, settings: Settings, profile: Profile, client: EmbeddingClient,
    run_date: date, *, force: bool = False, extra: bool = False, gate_dir: Path | None = None,
    seed_resolver: Callable[[str], SourceRecord | None] | None = None,
) -> dict | None:
    if seed_resolver is None:
        seed_resolver = partial(
            resolve_seed,
            s2_api_key=settings.env.get("S2_API_KEY"), ncbi_api_key=settings.env.get("NCBI_API_KEY"), seed=True,
        )
    gate_dir = user_paths().gate_dir if gate_dir is None else gate_dir
    gate_dir.parent.mkdir(parents=True, exist_ok=True)
    with (gate_dir.parent / ".daily.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A daily run is already active") from None
        return _run(db, settings, profile, client, run_date, force=force, extra=extra,
                    gate_dir=gate_dir, seed_resolver=seed_resolver)
