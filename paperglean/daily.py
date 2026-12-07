"""Run the feed-to-card pipeline as named stages and checkpoint its progress.

`_run` lists the stages in order. Each takes the `DailyRun` (database, settings, profile, run date and the
statistics it records) plus the inputs earlier stages returned. docs/development/pipeline.md describes
what each stage reads and writes and where progress is checkpointed.
"""

import fcntl
import json
import logging
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import date, timedelta
from functools import partial
from pathlib import Path
from typing import Any

from paperglean.cards import assign_card_numbers
from paperglean.config import Settings
from paperglean.decide import InsightRule, decide
from paperglean.discovery import card_cluster_ids, ensure_map, label_clusters
from paperglean.embed.base import EmbeddingClient
from paperglean.embed.service import embed_pending
from paperglean.extract.sections import extract_paper
from paperglean.facets import TopicFacets, coverage, update_facets
from paperglean.insights import TopicInsights, update_insights
from paperglean.pipeline.insights import insights_to_send
from paperglean.gate import GateModels, resolve_profile_seeds, score_pool, train_gate
from paperglean.models import Candidate, Paper, PoolScore, Screening, SourceRecord, Status
from paperglean.paths import shared_paths, user_paths
from paperglean.pipeline.queues import QueuePlan, carried_queues, open_queues, plan_queues
from paperglean.pipeline.state import RunStats
from paperglean.profile import Profile
from paperglean.screen.llm import ScreeningError, screen_paper
from paperglean.select import RoundQuota, select_candidates, slot_key
from paperglean.sources import registry
from paperglean.sources.ingest import PluginFailure, collect_feed
from paperglean.papers.openreview_auth import OpenReviewAuthError, cached_token
from paperglean.papers.errors import SourceError
from paperglean.papers.fulltext import http_client
from paperglean.papers.resolve import resolve as resolve_seed
from paperglean.store.db import Database

_log = logging.getLogger(__name__)
# The error recorded on a run whose process died, by job.
_INTERRUPTED = {"daily": "Interrupted daily run", "extra": "Interrupted extra round"}
FILLED_NOTICE = (
    "Today's quotas are already filled, so this forced run screens nothing new; "
    "run `paperglean daily --extra` to add another round."
)
# Stop a run after this many consecutive provider outages rather than burning through the queue.
MAX_TRANSIENT_FAILURES = 3
# The profile's seed papers per topic and ref, as `resolve_profile_seeds` returns them.
PreparedSeeds = dict[str, dict[str, Paper | None]]


def _record_screening(
    db: Database, candidate: Candidate, screen: Screening, tau_q: int, insights: InsightRule | None = None,
) -> None:
    decision = decide(candidate, screen, tau_q, insights)
    scores = candidate.topic_scores
    best_topic = max(sorted(scores), key=scores.__getitem__) if scores else None
    db.insert_screening(
        paper_id=candidate.paper_id, run_date=candidate.run_date, path=candidate.path, queue=candidate.queue,
        queue_topic=candidate.queue_topic, queue_pos=candidate.queue_pos, gate_score=candidate.gate_score,
        gate_topic_id=best_topic, llm_model=screen.llm_model, profile_hash=screen.profile_hash,
        output=screen.output, quality=decision.quality, score_capped=decision.score_capped,
        topic_id=decision.topic_id, suggested_topic=decision.suggested_topic, passed=decision.passed,
        reject_reason=decision.reject_reason, tokens_in=screen.tokens_in, tokens_cached=screen.tokens_cached,
        tokens_out=screen.tokens_out, selection=candidate.selection, insight_id=decision.insight_id,
        insight_relation=decision.insight_relation, insight_withheld=decision.insight_withheld,
    )
    if decision.reject_reason:
        db.set_status(candidate.paper_id, Status.REJECTED, decision.reject_reason)


def _refresh_screening_counts(db: Database, stats: RunStats) -> None:
    rows = db.screening_counts(date.fromisoformat(stats.run_date))
    stats.refresh_screening_counts((slot_key(row["queue"], row["queue_topic"]), row) for row in rows)


@dataclass
class DailyRun:
    """A daily run or extra round in progress: its inputs, its `runs` row and the statistics it records."""

    db: Database
    settings: Settings
    profile: Profile
    run_date: date
    extra: bool
    stats: RunStats
    run_id: int
    force: bool = False
    # An extra round's one queue (`daily --extra --quota`), filled instead of the profile's quotas.
    quota: RoundQuota | None = None

    def checkpoint(self) -> None:
        """Store the statistics so far, so the run's row keeps what was done if the process dies."""
        stats_json = json.dumps(self.stats.to_json())
        self.db.set_run_stats(self.run_id, stats_json)


def _carried_queues(row: dict[str, Any]) -> Mapping[str, Mapping[str, Any]]:
    """The queue counters an earlier run of the day stored, or none when they are missing or malformed."""
    queues = carried_queues(json.loads(row["stats_json"]))
    if queues is None:
        _log.warning("Run %d stored no usable queue counters; nothing carries over from it", row["id"])
        return {}
    return queues


# The stages, in the order `_run` calls them.

def open_run(
    db: Database, settings: Settings, profile: Profile, run_date: date, *, force: bool, extra: bool,
    quota: RoundQuota | None = None,
) -> DailyRun | None:
    """Start today's daily run or extra round, or return None when today's daily run already succeeded.

    An extra round before today's daily run succeeded runs as the daily run; an extra round with a `quota`
    refuses to, since it fills only one queue. Every run closes the daily and extra runs left running by a
    process that died, and carries failure counts over from the day's previous run.
    """
    day = run_date.isoformat()
    prior_runs = db.runs_of_day(run_date)
    has_daily_success = any(row["job"] == "daily" and row["status"] == "succeeded" for row in prior_runs)
    if quota is not None and not (extra and has_daily_success):
        raise RuntimeError(
            f"--quota adds an extra round after today's daily run, which has not succeeded for {day}; "
            "run `paperglean daily` first"
        )
    if not force and not extra and has_daily_success:
        return None
    # An extra round only makes sense after today's daily run; before that it is the daily run.
    extra = extra and has_daily_success
    settings.require_llm_model()
    prior_queues = _carried_queues(prior_runs[-1]) if prior_runs else {}
    stats = RunStats.start(day, settings.feeds, open_queues(profile, prior_queues, quota))
    # The run lock is held, so any other running daily or extra row belongs to a process that died.
    for row in db.running_daily_runs():
        db.close_interrupted_run(row["id"], _INTERRUPTED[row["job"]])
    run_id = db.start_run("extra" if extra else "daily")
    return DailyRun(db, settings, profile, run_date, extra, stats, run_id, force=force and not extra, quota=quota)


def collect_feeds(run: DailyRun) -> None:
    """Collect every enabled feed into the pool; a feed that fails records its error and the others still run."""
    if shared_paths().openreview_token.is_file():
        # Keep a cached OpenReview login alive by refreshing it when due; a failed refresh does not stop the run.
        with suppress(OpenReviewAuthError):
            cached_token()
    for feed_id in run.settings.feeds:
        spec = registry.get(feed_id)
        try:
            collect_feed(run.db, run.settings, run.profile, spec, run.run_date, run.stats.feeds[feed_id])
        except (SourceError, PluginFailure) as exc:
            run.stats.feeds[feed_id]["error"] = str(exc)
            _log.warning("%s collection failed: %s", spec.name, exc)
        run.checkpoint()


def resolve_seeds(run: DailyRun, seed_resolver: Callable[[str], SourceRecord | None]) -> PreparedSeeds:
    """Look up the profile's seed papers and add them to the pool."""
    return resolve_profile_seeds(run.db, run.profile, seed_resolver)


def embed_new_papers(run: DailyRun, client: EmbeddingClient) -> None:
    """Embed every paper that has no embedding yet, reusing the shared embedding cache."""
    run.stats.embedded, run.stats.embedding_cache_hits = embed_pending(run.db, run.settings, client)
    run.stats.embedding_retries = getattr(client, "retry_count", 0)


def train_gates(
    run: DailyRun, client: EmbeddingClient, seed_resolver: Callable[[str], SourceRecord | None],
    gate_dir: Path, seeds: PreparedSeeds,
) -> GateModels | None:
    """Train each topic's interest gate from its seeds and feedback, and write its report to `gate_dir`."""
    return train_gate(run.db, run.settings, run.profile, client, seed_resolver, gate_dir, prepared=seeds)


def score_papers(run: DailyRun, models: GateModels | None) -> list[PoolScore]:
    """Score the eligible pool with the trained gates."""
    return score_pool(run.db, run.settings, models, run.run_date)


def update_research_map(run: DailyRun) -> None:
    """Keep the research map current; Explore falls back to its newest-first order without one."""
    try:
        run.stats.research_map = ensure_map(run.db, run.settings, run.run_date)
    except (ValueError, MemoryError) as exc:
        _log.warning("Research map update failed: %s", exc)
        run.stats.research_map = {"status": "failed", "error": str(exc)}
    # One checkpoint covers seeds, embeddings, gates, scores and the map.
    run.checkpoint()


def update_topic_facets(run: DailyRun, models: GateModels | None) -> dict[str, TopicFacets]:
    """Rebuild each topic's facets when the research map was rebuilt or they are stale, and load them.

    A failure is logged and recorded, and the Interest queues fall back to their score order.
    """
    rebuild = (run.stats.research_map or {}).get("status") == "rebuilt"
    try:
        facets, stats = update_facets(run.db, run.settings, run.profile, models, run.run_date, rebuild=rebuild)
    except (ValueError, MemoryError) as exc:
        _log.warning("Topic facet update failed: %s", exc)
        run.stats.facets = {"error": str(exc)}
        facets = {}
    else:
        run.stats.facets = stats
    run.checkpoint()
    return facets


def update_topic_insights(run: DailyRun, facets: dict[str, TopicFacets]) -> dict[str, TopicInsights]:
    """Grow each topic's list of known insights from newly read cards, consolidate it when due, and weigh its facets
    by saturation and rest (`paperglean/insights.py`).

    A failure is logged and recorded, and screening runs without insight labels.
    """
    rebuild = (run.stats.research_map or {}).get("status") == "rebuilt"
    try:
        insights, stats, usage = update_insights(
            run.db, run.settings, run.profile, facets, run.run_date, rebuild=rebuild,
        )
    except (ValueError, MemoryError) as exc:
        _log.warning("Insight update failed: %s", exc)
        run.stats.insights = {"error": str(exc)}
        return {}
    run.stats.insights = stats
    run.stats.llm.add(usage)
    run.checkpoint()
    return insights


def plan_round(run: DailyRun) -> QueuePlan:
    """Count today's screenings per slot, then set each slot's card target and try budget.

    A forced daily run whose slots all have their cards already screens nothing new, so it says so once and
    points to an extra round. In the CLI the warning shows on stderr and leaves stdout and the statistics alone.
    """
    _refresh_screening_counts(run.db, run.stats)
    plan = plan_queues(run.stats.queues, run.settings.try_factor, extra=run.extra)
    queues = run.stats.queues
    if run.force and queues and all(plan.done(slot, entry) for slot, entry in queues.items()):
        _log.warning(FILLED_NOTICE)
    return plan


def pick_candidates(
    run: DailyRun, scores: list[PoolScore], plan: QueuePlan, *, models: GateModels | None = None,
    facets: dict[str, TopicFacets] | None = None, insights: dict[str, TopicInsights] | None = None,
) -> list[Candidate]:
    """Fill each slot's queue with up to its try budget of candidates, in screening order.

    Records how many of each topic's candidates came from each facet (`facets.<topic>.picks`), and marks the
    Interest slots whose venue ran out of papers that belong to their topic (`queues.<slot>.out_of_members`); the
    candidates such a slot got are screened as usual. A forced run whose open slots all ran out logs
    `FILLED_NOTICE`, as `plan_round` does when they are all done.
    """
    exhausted: set[str] = set()
    candidates = select_candidates(
        run.db, run.settings, run.profile, scores, run.run_date, remaining=plan.remaining, only=run.quota,
        models=models, facets=facets, exhausted=exhausted,
        facet_factors={topic_id: item.factors for topic_id, item in (insights or {}).items() if item.factors},
    )
    # Each run that selects for a slot finds out again whether its venue still holds papers of the topic.
    picked = {slot_key(candidate.queue, candidate.queue_topic) for candidate in candidates}
    for slot, entry in run.stats.queues.items():
        if plan.remaining.get(slot, 0) > 0:
            entry.out_of_members = slot in exhausted
    if run.force and run.stats.queues and not all(
        plan.done(slot, entry) for slot, entry in run.stats.queues.items()
    ) and all(plan.done(slot, entry) or (slot in exhausted and slot not in picked)
              for slot, entry in run.stats.queues.items()):
        # Every open slot's venue has no paper of its topic left: this forced run screens nothing new either.
        _log.warning(FILLED_NOTICE)
    for topic_id in facets or {}:
        picks: dict[str, int] = {}
        for candidate in candidates:
            facet = candidate.selection.get("facet")
            if candidate.queue_topic == topic_id and facet is not None and facet["member"]:
                picks[str(facet["id"])] = picks.get(str(facet["id"]), 0) + 1
        run.stats.facets[topic_id]["picks"] = dict(sorted(picks.items(), key=lambda item: int(item[0])))
    return candidates


def _insight_rule(
    run: DailyRun, candidate: Candidate, insights: dict[str, TopicInsights] | None,
) -> InsightRule | None:
    """What an Interest candidate is labelled against: its topic's known insights, its facet's first, up to
    `insights.max_sent`; None for Explore candidates and topics with no known insights, screened as before."""
    topic = (insights or {}).get(candidate.queue_topic) if candidate.path == "interest" else None
    if topic is None or not topic.known:
        return None
    facet = (candidate.selection or {}).get("facet") or {}
    since = run.run_date - timedelta(days=run.settings.insights.window_days - 1)
    return InsightRule(
        sent=insights_to_send(topic.known, facet.get("id"), run.settings.insights.max_sent),
        variants=lambda insight_id: run.db.count_insight_variants(insight_id, since=since),
        limit=run.settings.insights.variant_limit,
    )


def screen_candidates(
    run: DailyRun, candidates: list[Candidate], plan: QueuePlan, insights: dict[str, TopicInsights] | None = None,
) -> None:
    """Extract and screen candidates in order, skipping those whose slot is done (`QueuePlan.done`).

    Candidates are spares, so full text is fetched only while a slot still needs cards. Every outcome is
    checkpointed. A provider outage leaves the paper eligible; after `MAX_TRANSIENT_FAILURES` outages in a
    row the run stops so a later run can retry.
    """
    db, stats = run.db, run.stats
    outages = 0
    with http_client(run.settings) as http:
        for candidate in candidates:
            slot = slot_key(candidate.queue, candidate.queue_topic)
            entry = stats.queues[slot]
            if plan.done(slot, entry):
                continue
            entry.candidates += 1
            extraction = extract_paper(db, http, run.settings, candidate.paper_id)
            paper = db.get_paper(candidate.paper_id)
            if extraction is None:
                entry.extract_failed += 1
                if paper is not None and paper.status == Status.EXTRACT_FAILED:
                    entry.permanent_extract_failed += 1
                run.checkpoint()
                continue
            entry.extracted += 1
            try:
                rule = _insight_rule(run, candidate, insights)
                if rule is None:
                    screening = screen_paper(paper, extraction, run.profile, run.settings)
                else:
                    screening = screen_paper(
                        paper, extraction, run.profile, run.settings, insights=rule.sent,
                        insight_topic=insights[candidate.queue_topic].name,
                    )
            except ScreeningError as exc:
                stats.count_usage(exc)
                if exc.transient:
                    # Leave the paper eligible; a provider outage is not a verdict on it.
                    outages += 1
                    stats.count_outage()
                    run.checkpoint()
                    if outages >= MAX_TRANSIENT_FAILURES:
                        raise RuntimeError(
                            f"The LLM provider failed {outages} times in a row ({exc}); stopped so a later "
                            "run can retry. Run `paperglean check` to test the endpoint."
                        ) from None
                    continue
                outages = 0
                entry.screen_failed += 1
                with db.transaction():
                    db.set_status(paper.id, Status.SCREEN_FAILED, str(exc))
                    run.checkpoint()
                continue
            outages = 0
            with db.transaction():
                stats.count_usage(screening)
                _record_screening(db, candidate, screening, run.profile.tau_q, rule)
                _refresh_screening_counts(db, stats)
                run.checkpoint()


def label_new_clusters(run: DailyRun) -> None:
    """Name the research-map clusters behind today's cards that have no label yet."""
    labels = label_clusters(run.db, run.settings, card_cluster_ids(run.db, run.run_date))
    run.stats.cluster_labels = {key: labels[key] for key in ("labeled", "failed")}
    run.stats.llm.add(labels)


def publish_cards(run: DailyRun, facets: dict[str, TopicFacets] | None = None) -> None:
    """Measure how each topic's recent cards spread over its facets, then number today's new cards and close the
    run as succeeded, in one transaction."""
    for topic_id, topic_facets in (facets or {}).items():
        run.stats.facets[topic_id]["recent"] = coverage(run.db, run.settings, topic_facets)
    with run.db.transaction():
        assign_card_numbers(run.db, run.run_date)
        run.db.finish_run(run.run_id, stats=run.stats.to_json())


def _run(
    db: Database, settings: Settings, profile: Profile, client: EmbeddingClient,
    run_date: date, *, force: bool, extra: bool, gate_dir: Path,
    seed_resolver: Callable[[str], SourceRecord | None], quota: RoundQuota | None = None,
) -> dict | None:
    run = open_run(db, settings, profile, run_date, force=force, extra=extra, quota=quota)
    if run is None:
        return None
    try:
        run.checkpoint()
        collect_feeds(run)
        seeds = resolve_seeds(run, seed_resolver)
        embed_new_papers(run, client)
        models = train_gates(run, client, seed_resolver, gate_dir, seeds)
        scores = score_papers(run, models)
        update_research_map(run)
        facets = update_topic_facets(run, models)
        insights = update_topic_insights(run, facets)
        plan = plan_round(run)
        candidates = pick_candidates(run, scores, plan, models=models, facets=facets, insights=insights)
        screen_candidates(run, candidates, plan, insights)
        label_new_clusters(run)
        publish_cards(run, facets)
    except BaseException as exc:
        db.finish_run(run.run_id, stats=run.stats.to_json(), error=str(exc) or type(exc).__name__)
        raise
    return run.stats.to_json()


def run_daily(
    db: Database, settings: Settings, profile: Profile, client: EmbeddingClient,
    run_date: date, *, force: bool = False, extra: bool = False, gate_dir: Path | None = None,
    seed_resolver: Callable[[str], SourceRecord | None] | None = None, quota: RoundQuota | None = None,
) -> dict | None:
    """Run today's daily pass, or an extra round with `extra`; `quota` limits an extra round to one queue."""
    if seed_resolver is None:
        seed_resolver = partial(
            resolve_seed,
            s2_api_key=settings.env.get("S2_API_KEY"), openalex_api_key=settings.env.get("OPENALEX_API_KEY"),
            seed=True,
        )
    gate_dir = user_paths().gate_dir if gate_dir is None else gate_dir
    gate_dir.parent.mkdir(parents=True, exist_ok=True)
    with (gate_dir.parent / ".daily.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A daily run is already active") from None
        return _run(db, settings, profile, client, run_date, force=force, extra=extra,
                    gate_dir=gate_dir, seed_resolver=seed_resolver, quota=quota)
