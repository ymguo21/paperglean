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
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import partial
from pathlib import Path
from random import Random
from typing import Any

import numpy as np

from paperglean.attributes import Attributes, RunContext, load_attributes
from paperglean.cards import assign_card_numbers
from paperglean.config import Settings
from paperglean.decide import decide
from paperglean.discovery import card_cluster_ids, ensure_map, label_clusters
from paperglean.embed.base import EmbeddingClient
from paperglean.embed.service import embed_pending
from paperglean.extract.sections import extract_paper
from paperglean.membership import (
    MembershipModels, group_members, membership_probabilities, profile_seed_ids, resolve_profile_seeds, topic_seed_ids,
    train_membership,
)
from paperglean.models import Candidate, Decision, Paper, Path as QueuePath, Screening, SourceRecord, Status
from paperglean.paths import shared_paths, user_paths
from paperglean.pipeline.coverage import (
    Coverage, Pick, VenueFacts, best, centred, draw_tier, interest_tiers, pre_qualities,
)
from paperglean.pipeline.queues import QueuePlan, carried_queues, open_queues, plan_queues
from paperglean.pipeline.state import RunStats, TopicStats
from paperglean.profile import Profile
from paperglean.read import Members, age_out_feed_papers, interest_quotas, placed_topics, unread_members
from paperglean.quality import Calibration, QualitySettings, compose, load_calibration, quality_settings
from paperglean.screen.llm import ScreeningError, screen_paper
from paperglean.select import RoundQuota, select_candidates, slot_key
from paperglean.sources import registry
from paperglean.sources.ingest import PluginFailure, collect_feed
from paperglean.papers.openreview_auth import OpenReviewAuthError, cached_token
from paperglean.papers.errors import SourceError
from paperglean.papers.fulltext import http_client
from paperglean.papers.resolve import resolve as resolve_seed
from paperglean.store.db import Database
from paperglean.venues import venue_id_for
from paperglean.why import Evidence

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
# Why an Interest slot stayed short of its target.
NO_UNREAD = "no_unread"  # the topic had no unread Member at the slot's venue
RAN_OUT = "ran_out"  # the loop screened every unread Member at the venue and the slot still needs more
TRIES_SPENT = "tries_spent"  # the slot used its try budget (`quota * try_factor` per round)
DIVERSITY_RETIRED = "Diversity labels are retired: the Interest loop picks by coverage"
# A failed screening's reject reason, as `TopicStats.excluded` counts it.
_EXCLUDED = {"low_quality": "below_floor", "negative": "negative"}


def _record_screening(
    db: Database, candidate: Candidate, screen: Screening, tau_q: float, quality: QualitySettings,
    calibration: Calibration,
) -> Decision:
    """Store a screening with its composed Quality and return the decision; the floor applies to the calibrated
    Quality."""
    composition = compose(screen.output, quality)
    decision = decide(candidate, screen, tau_q, calibration.apply(composition.value))
    scores = candidate.topic_scores
    best_topic = max(sorted(scores), key=scores.__getitem__) if scores else None
    db.insert_screening(
        paper_id=candidate.paper_id, run_date=candidate.run_date, path=candidate.path, queue=candidate.queue,
        queue_topic=candidate.queue_topic, queue_pos=candidate.queue_pos, gate_score=candidate.gate_score,
        gate_topic_id=best_topic, llm_model=screen.llm_model, profile_hash=screen.profile_hash,
        output=screen.output, quality=composition.value, score_capped=composition.capped,
        topic_id=decision.topic_id, suggested_topic=decision.suggested_topic, passed=decision.passed,
        reject_reason=decision.reject_reason, tokens_in=screen.tokens_in, tokens_cached=screen.tokens_cached,
        tokens_out=screen.tokens_out, selection=candidate.selection,
    )
    if decision.reject_reason:
        db.set_status(candidate.paper_id, Status.REJECTED, decision.reject_reason)
    return decision


def _refresh_screening_counts(db: Database, stats: RunStats) -> None:
    """Every slot counts the day's screenings of its queue, by every run of the day."""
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
    # Every paper some topic's Membership Model accepts, with each accepting topic's probability (`find_members`).
    accepted: dict[int, dict[str, float]] = field(default_factory=dict)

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


def train_membership_models(
    run: DailyRun, client: EmbeddingClient, seed_resolver: Callable[[str], SourceRecord | None],
    gate_dir: Path, seeds: PreparedSeeds,
) -> MembershipModels | None:
    """Train each topic's Membership Model from its Seeds, and write its report to `gate_dir`."""
    return train_membership(run.db, run.settings, run.profile, client, seed_resolver, gate_dir, prepared=seeds)


def find_members(run: DailyRun, models: MembershipModels | None) -> Members:
    """Each active topic's Members, and the papers each topic's model accepts (`run.accepted`).

    A paper several models accept belongs to the topic its Interest screening placed it under, when that topic
    accepts it and has a quota at its venue (`placed_topics`), otherwise to the highest probability.
    """
    if not run.profile.paths["interest"] or models is None or not models.topics:
        found: Members = {}
    else:
        run.accepted = membership_probabilities(run.db, run.settings, models)
        found = group_members(run.accepted, models.topics, placed_topics(run.db, run.profile))
    run.stats.topics = {
        topic.id: TopicStats(members=len(found.get(topic.id, {}))) for topic in run.profile.active_topics
    } if run.profile.paths["interest"] else {}
    return found

def update_research_map(run: DailyRun) -> None:
    """Keep the research map current; Explore falls back to its newest-first order without one."""
    try:
        run.stats.research_map = ensure_map(run.db, run.settings, run.run_date)
    except (ValueError, MemoryError) as exc:
        _log.warning("Research map update failed: %s", exc)
        run.stats.research_map = {"status": "failed", "error": str(exc)}
    # One checkpoint covers seeds, embeddings, Membership Models, Members and the map.
    run.checkpoint()


def update_attributes(run: DailyRun, attributes: Attributes) -> RunContext:
    """Run each attribute's work for the day (`Attribute.update`) before the Interest loop: Quality refits its
    calibration, which the loop's quality floor applies, and Interest retrains the model its tiers rank by."""
    ctx = RunContext(db=run.db, settings=run.settings, profile=run.profile, run_date=run.run_date)
    if not run.profile.paths["interest"]:
        return ctx
    # Diversity labels are gone; their entry stays, as a skipped module with no calls, so stored statistics keep their
    # shape.
    run.stats.attributes = {"diversity": {
        "skipped": DIVERSITY_RETIRED, "llm": {"calls": 0, "tokens_in": 0, "tokens_cached": 0, "tokens_out": 0},
    }}
    for attribute in attributes:
        result = attribute.update(ctx)
        if usage := result.get("llm"):
            run.stats.llm.add(usage)
        run.stats.attributes[attribute.name] = result
    run.checkpoint()
    return ctx


@dataclass
class _InterestSlot:
    """An Interest slot in the loop: its unread Members, their tiers and the tries it has left this round."""

    key: str
    topic_id: str
    venue: str
    pool: list[int]
    interest: dict[int, float]
    tiers: dict[int, str]
    rng: Random
    tries: int
    unread: int
    position: int = 0


@dataclass
class _TopicCoverage:
    """A topic's coverage (`paperglean/pipeline/coverage.py`) and the centred rows of its Members and cards."""

    coverage: Coverage
    rows: dict[int, np.ndarray]


def _topic_coverage(
    run: DailyRun, topic_id: str, members: Mapping[int, float], seeds: frozenset[int],
) -> _TopicCoverage:
    """Centre the topic's Members (anchored by its Seeds too) and its covering cards, and cover the Members by the
    cards of the last `select.window_days` days."""
    config = run.settings.select
    after = run.run_date - timedelta(days=config.window_days) if config.window_days else None
    covering = run.db.covering_cards(topic_id, after=after, until=run.run_date)
    vectors = run.db.embedding_vectors_for(
        {*members, *seeds, *covering}, run.settings.embedding.space, run.settings.embedding.dimensions,
    )
    member_ids = sorted(paper_id for paper_id in members if paper_id in vectors)
    anchor_ids = member_ids + sorted(paper_id for paper_id in seeds if paper_id in vectors)
    ids = sorted({*member_ids, *(paper_id for paper_id in covering if paper_id in vectors)})
    dimensions = run.settings.embedding.dimensions
    anchor = np.stack([vectors[paper_id] for paper_id in anchor_ids]) if anchor_ids else np.zeros((0, dimensions))
    matrix = centred(np.stack([vectors[paper_id] for paper_id in ids]), anchor) if ids else np.zeros((0, dimensions))
    rows = dict(zip(ids, matrix, strict=True))
    coverage = Coverage(
        np.stack([rows[paper_id] for paper_id in member_ids]) if member_ids else np.zeros((0, dimensions)),
        np.array([members[paper_id] for paper_id in member_ids]), config.tau,
    )
    for paper_id in covering:
        if paper_id in rows:
            coverage.add(paper_id, rows[paper_id])
    return _TopicCoverage(coverage, rows)


def _pre_qualities(db: Database, wanted: set[int]) -> dict[int, float]:
    pool = [
        VenueFacts(
            paper_id=row["id"], venue=venue_id_for(row["bucket"], row["venue"]), year=row["venue_year"],
            rating=row["rating_mean"], decision=row["decision_type"], paper_date=date.fromisoformat(row["paper_date"]),
        )
        for row in db.venue_facts()
    ]
    return pre_qualities(pool, wanted)


def _coverage_record(
    slot: _InterestSlot, pick: Pick, tier: str | None, membership: float, pool: int, covered: int,
    nearest_title: str | None, neighbors: list[dict[str, Any]],
) -> dict[str, Any]:
    """What an Interest card's Screening stores about how the loop picked it (`selection_json`)."""
    return {
        "method": "coverage",
        "venue": slot.venue,
        "pool": pool,
        "topics": [{"id": slot.topic_id, "score": round(membership, 4), "rank": None}],
        "tier": tier,
        "score": round(pick.score, 4),
        "coverage_gain": round(pick.gain, 4),
        "fallback": pick.fallback,
        "pre_quality": round(pick.pre_quality, 4),
        "interest": round(slot.interest[pick.paper_id], 4),
        "membership": round(membership, 4),
        "covered": covered,
        "nearest_covered": None if pick.nearest is None else {
            "paper_id": pick.nearest, "title": nearest_title or "", "similarity": round(pick.similarity, 3),
        },
        "neighbors": neighbors,
    }


def screen_interest(run: DailyRun, attributes: Attributes, ctx: RunContext, found: Members, plan: QueuePlan) -> None:
    """Fill each Interest slot by screening its topic's unread Members one at a time, best pick first.

    The slots take turns, one pick each, in the profile's order (topics, then each topic's venues), until each is
    done (`QueuePlan.done`), has used its tries or has no unread Member left. A pick draws an Interest tier when the
    Interest model ranks papers within a topic well enough (`select.min_interest_auc`), then takes the unread Member
    of the slot (in that tier) with the highest score (`paperglean/pipeline/coverage.py`). It is extracted and
    screened as on the Explore path; a paper that passes the quality floor and the negative constraints is published
    as a card and joins the topic's covered set, shared by all of the topic's slots. A provider outage leaves the
    paper unread (it is not picked again this run); after `MAX_TRANSIENT_FAILURES` outages in a row the run stops.
    """
    if not found:
        return
    db, stats, settings, profile = run.db, run.stats, run.settings, run.profile
    age_out_feed_papers(db, settings, run.run_date, skip=set(profile_seed_ids(db, profile)) | db.screened_paper_ids())
    unread = unread_members(db, profile, found, run.run_date, only=run.quota)
    auc = attributes.interest.within_topic_auc(ctx)
    tiered = auc is not None and auc >= settings.select.min_interest_auc
    config = settings.select
    slots: list[_InterestSlot] = []
    for topic in profile.active_topics:
        entry = stats.topics[topic.id]
        entry.unread = entry.eligible = len(unread[topic.id])
        entry.tiered = tiered
        after = run.run_date - timedelta(days=config.window_days) if config.window_days else None
        entry.covered = len(db.covering_cards(topic.id, after=after, until=run.run_date))
        for venue in interest_quotas(profile, topic.id, run.quota):
            key = slot_key(f"interest.{venue}", topic.id)
            if key not in stats.queues:
                continue
            pool = sorted(paper.id for paper, at in unread[topic.id] if at == venue)
            interest = attributes.interest.values(ctx, topic.id, pool) if pool else {}
            lowest = min(interest.values(), default=0.0)
            interest = {paper_id: interest.get(paper_id, lowest) for paper_id in pool}
            slots.append(_InterestSlot(
                key=key, topic_id=topic.id, venue=venue, pool=pool, interest=interest,
                tiers=interest_tiers(interest, config.tier_fractions, config.tier_shares) if tiered else {},
                rng=Random(f"{run.run_date.isoformat()}/{run.run_id}/{key}"), tries=plan.remaining[key],
                unread=len(pool),
            ))
    if not any(slot.pool and slot.tries for slot in slots):
        _record_short_slots(stats, plan, slots)
        return
    priors = _pre_qualities(db, {paper_id for slot in slots for paper_id in slot.pool})
    seeds = topic_seed_ids(db, profile)
    coverages: dict[str, _TopicCoverage] = {}
    evidence = Evidence(db, profile, settings.embedding.space, settings.embedding.dimensions)
    quality, calibration = quality_settings(settings), load_calibration(db)
    outages = 0
    open_slots = list(slots)
    with http_client(settings) as http:
        while open_slots:
            for slot in list(open_slots):
                entry = stats.queues[slot.key]
                if plan.done(slot.key, entry) or not slot.tries or not slot.pool:
                    open_slots.remove(slot)
                    continue
                topic_entry = stats.topics[slot.topic_id]
                if slot.topic_id not in coverages:
                    coverages[slot.topic_id] = _topic_coverage(
                        run, slot.topic_id, found[slot.topic_id], seeds[slot.topic_id],
                    )
                state = coverages[slot.topic_id]
                # A Member without a vector in the configured space cannot be scored; it waits for its embedding.
                slot.pool = [paper_id for paper_id in slot.pool if paper_id in state.rows]
                if not slot.pool:
                    continue
                tier = None
                if slot.tiers:
                    tier = draw_tier(slot.rng, config.tier_shares, {slot.tiers[paper_id] for paper_id in slot.pool})
                candidates = [paper_id for paper_id in slot.pool if tier is None or slot.tiers[paper_id] == tier]
                pick = best(
                    candidates, np.stack([state.rows[paper_id] for paper_id in candidates]),
                    [priors[paper_id] for paper_id in candidates], state.coverage,
                )
                pool_size = len(slot.pool)
                slot.pool.remove(pick.paper_id)
                slot.tries -= 1
                slot.position += 1
                entry.candidates += 1
                if tier is not None:
                    topic_entry.tiers[tier] = topic_entry.tiers.get(tier, 0) + 1
                topic_entry.fallback += pick.fallback
                extraction = extract_paper(db, http, settings, pick.paper_id)
                paper = db.get_paper(pick.paper_id)
                if extraction is None:
                    entry.extract_failed += 1
                    topic_entry.extract_failed += 1
                    if paper is not None and paper.status == Status.EXTRACT_FAILED:
                        entry.permanent_extract_failed += 1
                    run.checkpoint()
                    continue
                entry.extracted += 1
                try:
                    screening = screen_paper(paper, extraction, profile, settings)
                except ScreeningError as exc:
                    stats.count_usage(exc)
                    if exc.transient:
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
                    topic_entry.screen_failed += 1
                    with db.transaction():
                        db.set_status(paper.id, Status.SCREEN_FAILED, str(exc))
                        run.checkpoint()
                    continue
                outages = 0
                membership = found[slot.topic_id][pick.paper_id]
                nearest_title = db.paper_titles([pick.nearest]).get(pick.nearest) if pick.nearest is not None else None
                candidate = Candidate(
                    paper_id=paper.id, run_date=run.run_date, path=QueuePath.INTEREST, queue=f"interest.{slot.venue}",
                    queue_topic=slot.topic_id, queue_pos=slot.position, gate_score=membership,
                    topic_scores={slot.topic_id: membership}, gate_model_version=None,
                    selection=_coverage_record(
                        slot, pick, tier, membership, pool_size, len(state.coverage.covered), nearest_title,
                        evidence.nearest(paper.id, topic=slot.topic_id),
                    ),
                )
                with db.transaction():
                    stats.count_usage(screening)
                    decision = _record_screening(db, candidate, screening, profile.tau_q, quality, calibration)
                    topic_entry.read += 1
                    if decision.passed:
                        topic_entry.cards += 1
                        state.coverage.add(paper.id, state.rows[paper.id])
                    else:
                        reason = _EXCLUDED.get(decision.reject_reason, decision.reject_reason)
                        topic_entry.excluded[reason] = topic_entry.excluded.get(reason, 0) + 1
                    _refresh_screening_counts(db, stats)
                    run.checkpoint()
    _record_short_slots(stats, plan, slots)
    run.checkpoint()


def _record_short_slots(stats: RunStats, plan: QueuePlan, slots: list[_InterestSlot]) -> None:
    """Record, per topic, each slot the loop left short of its target and why."""
    for slot in slots:
        entry = stats.queues[slot.key]
        if plan.done(slot.key, entry):
            continue
        reason = NO_UNREAD if not slot.unread else RAN_OUT if not slot.pool else TRIES_SPENT
        stats.topics[slot.topic_id].empty[slot.key] = {
            "missing": plan.targets[slot.key] - entry.on_topic, "reason": reason,
        }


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
    run: DailyRun, plan: QueuePlan, *, models: MembershipModels | None = None, found: Members | None = None,
) -> list[Candidate]:
    """Fill each Explore slot's queue with up to its try budget of candidates, in screening order."""
    member_ids = frozenset(paper_id for papers in (found or {}).values() for paper_id in papers)
    return select_candidates(
        run.db, run.settings, run.profile, run.run_date, remaining=plan.remaining, only=run.quota, models=models,
        members=member_ids,
    )


def screen_candidates(run: DailyRun, candidates: list[Candidate], plan: QueuePlan) -> None:
    """Extract and screen Explore candidates in order, skipping those whose slot is done (`QueuePlan.done`).

    Candidates are spares, so full text is fetched only while a slot still needs cards. Every outcome is
    checkpointed. A provider outage leaves the paper eligible; after `MAX_TRANSIENT_FAILURES` outages in a
    row the run stops so a later run can retry.
    """
    db, stats = run.db, run.stats
    outages = 0
    quality, calibration = quality_settings(run.settings), load_calibration(db)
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
                screening = screen_paper(paper, extraction, run.profile, run.settings)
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
                _record_screening(db, candidate, screening, run.profile.tau_q, quality, calibration)
                _refresh_screening_counts(db, stats)
                run.checkpoint()


def label_new_clusters(run: DailyRun) -> None:
    """Name the research-map clusters behind today's cards that have no label yet."""
    labels = label_clusters(run.db, run.settings, card_cluster_ids(run.db, run.run_date))
    run.stats.cluster_labels = {key: labels[key] for key in ("labeled", "failed")}
    run.stats.llm.add(labels)


def publish_cards(run: DailyRun) -> None:
    """Number today's new cards and close the run as succeeded, in one transaction."""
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
        models = train_membership_models(run, client, seed_resolver, gate_dir, seeds)
        found = find_members(run, models)
        update_research_map(run)
        attributes = load_attributes(settings)
        ctx = update_attributes(run, attributes)
        plan = plan_round(run)
        screen_interest(run, attributes, ctx, found, plan)
        candidates = pick_candidates(run, plan, models=models, found=found)
        screen_candidates(run, candidates, plan)
        label_new_clusters(run)
        publish_cards(run)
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
