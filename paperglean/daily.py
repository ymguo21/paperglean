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

from paperglean.attributes import Attributes, RunContext, load_attributes
from paperglean.attributes.base import InterestScore
from paperglean.cards import assign_card_numbers
from paperglean.config import Settings
from paperglean.decide import decide, reject_reason
from paperglean.discovery import card_cluster_ids, ensure_map, label_clusters
from paperglean.embed.base import EmbeddingClient
from paperglean.embed.service import embed_pending
from paperglean.extract.sections import extract_paper
from paperglean.membership import (
    MembershipModels, group_members, membership_probabilities, profile_seed_ids, resolve_profile_seeds,
    topic_probabilities, topic_seed_ids, train_membership,
)
from paperglean.models import Candidate, Decision, Paper, Path as QueuePath, Screening, SourceRecord, Status
from paperglean.paths import shared_paths, user_paths
from paperglean.pipeline.coverage import Diversity, Pick, best, draw_tier, interest_ranks, tier_candidates, tier_windows
from paperglean.pipeline.queues import QueuePlan, carried_queues, open_queues, plan_queues
from paperglean.pipeline.selection import SelectionDiversity, Universe, pre_read_quality
from paperglean.pipeline.state import RunStats, TopicStats
from paperglean.profile import Profile
from paperglean.read import Members, age_out_feed_papers, interest_queues, placed_topics, unread_members
from paperglean.quality import Calibrations, QualitySettings, compose, load_calibration, quality_settings
from paperglean.screen.llm import ScreeningError, screen_paper
from paperglean.select import RoundQuota, explore_candidates, explore_venue_ids, explore_venues, slot_key
from paperglean.sources.settings import explore_set_venues
from paperglean.sources import registry
from paperglean.sources.ingest import PluginFailure, collect_feed
from paperglean.papers.openreview_auth import OpenReviewAuthError, cached_token
from paperglean.papers.errors import SourceError
from paperglean.papers.fulltext import http_client
from paperglean.papers.resolve import resolve as resolve_seed
from paperglean.store.db import Database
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
NO_UNREAD = "no_unread"  # the topic had no unread Member at the slot's venues
RAN_OUT = "ran_out"  # the loop screened every unread Member at the venues and the slot still needs more
TRIES_SPENT = "tries_spent"  # the slot used its try budget (`quota * try_factor` per round)
DIVERSITY_RETIRED = "Diversity labels are retired: the Interest loop picks by coverage"
# A failed screening's reject reason, as `TopicStats.excluded` counts it.
_EXCLUDED = {"low_quality": "below_floor", "negative": "negative"}


def _record_screening(
    db: Database, candidate: Candidate, screen: Screening, tau_q: float, quality: QualitySettings,
    calibration: Calibrations,
) -> Decision:
    """Store a screening with its composed Quality and return the decision; the floor applies to the calibrated
    Quality."""
    composition = compose(screen.output, quality)
    decision = decide(candidate, screen, tau_q, calibration.apply(screen.output["profile"], composition.value))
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
    stats = RunStats.start(day, profile.feeds, open_queues(profile, prior_queues, quota))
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
    for feed_id in run.profile.feeds:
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
    accepts it and its Interest queues pick from the paper's venue (`placed_topics`), otherwise to the highest
    probability.
    """
    if models is None or not models.topics:
        found: Members = {}
    else:
        run.accepted = membership_probabilities(run.db, run.settings, models)
        found = group_members(run.accepted, models.topics, placed_topics(run.db, run.profile))
    run.stats.topics = {
        topic.id: TopicStats(members=len(found.get(topic.id, {}))) for topic in run.profile.active_topics
    } if run.profile.paths["interest"] or (run.quota and run.quota.path == QueuePath.INTEREST) else {}
    return found


def relabel_other_cards(run: DailyRun, models: MembershipModels | None, found: Members) -> None:
    """Move to each topic activated for the first time the Cards shown as Other that its Membership Model takes.

    A topic counts as activated the first time a run trains its Membership Model while it is active, and is recorded
    then (`topic_activations`); a topic recorded before, including every topic a Screening named before topics were
    recorded, never moves Cards again, even when it is deactivated and activated again. Its Cards are the passed
    Screenings shown as Other whose paper is now its Member (`found`), so a paper several topics accept goes to the
    one Membership gives it, or one of its own Seeds, which are nobody's Members (a topic proposed by `discover`
    often takes its Seeds from such Cards). No LLM is called. The Screening's own topic is kept; the move only
    changes the topic a Card is shown under (`SHOWN_TOPIC`), on the Cards page, in `discover` and in the reports.
    """
    if models is None or not models.topics:
        return
    active = tuple(topic.id for topic in run.profile.active_topics)
    new = sorted(set(models.topics).intersection(active) - run.db.activated_topics())
    if not new:
        return
    seeds = topic_seed_ids(run.db, run.profile)
    other = run.db.other_cards(active)
    moved, taken = {}, set()
    with run.db.transaction():
        for topic_id in new:
            belongs = found.get(topic_id, {}).keys() | seeds.get(topic_id, frozenset())
            ids = [paper_id for paper_id in other if paper_id in belongs and paper_id not in taken]
            taken.update(ids)
            run.db.relabel_cards(ids, topic_id)
            run.db.record_activation(topic_id, run.run_date, len(ids))
            moved[topic_id] = len(ids)
    run.stats.relabeled = moved


def update_research_map(run: DailyRun) -> None:
    """Keep the Research Map current for both paths."""
    try:
        run.stats.research_map = ensure_map(run.db, run.settings, run.run_date)
    except (ValueError, MemoryError) as exc:
        _log.warning("Research map update failed: %s", exc)
        run.stats.research_map = {"status": "failed", "error": str(exc)}
    # One checkpoint covers seeds, embeddings, Membership Models, Members and the map.
    run.checkpoint()


def update_attributes(
    run: DailyRun, attributes: Attributes, found: Members, models: MembershipModels | None,
) -> RunContext:
    """Refit the Quality calibration and validate Interest for both paths before making picks."""
    ctx = RunContext(run.db, run.settings, run.profile, run.run_date, found, models)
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
class _Slot:
    path: QueuePath
    name: str  # the queue after its path: an Explore set (`jmlr+icml`), or an Interest feed id or `published`
    topic: str | None
    pool: list[int]
    tries: int
    # Each pool paper's venue id, for a slot that picks from several venues (`interest.published`, an Explore set).
    venues: dict[int, str] = field(default_factory=dict)
    interest: dict[int, InterestScore] = field(default_factory=dict)
    ranks: dict[int, int] = field(default_factory=dict)
    windows: dict[str, int] = field(default_factory=dict)
    rng: Random = field(default_factory=Random)
    position: int = 0

    @property
    def queue(self) -> str:
        return f"{self.path}.{self.name}"

    @property
    def key(self) -> str:
        return slot_key(self.queue, self.topic)


def _open_slots(
    run: DailyRun, attributes: Attributes, ctx: RunContext, plan: QueuePlan, diversity: SelectionDiversity,
) -> list[_Slot]:
    seeds = profile_seed_ids(run.db, run.profile)
    age_out_feed_papers(run.db, run.settings, run.run_date, skip=set(seeds) | run.db.screened_paper_ids())
    unread = unread_members(run.db, run.profile, ctx.members, run.run_date, only=run.quota) if run.stats.topics else {}
    config = run.settings.select
    # Each Topic ranks by Interest once its own Cards validate it; Explore validates as a whole.
    ranked = attributes.interest.ranked_topics(ctx)
    explore_auc = attributes.interest.explore_auc(ctx)
    explore_validated = explore_auc is not None and explore_auc >= config.min_interest_auc
    slots = []
    for topic_id, entry in run.stats.topics.items():
        entries = [(paper, venue) for paper, venue in unread[topic_id] if paper.id in ctx.vectors]
        entry.unread = entry.eligible = len(entries)
        entry.tiered = topic_id in ranked
        entry.covered = diversity.covered_count
        for name, queue in interest_queues(run.profile, topic_id, run.quota).items():
            key = slot_key(f"interest.{name}", topic_id)
            if key in plan.remaining:
                venues = {paper.id: at for paper, at in entries if at in queue.venues}
                slots.append(_Slot(QueuePath.INTEREST, name, topic_id, sorted(venues), plan.remaining[key], venues))
    sets = explore_venues(run.profile, run.quota)
    if sets:
        explore = explore_candidates(
            run.db, explore_venue_ids(run.profile, run.quota), excluded=seeds | diversity.membership.keys(),
            min_percentile=config.explore_min_percentile,
        )
        for name in sets:
            venues = {
                paper_id: venue for venue in explore_set_venues(name)
                for paper_id in explore.get(venue, []) if paper_id in ctx.vectors
            }
            slots.append(_Slot(QueuePath.EXPLORE, name, None, list(venues), plan.remaining[f"explore.{name}"], venues))
    for slot in slots:
        slot.rng = Random(f"{run.run_date.isoformat()}/{run.run_id}/{slot.key}")
        if not slot.tries or not slot.pool:
            continue
        slot.interest = attributes.interest.scores(ctx, slot.topic, slot.pool)
        validated = slot.topic in ranked if slot.path == QueuePath.INTEREST else explore_validated
        if slot.path == QueuePath.EXPLORE or validated:
            ranking = {
                paper_id: score.value if validated else score.prior for paper_id, score in slot.interest.items()
            }
            slot.ranks = interest_ranks(ranking, slot.rng)
            slot.windows = tier_windows(len(slot.pool), config.tier_reach, config.tier_step)
    return slots


def _candidate(
    run: DailyRun, ctx: RunContext, slot: _Slot, paper_id: int, tier: str | None, tier_size: int | None,
    diversity: Diversity, universe: Universe, covered: int, quality: float, pick: Pick, evidence: Evidence,
) -> Candidate:
    if slot.topic is None:
        topic_scores = topic_probabilities(run.db, run.settings, ctx.models, [paper_id]).get(paper_id, {})
    else:
        topic_scores = {slot.topic: ctx.members[slot.topic][paper_id]}
    best_topic = min(topic_scores, key=lambda topic: (-topic_scores[topic], topic)) if topic_scores else None
    gate_score = topic_scores.get(best_topic)
    nearest = None
    if diversity.nearest is not None:
        nearest = {
            "paper_id": diversity.nearest,
            "title": run.db.paper_titles([diversity.nearest]).get(diversity.nearest, ""),
            "similarity": round(diversity.similarity, 3),
        }
    interest = slot.interest[paper_id]
    selection = {
        "method": "coverage", "path": slot.path, "venue": slot.venues.get(paper_id, slot.name), "pool": len(slot.pool),
        "tier": tier, "tier_size": tier_size,
        "topics": [{"id": best_topic, "score": round(gate_score, 4), "rank": None}] if best_topic else [],
        "mode": run.settings.select.mode, "quality_weight": run.settings.select.quality_share,
        "score": round(pick.score, 4), "diversity": round(diversity.value, 4), "pre_quality": round(quality, 4),
        "interest": round(interest.value, 4), "interest_prior": round(interest.prior, 4),
        "interest_evidence": round(interest.evidence_weight, 4), "coverage_gain": round(diversity.gain, 4),
        "initial_max_gain": round(universe.initial_max, 4), "tau": round(universe.coverage.tau, 4),
        "membership": round(gate_score, 4) if slot.topic is not None else None,
        "fallback": diversity.fallback, "nearest_covered": nearest, "covered": covered,
        "neighbors": evidence.nearest(paper_id, topic=slot.topic),
        "diversity_rank": round(pick.diversity_rank, 4), "quality_rank": round(pick.quality_rank, 4),
    }
    if slot.path == QueuePath.EXPLORE:
        cluster_id = ctx.clusters.get(paper_id)
        selection.update(cluster_id=cluster_id, cluster_kind=ctx.cluster_kinds.get(cluster_id, "far"))
    return Candidate(
        paper_id=paper_id, run_date=run.run_date, path=slot.path, queue=slot.queue,
        queue_topic=slot.topic, queue_pos=slot.position + 1, gate_score=gate_score, topic_scores=topic_scores,
        gate_model_version=ctx.models.model_version if ctx.models is not None and topic_scores else None,
        selection=selection,
    )


def screen_slots(run: DailyRun, attributes: Attributes, ctx: RunContext, plan: QueuePlan) -> None:
    """Screen one pick per open Slot in profile order, Interest first, then Explore."""
    db, stats, settings, profile = run.db, run.stats, run.settings, run.profile
    extra_set = run.quota.name if run.quota and run.quota.path == QueuePath.EXPLORE else None
    diversity = SelectionDiversity(ctx, extra_set)
    slots = _open_slots(run, attributes, ctx, plan, diversity)
    open_slots = [slot for slot in slots if slot.tries and slot.pool]
    if not open_slots:
        _record_short_slots(stats, plan, slots)
        return
    priors = pre_read_quality(ctx, [paper_id for slot in open_slots for paper_id in slot.pool])
    evidence = Evidence(db, profile, settings.embedding.space, settings.embedding.dimensions)
    quality, calibration = quality_settings(settings), load_calibration(db)
    outages = 0
    with http_client(settings) as http:
        while open_slots:
            for slot in list(open_slots):
                entry = stats.queues[slot.key]
                if plan.done(slot.key, entry) or not slot.tries or not slot.pool:
                    open_slots.remove(slot)
                    continue
                topic_entry = stats.topics.get(slot.topic)
                tier, tier_size, ids = None, None, slot.pool
                if slot.ranks:
                    tier = draw_tier(slot.rng, settings.select.tier_draws)
                    ids, tier_size = tier_candidates(slot.pool, slot.ranks, slot.windows, tier)
                universe = diversity.universe(slot.topic)
                scores = universe.scores(ids)
                pick = best(ids, scores, [priors[paper_id] for paper_id in ids], settings.select)
                chosen = pick.index
                paper_id = ids[chosen]
                candidate = _candidate(
                    run, ctx, slot, paper_id, tier, tier_size, scores[chosen], universe, diversity.covered_count,
                    priors[paper_id], pick, evidence,
                )
                slot.pool.remove(paper_id)
                slot.tries -= 1
                slot.position += 1
                entry.candidates += 1
                if topic_entry is not None:
                    if tier is not None:
                        topic_entry.tiers[tier] = topic_entry.tiers.get(tier, 0) + 1
                    topic_entry.fallback += scores[chosen].fallback
                extraction = extract_paper(db, http, settings, paper_id, today=run.run_date)
                paper = db.get_paper(paper_id)
                if extraction is None:
                    entry.extract_failed += 1
                    if topic_entry is not None:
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
                        entry.llm_unavailable += 1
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
                    if topic_entry is not None:
                        topic_entry.screen_failed += 1
                    with db.transaction():
                        db.set_status(paper_id, Status.SCREEN_FAILED, str(exc))
                        run.checkpoint()
                    continue
                outages = 0
                with db.transaction():
                    stats.count_usage(screening)
                    decision = _record_screening(db, candidate, screening, profile.tau_q, quality, calibration)
                    if topic_entry is not None:
                        topic_entry.read += 1
                        topic_entry.cards += decision.passed
                        if not decision.passed:
                            reason = _EXCLUDED.get(decision.reject_reason, decision.reject_reason)
                            topic_entry.excluded[reason] = topic_entry.excluded.get(reason, 0) + 1
                    _refresh_screening_counts(db, stats)
                    run.checkpoint()
                if decision.passed:
                    diversity.add(paper_id)
    _record_short_slots(stats, plan, slots)
    run.checkpoint()


def _record_short_slots(stats: RunStats, plan: QueuePlan, slots: list[_Slot]) -> None:
    """Record remaining Interest Slot deficits and their reasons under the Topic."""
    for slot in slots:
        entry = stats.queues[slot.key]
        if slot.topic is None or plan.done(slot.key, entry):
            continue
        reason = TRIES_SPENT
        if not slot.pool:
            reason = RAN_OUT if slot.position else NO_UNREAD
        stats.topics[slot.topic].empty[slot.key] = {
            "missing": plan.targets[slot.key] - entry.on_topic, "reason": reason,
        }

def regate_rejections(run: DailyRun) -> None:
    """Publish the low-Quality rejections of the coverage window that the current floor now passes.

    Each Screening rejected for `low_quality` from the last `select.window_days` days through the run date is decided
    again with the current `tau_q`, quality settings and calibration. One that passes becomes a Card numbered under its
    own run date and joins the covered set; negative-constraint rejections stay, and no Card is ever unpublished.
    """
    db, settings = run.db, run.settings
    days = settings.select.window_days
    rows = db.low_quality_rejections(after=run.run_date - timedelta(days=days) if days else None, until=run.run_date)
    quality, calibration = quality_settings(settings), load_calibration(db)
    passed = []
    for row in rows:
        output = json.loads(row["output_json"])
        value = calibration.apply(output["profile"], compose(output, quality).value)
        if reject_reason(output, run.profile.tau_q, value) is None:
            passed.append(row)
    with db.transaction():
        for row in passed:
            db.pass_screening(row["paper_id"])
            db.card_rejected_paper(row["paper_id"])
        for day in sorted({row["run_date"] for row in passed}):
            assign_card_numbers(db, date.fromisoformat(day))
        refs = db.card_refs(row["paper_id"] for row in passed)
        run.stats.regated = {
            "checked": len(rows), "carded": len(passed),
            "cards": [refs[row["paper_id"]] for row in passed if row["paper_id"] in refs],
        }
        run.checkpoint()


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
        relabel_other_cards(run, models, found)
        update_research_map(run)
        attributes = load_attributes(settings)
        ctx = update_attributes(run, attributes, found, models)
        regate_rejections(run)
        plan = plan_round(run)
        screen_slots(run, attributes, ctx, plan)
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
