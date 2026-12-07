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
from datetime import date
from functools import partial
from pathlib import Path
from typing import Any

from paperglean.attributes import Attributes, RunContext, load_attributes
from paperglean.cards import assign_card_numbers
from paperglean.config import Settings
from paperglean.decide import decide
from paperglean.discovery import card_cluster_ids, ensure_map, label_clusters
from paperglean.embed.base import EmbeddingClient
from paperglean.embed.service import embed_pending
from paperglean.extract.sections import extract_paper
from paperglean.membership import (
    MembershipModels, choose_topic, group_members, membership_probabilities, profile_seed_ids, resolve_profile_seeds,
    train_membership,
)
from paperglean.models import Candidate, Paper, Path as QueuePath, Screening, SourceRecord, Status
from paperglean.paths import shared_paths, user_paths
from paperglean.pipeline.queues import QueuePlan, carried_queues, open_queues, plan_queues
from paperglean.pipeline.state import RunStats, TopicStats
from paperglean.profile import Profile
from paperglean.read import Members, age_out_feed_papers, read_slots, reading_list, unread_members
from paperglean.quality import Calibration, QualitySettings, compose, load_calibration, quality_settings
from paperglean.screen.llm import ScreeningError, screen_paper
from paperglean.select import RoundQuota, select_candidates, slot_key
from paperglean.select_cards import SlotNeed, selection_record, select_topic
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


def _record_screening(
    db: Database, candidate: Candidate, screen: Screening, tau_q: float, quality: QualitySettings,
    calibration: Calibration,
) -> None:
    """Store a screening with its composed Quality; the floor applies to the calibrated Quality."""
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


def _refresh_screening_counts(db: Database, stats: RunStats) -> None:
    """Explore slots count the day's screenings; Interest slots count the day's cards selected from the Reserve."""
    day = date.fromisoformat(stats.run_date)
    rows = db.screening_counts(day)
    stats.refresh_screening_counts(
        (slot_key(row["queue"], row["queue_topic"]), row) for row in rows if row["queue"].startswith("explore.")
    )
    for (topic_id, venue), cards in db.selected_counts(day).items():
        entry = stats.queues.get(slot_key(f"interest.{venue}", topic_id))
        if entry is not None:
            entry.cards = cards


def _record_read(
    db: Database, paper: Paper, topic_id: str, venue: str, membership: float, run_date: date, position: int,
    screen: Screening, tau_q: float, quality: QualitySettings,
) -> None:
    """Store a read Member's Screening and put it in the Reserve of `topic_id` (with `membership`, its probability).

    There is no quality gate here: the Screening is stored with `passed = 0` and no reject reason, and Select
    applies the exclusions when it chooses cards.
    """
    candidate = Candidate(
        paper_id=paper.id, run_date=run_date, path=QueuePath.INTEREST, queue=f"interest.{venue}", queue_topic=topic_id,
        queue_pos=position, gate_score=membership, topic_scores={topic_id: membership}, gate_model_version=None,
    )
    composition = compose(screen.output, quality)
    decision = decide(candidate, screen, tau_q, composition.value)
    db.insert_screening(
        paper_id=paper.id, run_date=run_date, path=candidate.path, queue=candidate.queue, queue_topic=topic_id,
        queue_pos=position, gate_score=membership, gate_topic_id=topic_id, llm_model=screen.llm_model,
        profile_hash=screen.profile_hash, output=screen.output, quality=composition.value,
        score_capped=composition.capped, topic_id=decision.topic_id, suggested_topic=decision.suggested_topic,
        passed=False, reject_reason=None, tokens_in=screen.tokens_in, tokens_cached=screen.tokens_cached,
        tokens_out=screen.tokens_out, selection={"method": "read", "venue": venue, "membership": round(membership, 4)},
    )
    db.add_to_reserve(paper.id, topic_id=topic_id, venue=venue, membership=membership, read_on=run_date)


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


def _placed_topic(profile: Profile, topic_id: str | None, venue: str) -> str | None:
    """The topic a Screening placed a paper under, when it may decide the paper's topic: an active topic with an
    Interest quota at the paper's venue (any other could never show it). None otherwise."""
    active = {topic.id: topic for topic in profile.active_topics}
    if topic_id not in active or profile.topic_quota(active[topic_id]).get(venue, 0) <= 0:
        return None
    return topic_id


def find_members(run: DailyRun, models: MembershipModels | None) -> Members:
    """Each active topic's Members, and the papers each topic's model accepts (`run.accepted`).

    A paper several models accept belongs to the topic its Screening placed it under, when that topic accepts it and
    has a quota at its venue (`_placed_topic`), otherwise to the highest probability. Unshown Reserve rows follow their
    paper to the topic it is a Member of now.
    """
    if not run.profile.paths["interest"] or models is None or not models.topics:
        found: Members = {}
    else:
        run.accepted = membership_probabilities(run.db, run.settings, models)
        preferred = {
            paper_id: topic_id for paper_id, (placed, venue) in run.db.reserve_placements().items()
            if (topic_id := _placed_topic(run.profile, placed, venue)) is not None
        }
        found = group_members(run.accepted, models.topics, preferred)
    current = {paper_id: (topic_id, p) for topic_id, papers in found.items() for paper_id, p in papers.items()}
    with run.db.transaction():
        run.db.rehome_reserve(current)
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


def read_members(run: DailyRun, found: Members, attributes: Attributes) -> None:
    """Screen unread Members slot by slot (`read_order`), up to `read.max_per_run`, and put each in the Reserve of
    the topic it belongs to (its Screening may move it to another topic that accepts it, `find_members`).

    Full text is fetched and screened as on the Explore path; a paper whose full text cannot be fetched, or whose
    screening fails, is handled as there. A provider outage leaves the paper unread; after
    `MAX_TRANSIENT_FAILURES` outages in a row the run stops so a later run can retry.
    """
    if not found:
        return
    db, stats = run.db, run.stats
    age_out_feed_papers(
        db, run.settings, run.run_date, skip=set(profile_seed_ids(db, run.profile)) | db.screened_paper_ids(),
    )
    unread = unread_members(db, run.profile, found, run.run_date, only=run.quota)
    for topic_id, entries in unread.items():
        stats.topics[topic_id].unread = len(entries)
    ctx = RunContext(db=db, settings=run.settings, profile=run.profile, run_date=run.run_date)
    slots = read_slots(db, run.profile, only=run.quota)
    chosen = reading_list(ctx, attributes, unread, run.settings.read.max_per_run, slots)
    outages = 0
    with http_client(run.settings) as http:
        for position, item in enumerate(chosen, start=1):
            entry = stats.topics[item.topic_id]
            extraction = extract_paper(db, http, run.settings, item.paper_id)
            paper = db.get_paper(item.paper_id)
            if extraction is None:
                entry.extract_failed += 1
                run.checkpoint()
                continue
            try:
                screening = screen_paper(paper, extraction, run.profile, run.settings)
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
                with db.transaction():
                    db.set_status(paper.id, Status.SCREEN_FAILED, str(exc))
                    run.checkpoint()
                continue
            outages = 0
            # The Screening read the full text: it decides the paper's topic among those that accept it.
            accepted = run.accepted.get(paper.id) or {item.topic_id: found[item.topic_id][paper.id]}
            placed = _placed_topic(run.profile, screening.output["topic"]["topic_id"], item.venue)
            topic_id = choose_topic(accepted, placed if placed is not None else item.topic_id)
            if topic_id != item.topic_id:
                del found[item.topic_id][paper.id]
                found.setdefault(topic_id, {})[paper.id] = accepted[topic_id]
            with db.transaction():
                stats.count_usage(screening)
                _record_read(db, paper, topic_id, item.venue, accepted[topic_id], run.run_date, position, screening,
                             run.profile.tau_q, quality_settings(run.settings))
                entry.read += 1
                run.checkpoint()


def update_attributes(run: DailyRun, attributes: Attributes) -> RunContext:
    """Run each attribute's work for the day (`Attribute.update`), with the topics' Reserves and cards."""
    topic_ids = [topic.id for topic in run.profile.active_topics]
    reserve: dict[str, list[int]] = {topic_id: [] for topic_id in topic_ids}
    for row in run.db.reserve_rows():
        if row["topic_id"] in reserve:
            reserve[row["topic_id"]].append(row["paper_id"])
    ctx = RunContext(
        db=run.db, settings=run.settings, profile=run.profile, run_date=run.run_date, reserve=reserve,
        cards=run.db.topic_card_ids(topic_ids),
    )
    if not run.profile.paths["interest"]:
        return ctx
    run.stats.attributes = {}
    for attribute in attributes:
        result = attribute.update(ctx)
        if usage := result.get("llm"):
            run.stats.llm.add(usage)
        run.stats.attributes[attribute.name] = result
    run.checkpoint()
    return ctx


def select_cards(
    run: DailyRun, attributes: Attributes, ctx: RunContext, found: Members, plan: QueuePlan,
) -> None:
    """Fill each Interest slot from its topic's Reserve (`paperglean/select_cards.py`) and record the cards."""
    if not found:
        return
    db, stats = run.db, run.stats
    evidence = Evidence(db, run.profile, run.settings.embedding.space, run.settings.embedding.dimensions)
    for topic in run.profile.active_topics:
        slots = [
            SlotNeed(slot, slot.split("/")[0].split(".", 1)[1], max(0, plan.targets[slot] - entry.cards))
            for slot, entry in stats.queues.items()
            if slot.startswith("interest.") and slot.endswith(f"/{topic.id}")
        ]
        result = select_topic(ctx, attributes, topic.id, db.reserve_rows(topic.id), found.get(topic.id, {}), slots)
        entry = stats.topics[topic.id]
        with db.transaction():
            for pick in result.picks:
                db.select_from_reserve(
                    pick.paper_id, day=run.run_date, queue_pos=pick.position,
                    selection=selection_record(pick, topic.id, evidence.nearest(pick.paper_id, topic=topic.id)),
                )
            entry.reserve, entry.eligible, entry.excluded = result.reserve, result.eligible, result.excluded
            entry.cards += len(result.picks)
            entry.empty = result.empty
            _refresh_screening_counts(db, stats)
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
        read_members(run, found, attributes)
        ctx = update_attributes(run, attributes)
        plan = plan_round(run)
        select_cards(run, attributes, ctx, found, plan)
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
