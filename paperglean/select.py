"""Select and order the interest and exploration candidate queues."""

from collections import defaultdict, deque
from collections.abc import Iterator, Sequence
from datetime import date, timedelta
from random import Random
from typing import Any

from paperglean.config import Settings
from paperglean.discovery import ExploreSelector, has_map
from paperglean.gate import GateModels, profile_seed_ids
from paperglean.models import Bucket, Candidate, DecisionType, Paper, Path, PoolScore, Status
from paperglean.profile import Profile
from paperglean.store.db import Database
from paperglean.sources import registry
from paperglean.venues import venue_id
from paperglean.why import Evidence

_EXPLORE_TIERS = {
    DecisionType.ORAL: 0,
    DecisionType.UNTIERED: 0,
    DecisionType.SPOTLIGHT: 1,
}


def slot_key(queue: str, queue_topic: str | None) -> str:
    return queue if queue_topic is None else f"{queue}/{queue_topic}"


def quota_queues(profile: Profile) -> Iterator[tuple[Path, str, str, dict[str | None, int]]]:
    if profile.paths["interest"]:
        topics = [(topic.id, profile.topic_quota(topic)) for topic in profile.active_topics]
        for venue in (spec.id for spec in registry.venues()):
            quotas = {topic: quota[venue] for topic, quota in topics if quota.get(venue, 0) > 0}
            if quotas:
                yield Path.INTEREST, venue, f"interest.{venue}", quotas
    if profile.paths["explore"]:
        for venue in (spec.id for spec in registry.venues()):
            quota = profile.quotas["explore"].get(venue, 0)
            if quota > 0:
                yield Path.EXPLORE, venue, f"explore.{venue}", {None: quota}


def select_candidates(
    db: Database, settings: Settings, profile: Profile, scores: Sequence[PoolScore],
    run_date: date, *, remaining: dict[str, int] | None = None, models: GateModels | None = None,
) -> list[Candidate]:
    """Build disjoint in-memory queues in screening order; `models` sort Explore's clusters by interest share."""
    score_by_id = {score.paper_id: score for score in scores}
    seed_ids = profile_seed_ids(db, profile)
    screened_ids = db.screened_paper_ids()
    by_venue: dict[str, list[Paper]] = defaultdict(list)
    aged_out = {}
    cutoff = run_date - timedelta(days=settings.arxiv_window_days)
    for paper in db.iter_papers(status=Status.EMBEDDED):
        if paper.id in seed_ids or paper.id in screened_ids:
            continue
        venue = venue_id(paper)
        if paper.bucket == Bucket.FEED:
            # Feed papers are eligible within the recency window and age out after it.
            if paper.paper_date < cutoff:
                spec = registry.get(venue) if venue is not None else None
                aged_out[paper.id] = f"outside the {spec.name if spec else 'feed'} window"
                continue
            if paper.paper_date > run_date:
                continue
        if venue is not None:
            by_venue[venue].append(paper)
    with db.transaction():
        for paper_id, detail in aged_out.items():
            db.set_status(paper_id, Status.AGED_OUT, detail)

    candidates = []
    chosen = set()
    evidence = Evidence(db, profile, settings.embedding.space, settings.embedding.dimensions)
    explorer = (
        ExploreSelector(db, settings, profile, run_date, models=models)
        if profile.paths["explore"] and has_map(db) else None
    )
    for path, venue, queue, quotas in quota_queues(profile):
        limits = {
            topic: quota * settings.try_factor if remaining is None else remaining[slot_key(queue, topic)]
            for topic, quota in quotas.items()
        }
        if not any(limits.values()):
            continue
        papers = [paper for paper in by_venue[venue] if paper.id not in chosen]
        if path == Path.INTEREST:
            scored = [paper for paper in papers if paper.id in score_by_id]
            ranks = _topic_ranks(scored, score_by_id)
            picks = (
                (paper, topic, _interest_selection(venue, len(scored), score_by_id[paper.id], topic, ranks))
                for paper, topic in _interest_picks(scored, score_by_id, limits, chosen)
            )
        else:
            journal = registry.get(venue).bucket == Bucket.JOURNAL
            if journal:
                order = _journal_order
            else:
                papers = [paper for paper in papers if paper.decision_type in _EXPLORE_TIERS]
                order = _conference_order
            if explorer is not None:
                picks = (
                    (paper, None, {"method": "cluster", "venue": venue, "cluster": cluster})
                    for paper, cluster in explorer.picks(papers, limits[None], order)
                )
            else:
                ordered = (
                    sorted(papers, key=lambda paper: (*order(paper), paper.id))
                    if journal else _conference_exploration(papers, run_date)
                )
                picks = ((paper, None, {"method": "random", "venue": venue}) for paper in ordered[:limits[None]])
        for position, (paper, topic, selection) in enumerate(picks, start=1):
            chosen.add(paper.id)
            score = score_by_id.get(paper.id)
            if path == Path.EXPLORE and score is not None:
                selection["topics"] = _top_topics(score, None, {}, limit=1)
            selection["neighbors"] = evidence.nearest(paper.id, topic=topic)
            candidates.append(Candidate(
                paper_id=paper.id,
                run_date=run_date,
                path=path,
                queue=queue,
                queue_topic=topic,
                queue_pos=position,
                gate_score=score.gate_score if score else None,
                topic_scores=score.topic_scores if score else {},
                gate_model_version=score.gate_model_version if score else None,
                selection=selection,
            ))
    return candidates


def _journal_order(paper: Paper) -> tuple:
    return (-paper.paper_date.toordinal(),)


def _conference_order(paper: Paper) -> tuple:
    return (-(paper.venue_year or paper.paper_date.year), _EXPLORE_TIERS[paper.decision_type])


def _topic_ranks(papers: list[Paper], scores: dict[int, PoolScore]) -> dict[str, dict[int, int]]:
    topics = {topic for paper in papers for topic in scores[paper.id].topic_scores}
    return {
        topic: {
            paper.id: rank for rank, paper in enumerate(
                sorted(papers, key=lambda paper: (-scores[paper.id].topic_scores[topic], paper.id)), start=1,
            )
        }
        for topic in topics
    }


def _top_topics(
    score: PoolScore, topic: str | None, ranks: dict[str, dict[int, int]], *, limit: int,
) -> list[dict[str, Any]]:
    """List the selecting topic first, then the highest-scoring others."""
    ordered = sorted(score.topic_scores, key=lambda key: (key != topic, -score.topic_scores[key], key))
    return [
        {"id": key, "score": round(score.topic_scores[key], 4), "rank": ranks.get(key, {}).get(score.paper_id)}
        for key in ordered[:limit]
    ]


def _interest_selection(
    venue: str, pool: int, score: PoolScore, topic: str | None, ranks: dict[str, dict[int, int]],
) -> dict[str, Any]:
    return {"method": "interest", "venue": venue, "pool": pool, "topics": _top_topics(score, topic, ranks, limit=2)}


def _interest_picks(
    papers: list[Paper], scores: dict[int, PoolScore],
    limits: dict[str | None, int], chosen: set[int],
) -> Iterator[tuple[Paper, str | None]]:
    slots = deque()
    for topic, limit in limits.items():
        if not limit:
            continue
        ranked = sorted(papers, key=lambda paper: (-scores[paper.id].topic_scores[topic], paper.id))
        slots.append((topic, limit, iter(ranked)))
    while slots:
        topic, limit, ranked = slots.popleft()
        paper = next((paper for paper in ranked if paper.id not in chosen), None)
        if paper is not None:
            chosen.add(paper.id)
            yield paper, topic
            if limit > 1:
                slots.append((topic, limit - 1, ranked))


def _conference_exploration(papers: list[Paper], run_date: date) -> list[Paper]:
    eligible = [paper for paper in papers if paper.decision_type in _EXPLORE_TIERS]
    Random(run_date.isoformat()).shuffle(eligible)
    return sorted(
        eligible,
        key=lambda paper: (
            -(paper.venue_year or paper.paper_date.year),
            _EXPLORE_TIERS[paper.decision_type],
        ),
    )
