"""Select and order the interest and exploration candidate queues."""

from collections import defaultdict, deque
from collections.abc import Iterator, Sequence
from datetime import date, timedelta
from random import Random

from paperglean.config import Settings
from paperglean.gate import profile_seed_ids
from paperglean.models import Bucket, Candidate, DecisionType, Paper, Path, PoolScore, Status
from paperglean.profile import Profile
from paperglean.store.db import Database
from paperglean.venues import VENUES, venue_id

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
        for venue in VENUES:
            quotas = {topic: quota[venue] for topic, quota in topics if quota.get(venue, 0) > 0}
            if quotas:
                yield Path.INTEREST, venue, f"interest.{venue}", quotas
    if profile.paths["explore"]:
        for venue in VENUES:
            quota = profile.quotas["explore"].get(venue, 0)
            if quota > 0:
                yield Path.EXPLORE, venue, f"explore.{venue}", {None: quota}


def select_candidates(
    db: Database, settings: Settings, profile: Profile, scores: Sequence[PoolScore],
    run_date: date, *, remaining: dict[str, int] | None = None,
) -> list[Candidate]:
    """Build disjoint in-memory queues in screening order."""
    score_by_id = {score.paper_id: score for score in scores}
    seed_ids = profile_seed_ids(db, profile)
    screened_ids = {row[0] for row in db.conn.execute("SELECT paper_id FROM screenings")}
    by_venue: dict[str, list[Paper]] = defaultdict(list)
    aged_out = []
    cutoff = run_date - timedelta(days=settings.arxiv_window_days)
    for paper in db.iter_papers(status=Status.EMBEDDED):
        if paper.id in seed_ids or paper.id in screened_ids:
            continue
        if paper.bucket == Bucket.ARXIV:
            if paper.paper_date < cutoff:
                aged_out.append(paper.id)
                continue
            if paper.paper_date > run_date:
                continue
        venue = venue_id(paper)
        if venue is not None:
            by_venue[venue].append(paper)
    with db.transaction():
        for paper_id in aged_out:
            db.set_status(paper_id, Status.AGED_OUT, "outside the arXiv window")

    candidates = []
    chosen = set()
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
            picks = _interest_picks(scored, score_by_id, limits, chosen)
        else:
            if VENUES[venue].bucket == Bucket.JOURNAL:
                papers.sort(key=lambda paper: (-paper.paper_date.toordinal(), paper.id))
            else:
                papers = _conference_exploration(papers, run_date)
            picks = ((paper, None) for paper in papers[:limits[None]])
        for position, (paper, topic) in enumerate(picks, start=1):
            score = score_by_id.get(paper.id)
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
            ))
    return candidates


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
