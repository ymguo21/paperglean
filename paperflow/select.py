"""Select and order the interest and exploration candidate queues."""

from collections import defaultdict
from collections.abc import Sequence
from datetime import date, timedelta
from random import Random

from paperflow.config import Settings
from paperflow.gate import profile_seed_ids
from paperflow.models import Bucket, Candidate, DecisionType, Paper, Path, PoolScore, Queue, Status
from paperflow.profile import Profile
from paperflow.store.db import Database

_EXPLORE_TIERS = {
    DecisionType.ORAL: 0,
    DecisionType.UNTIERED: 0,
    DecisionType.SPOTLIGHT: 1,
}
def select_candidates(
    db: Database, settings: Settings, profile: Profile, scores: Sequence[PoolScore],
    run_date: date, *, remaining: dict[Queue, int] | None = None,
) -> list[Candidate]:
    """Build disjoint in-memory queues in screening order."""
    score_by_id = {score.paper_id: score for score in scores}
    seed_ids = profile_seed_ids(db, profile)
    by_bucket: dict[Bucket, list[Paper]] = defaultdict(list)
    cutoff = run_date - timedelta(days=settings.arxiv_window_days)
    for paper in db.iter_papers(status=Status.EMBEDDED):
        if paper.id not in score_by_id or paper.id in seed_ids:
            continue
        if paper.bucket == Bucket.ARXIV and not cutoff <= paper.paper_date <= run_date:
            continue
        by_bucket[paper.bucket].append(paper)

    candidates = []
    chosen = set()
    for queue in Queue:
        path_value, bucket_value = queue.split(".")
        path = Path(path_value)
        bucket = Bucket(bucket_value)
        papers = [paper for paper in by_bucket[bucket] if paper.id not in chosen]
        quota = profile.quotas[path][bucket]
        if path == Path.INTEREST:
            papers.sort(key=lambda paper: (-score_by_id[paper.id].gate_score, paper.id))
        elif bucket == Bucket.JOURNAL:
            papers.sort(key=lambda paper: (-paper.paper_date.toordinal(), paper.id))
        else:
            papers = _conference_exploration(papers, run_date)

        limit = quota * settings.try_factor if remaining is None else remaining[queue]
        for position, paper in enumerate(papers[:limit], start=1):
            score = score_by_id[paper.id]
            chosen.add(paper.id)
            candidates.append(Candidate(
                paper_id=paper.id,
                run_date=run_date,
                path=path,
                queue=queue,
                queue_pos=position,
                gate_score=score.gate_score,
                topic_scores=score.topic_scores,
                gate_model_version=score.gate_model_version,
            ))
    return candidates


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
