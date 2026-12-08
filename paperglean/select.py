"""The queues of a round (`quota_queues`) and the Explore path's candidates.

The Interest path does not pick candidates here: its loop screens each topic's unread Members one at a time, best
pick first (`screen_interest` in `paperglean/daily.py`). Explore still picks a few candidates per venue, screens them
and keeps those that pass.
"""

import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from random import Random

from paperglean.config import Settings
from paperglean.discovery import ExploreSelector, has_map
from paperglean.membership import MembershipModels, profile_seed_ids, topic_probabilities
from paperglean.models import Bucket, Candidate, DecisionType, Paper, Path, Status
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


@dataclass(frozen=True)
class RoundQuota:
    """The one queue an extra round fills instead of the profile's quotas (`daily --extra --quota`).

    An Interest quota applies to `topic`, or to each active topic when `topic` is None, as in the profile.
    """

    path: Path
    venue: str
    quota: int
    topic: str | None = None


_ROUND_QUOTA = re.compile(r"(interest|explore)\.([^=\s]+)=(\d+)")


def round_quota(value: str, topic: str | None, profile: Profile) -> RoundQuota:
    """Validate `--quota <interest|explore>.<venue>=N` and `--topic` against the venue registry and profile."""
    match = _ROUND_QUOTA.fullmatch(value)
    if match is None or int(match[3]) < 1:
        raise ValueError(f"--quota must be interest.<venue>=N or explore.<venue>=N with N >= 1, not {value!r}")
    path, venue, quota = Path(match[1]), match[2], int(match[3])
    spec = registry.get(venue)
    if spec is None:
        raise ValueError(f"Unknown venue in --quota: {venue!r}{registry.plugin_hint()}")
    if path == Path.EXPLORE:
        if spec.bucket == Bucket.FEED:
            raise ValueError(f"--quota explore.{venue}: {venue!r} is a daily feed, and feeds have no Explore queue")
        if topic is not None:
            raise ValueError("--topic applies only to an interest quota")
    else:
        active = [item.id for item in profile.active_topics]
        if not active:
            raise ValueError("--quota interest needs at least one active topic")
        if topic is not None and topic not in active:
            raise ValueError(f"--topic {topic!r} is not an active topic; active topics: {', '.join(active)}")
    return RoundQuota(path, venue, quota, topic)


def quota_queues(
    profile: Profile, only: RoundQuota | None = None,
) -> Iterator[tuple[Path, str, str, dict[str | None, int]]]:
    """Each queue's path, venue, name and quota per topic (None for Explore); `only` replaces the profile's."""
    if only is not None:
        if only.path == Path.INTEREST:
            topics = [only.topic] if only.topic else [topic.id for topic in profile.active_topics]
            yield Path.INTEREST, only.venue, f"interest.{only.venue}", dict.fromkeys(topics, only.quota)
        else:
            yield Path.EXPLORE, only.venue, f"explore.{only.venue}", {None: only.quota}
        return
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
    db: Database, settings: Settings, profile: Profile, run_date: date, *, remaining: dict[str, int] | None = None,
    only: RoundQuota | None = None, models: MembershipModels | None = None, members: frozenset[int] = frozenset(),
) -> list[Candidate]:
    """Build each Explore queue in screening order, for the profile's quotas or only `only`.

    Unscreened embedded papers of the queue's venue are eligible, except Seeds and the topics' `members` (they
    belong to the Interest path); feed papers age out of the recency window as before. `models` (the Membership
    Models) tell Explore's clusters which the topics already cover, and give each candidate its topics'
    membership probabilities.
    """
    from paperglean.read import age_out_feed_papers

    seed_ids = profile_seed_ids(db, profile)
    screened_ids = db.screened_paper_ids()
    age_out_feed_papers(db, settings, run_date, skip=set(seed_ids) | screened_ids)
    by_venue: dict[str, list[Paper]] = defaultdict(list)
    for paper in db.iter_papers(status=Status.EMBEDDED):
        if paper.id in seed_ids or paper.id in screened_ids or paper.id in members:
            continue
        if paper.bucket == Bucket.FEED and paper.paper_date > run_date:
            continue
        venue = venue_id(paper)
        if venue is not None:
            by_venue[venue].append(paper)

    candidates = []
    chosen = set()
    evidence = Evidence(db, profile, settings.embedding.space, settings.embedding.dimensions)
    queues = [queue for queue in quota_queues(profile, only) if queue[0] == Path.EXPLORE]
    explorer = ExploreSelector(db, settings, profile, run_date, models=models) if queues and has_map(db) else None
    for _, venue, queue, quotas in queues:
        limit = quotas[None] * settings.try_factor if remaining is None else remaining[slot_key(queue, None)]
        if not limit:
            continue
        papers = [paper for paper in by_venue[venue] if paper.id not in chosen]
        journal = registry.get(venue).bucket == Bucket.JOURNAL
        if journal:
            order = _journal_order
        else:
            papers = [paper for paper in papers if paper.decision_type in _EXPLORE_TIERS]
            order = _conference_order
        if explorer is not None:
            picks = [
                (paper, {"method": "cluster", "venue": venue, "cluster": cluster})
                for paper, cluster in explorer.picks(papers, limit, order)
            ]
        else:
            ordered = (
                sorted(papers, key=lambda paper: (*order(paper), paper.id))
                if journal else _conference_exploration(papers, run_date)
            )
            picks = [(paper, {"method": "random", "venue": venue}) for paper in ordered[:limit]]
        scores = topic_probabilities(db, settings, models, [paper.id for paper, _ in picks])
        for position, (paper, selection) in enumerate(picks, start=1):
            chosen.add(paper.id)
            score = scores.get(paper.id, {})
            if score:
                best = min(score, key=lambda topic: (-score[topic], topic))
                selection["topics"] = [{"id": best, "score": round(score[best], 4), "rank": None}]
            selection["neighbors"] = evidence.nearest(paper.id)
            candidates.append(Candidate(
                paper_id=paper.id,
                run_date=run_date,
                path=Path.EXPLORE,
                queue=queue,
                queue_topic=None,
                queue_pos=position,
                gate_score=max(score.values()) if score else None,
                topic_scores=score,
                gate_model_version=models.model_version if models is not None and score else None,
                selection=selection,
            ))
    return candidates


def _journal_order(paper: Paper) -> tuple:
    return (-paper.paper_date.toordinal(),)


def _conference_order(paper: Paper) -> tuple:
    return (-(paper.venue_year or paper.paper_date.year), _EXPLORE_TIERS[paper.decision_type])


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
