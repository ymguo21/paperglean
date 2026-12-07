"""Select and order the interest and exploration candidate queues."""

import re
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from random import Random
from typing import Any

from paperglean.config import Settings
from paperglean.discovery import ExploreSelector, has_map
from paperglean.facets import TopicFacets, recent_cards
from paperglean.gate import GateModels, profile_seed_ids
from paperglean.pipeline.facets import FacetAllocator, allocation_weights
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
    db: Database, settings: Settings, profile: Profile, scores: Sequence[PoolScore],
    run_date: date, *, remaining: dict[str, int] | None = None, only: RoundQuota | None = None,
    models: GateModels | None = None, facets: dict[str, TopicFacets] | None = None,
    exhausted: set[str] | None = None, facet_factors: dict[str, dict[int, float]] | None = None,
) -> list[Candidate]:
    """Build disjoint in-memory queues in screening order, for the profile's quotas or only `only`.

    `models` sort Explore's clusters by interest share. With a topic's `facets`, its Interest picks choose a facet
    first and then that facet's best member paper (`_FacetPicker`), and never a paper outside the topic: a slot
    whose venue has no member paper left gets no further candidates, and its slot key is added to `exhausted`.
    A topic without facets (no usable membership boundary) follows its score. `facet_factors` scale a topic's facet
    weights for saturation and rest (`paperglean/insights.py`); a facet at 0 rests and takes no picks.
    """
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
    queues = list(quota_queues(profile, only))
    pickers = {
        topic_id: _FacetPicker(
            db, settings, topic_facets, run_date, factors=(facet_factors or {}).get(topic_id), reachable={
            paper.id
            for path, venue, _, quotas in queues if path == Path.INTEREST and topic_id in quotas
            for paper in by_venue[venue] if paper.id in score_by_id
        })
        for topic_id, topic_facets in (facets or {}).items()
        if any(path == Path.INTEREST and topic_id in quotas for path, _, _, quotas in queues)
    }
    explorer = (
        ExploreSelector(db, settings, profile, run_date, models=models)
        if any(path == Path.EXPLORE for path, *_ in queues) and has_map(db) else None
    )
    for path, venue, queue, quotas in queues:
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
                (paper, topic, _interest_selection(venue, len(scored), score_by_id[paper.id], topic, ranks, facet))
                for paper, topic, facet in _interest_picks(
                    scored, score_by_id, limits, chosen, pickers, quotas,
                    ran_out=lambda topic, queue=queue: exhausted.add(slot_key(queue, topic))
                    if exhausted is not None else None,
                )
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
    facet: dict[str, Any] | None = None,
) -> dict[str, Any]:
    selection = {
        "method": "interest", "venue": venue, "pool": pool, "topics": _top_topics(score, topic, ranks, limit=2),
    }
    if facet is not None:
        selection["facet"] = facet
    return selection


class _FacetPicker:
    """One topic's Interest picks across the venues of a run: a facet first, then its best available paper.

    The facet comes from a `FacetAllocator` shared by every venue of the run, so picks made for one venue count
    against their facet in the next, and the topic's cards of the last `facets.recent_days` days count from the
    start. Spare candidates for the try budget follow the same allocation. When no facet has an available member
    paper in the venue, the slot ends: a topic with a membership boundary never takes a paper outside it.
    """

    def __init__(
        self, db: Database, settings: Settings, facets: TopicFacets, run_date: date, *, reachable: set[int],
        factors: dict[int, float] | None = None,
    ):
        """`reachable` holds the papers of every venue whose Interest queue this run fills for the topic; their
        facets are the ones an exploration pick can aim at."""
        self.db, self.settings, self.facets = db, settings, facets
        recent = recent_cards(db, settings, facets, run_date)
        self.factors = factors or {}
        weights = allocation_weights(facets.mass, facets.declared, settings.facets.mass_exponent)
        weights = {facet: weight * self.factors.get(facet, 1.0) for facet, weight in weights.items()}
        resting = frozenset(facet for facet, factor in self.factors.items() if factor == 0)
        self.allocator = FacetAllocator(
            facets.mass, recent.shown, settings.facets.explore_share, recent.picked, recent.explored,
            reachable=frozenset(
                facets.facet_of[paper_id] for paper_id in reachable if paper_id in facets.facet_of
            ) - resting,
            weights=weights, blocked=resting,
        )
        total = sum(weights.values())
        self.share = {facet: weight / total if total else 0.0 for facet, weight in weights.items()}

    def venue(self, ranked: list[Paper], cards: int):
        """A function that returns the next pick from `ranked` (best first) and its facet evidence, or None.

        The first `cards` picks are the ones the slot expects to show, and count as shown for the rest of the run.
        Later picks are spares, screened only when an earlier pick fails; they follow a copy of the allocation,
        so they spread over facets as well but do not count against their facets in the next venue.
        """
        groups: dict[int, deque[Paper]] = defaultdict(deque)
        for paper in ranked:
            if (facet := self.facets.facet_of.get(paper.id)) is not None:
                groups[facet].append(paper)
        taken = 0
        spares: FacetAllocator | None = None

        def take(chosen: set[int]) -> tuple[Paper, dict[str, Any]] | None:
            nonlocal taken, spares
            for queue in groups.values():
                while queue and queue[0].id in chosen:
                    queue.popleft()
            if taken >= cards and spares is None:
                spares = self.allocator.copy()
            allocator = self.allocator if spares is None else spares
            taken += 1
            choice = allocator.choose(facet for facet, queue in groups.items() if queue)
            if choice is None:
                return None
            facet, explore = choice
            info = {
                "id": facet, "member": True, "share": round(self.share[facet], 3),
                "recent": allocator.shown[facet], "explore": explore,
            }
            if facet in self.facets.declared:
                info["declared"] = self.facets.declared[facet]
            if self.factors:
                info["weight_factor"] = self.factors.get(facet, 1.0)
            allocator.record(facet, explore)
            return groups[facet].popleft(), info

        return take


def _interest_picks(
    papers: list[Paper], scores: dict[int, PoolScore],
    limits: dict[str | None, int], chosen: set[int], pickers: dict[str, _FacetPicker] | None = None,
    quotas: dict[str | None, int] | None = None, ran_out: Callable[[str | None], None] | None = None,
) -> Iterator[tuple[Paper, str | None, dict[str, Any] | None]]:
    """Take turns over the venue's topic slots, one pick per turn, until each slot has its limit or runs out.

    A slot's first `quotas[topic]` picks are the ones it expects to show (see `_FacetPicker.venue`). `ran_out` is
    called with the topic of a faceted slot that ran out of member papers before its limit.
    """
    slots = deque()
    for topic, limit in limits.items():
        if not limit:
            continue
        ranked = sorted(papers, key=lambda paper: (-scores[paper.id].topic_scores[topic], paper.id))
        picker = (pickers or {}).get(topic)
        take = picker.venue(ranked, (quotas or {}).get(topic, limit)) if picker is not None else _by_score(ranked)
        slots.append((topic, limit, take, picker is not None))
    while slots:
        topic, limit, take, faceted = slots.popleft()
        found = take(chosen)
        if found is None:
            if faceted and ran_out is not None:
                ran_out(topic)
            continue
        paper, facet = found
        chosen.add(paper.id)
        yield paper, topic, facet
        if limit > 1:
            slots.append((topic, limit - 1, take, faceted))


def _by_score(ranked: list[Paper]):
    """A function that returns the next paper of `ranked` not yet chosen, with no facet evidence."""
    rest = iter(ranked)

    def take(chosen: set[int]) -> tuple[Paper, None] | None:
        paper = next((paper for paper in rest if paper.id not in chosen), None)
        return None if paper is None else (paper, None)

    return take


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
