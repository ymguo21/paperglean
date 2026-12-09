"""Read-only scoring for a run date, and the covered set advanced by the pick loop."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from functools import cached_property

import numpy as np

from paperglean.attributes.base import InterestScore, RunContext
from paperglean.attributes.interest import InterestModel
from paperglean.membership import topic_seed_ids
from paperglean.pipeline.coverage import (
    Coverage, Diversity, coverage_tau, diversity_scores, pre_qualities, unit,
)
from paperglean.select import venue_pool
from paperglean.venues import venue_id_for


def covering_cards(ctx: RunContext, *, read_only: bool = False) -> list[int]:
    days = ctx.settings.select.window_days
    after = ctx.run_date - timedelta(days=days) if days else None
    return ctx.db.covering_cards(after=after, until=ctx.run_date, read_only=read_only)


class Universe:
    """One coverage space with a fixed tau and initial maximum gain G."""

    def __init__(
        self, vectors: Mapping[int, np.ndarray], dimensions: int, centre: np.ndarray | float | None,
        ids: Sequence[int], weights: np.ndarray, percentile: float, initial: Sequence[int],
    ):
        self.vectors = vectors
        self.dimensions = dimensions
        self.centre = centre
        self.ids = ids
        rows = self.rows(ids)
        self.coverage = Coverage(rows, weights, coverage_tau(rows, percentile))
        self.extend(initial)
        self.initial_max = float(self.coverage.gains(rows).max(initial=0))

    def rows(self, ids: Sequence[int]) -> np.ndarray:
        if not len(ids):
            return np.empty((0, self.dimensions), dtype=np.float32)
        matrix = np.stack([self.vectors[paper_id] for paper_id in ids])
        return matrix if self.centre is None else unit(unit(matrix.astype(np.float64)) - self.centre)

    def extend(self, ids: Sequence[int]) -> None:
        embedded = [paper_id for paper_id in ids if paper_id in self.vectors]
        self.coverage.extend(embedded, self.rows(embedded))

    def scores(self, ids: Sequence[int]) -> list[Diversity]:
        return diversity_scores(self.rows(ids), self.coverage, self.initial_max)


class SelectionDiversity:
    """Build each universe once, with a shared covering set and optional per-universe initial snapshots."""

    def __init__(
        self, ctx: RunContext, extra_explore_venue: str | None = None, *,
        covering: Mapping[str | None, Sequence[int]] | None = None,
    ):
        self.ctx = ctx
        self._covering = covering if covering is not None else {}
        self.initial = self._covering[None] if None in self._covering else covering_cards(ctx)
        self.added: list[int] = []
        self._universes: dict[str | None, Universe] = {}
        self._venues = {venue for venue, quota in ctx.profile.quotas["explore"].items() if quota > 0}
        if extra_explore_venue is not None:
            self._venues.add(extra_explore_venue)

    @cached_property
    def membership(self) -> dict[int, str]:
        return {paper_id: topic for topic, members in self.ctx.members.items() for paper_id in members}

    @cached_property
    def _seeds(self) -> dict[str, frozenset[int]]:
        return topic_seed_ids(self.ctx.db, self.ctx.profile)

    def universe(self, topic_id: str | None) -> Universe:
        if topic_id not in self._universes:
            self._universes[topic_id] = self._build(topic_id)
        return self._universes[topic_id]

    def _build(self, topic_id: str | None) -> Universe:
        if topic_id is None:
            vectors = self.ctx.pool_rows
            ids = [
                row["id"] for row in self.ctx.db.venue_facts()
                if row["id"] in vectors and row["id"] not in self.membership
                and venue_id_for(row["bucket"], row["venue"]) in self._venues
            ]
            weights = np.ones(len(ids), dtype=np.float32)
            centre = None
        else:
            vectors = self.ctx.vectors
            members = self.ctx.members.get(topic_id, {})
            ids = sorted(paper_id for paper_id in members if paper_id in vectors)
            weights = np.array([members[paper_id] for paper_id in ids])
            anchor = ids + sorted(self._seeds.get(topic_id, frozenset()) & vectors.keys())
            anchor_rows = np.array([vectors[paper_id] for paper_id in anchor], dtype=np.float64)
            centre = unit(anchor_rows).mean(axis=0) if anchor else 0.0
        universe = Universe(
            vectors, self.ctx.settings.embedding.dimensions, centre, ids, weights,
            self.ctx.settings.select.tau_percentile, self._covering.get(topic_id, self.initial),
        )
        universe.extend(self.added)
        return universe

    def add(self, paper_id: int) -> None:
        """Add a new Card to the shared S and update any universes already built."""
        self.added.append(paper_id)
        for universe in self._universes.values():
            universe.extend([paper_id])

    @property
    def covered_count(self) -> int:
        return len(self.initial) + len(self.added)


def pre_read_quality(ctx: RunContext, paper_ids: Sequence[int]) -> dict[int, float]:
    """Each paper's q: its edition percentile, or its venue's quality for an edition without in-venue signal."""
    return pre_qualities(venue_pool(ctx.db), set(paper_ids), ctx.settings.select.venue_quality)


@dataclass(frozen=True)
class PaperScores:
    interest: InterestScore
    diversity: Diversity | None
    pre_quality: float | None


def paper_scores(ctx: RunContext, paper_ids: Sequence[int]) -> dict[int, PaperScores]:
    """Score paper ids against the run date's feedback, covered set and current Membership snapshot.

    With no embedding, d is unavailable and I uses the prior alone. An unknown paper id also has no q.
    Diversity fallback is evaluated over the requested, embedded papers of each universe. There is no drawn window
    here, so these are the raw d and q; the pick loop's window ranks and rank-based score (`coverage.best`) are not
    computed.
    """
    coverage = SelectionDiversity(ctx)
    interest = InterestModel.from_context(ctx)
    quality = pre_read_quality(ctx, paper_ids)
    groups = defaultdict(list)
    for paper_id in dict.fromkeys(paper_ids):
        groups[coverage.membership.get(paper_id)].append(paper_id)
    result = {}
    for topic_id, ids in groups.items():
        interest_scores = interest.scores(ids, topic_id)
        embedded = [paper_id for paper_id in ids if paper_id in ctx.vectors]
        diversity = dict(zip(embedded, coverage.universe(topic_id).scores(embedded), strict=True)) if embedded else {}
        result.update({
            paper_id: PaperScores(interest_scores[paper_id], diversity.get(paper_id), quality.get(paper_id))
            for paper_id in ids
        })
    return result
