"""How the Interest loop picks the next unread Member of a topic to screen; pure functions (no database).

**Centring.** A topic's papers lie close together in the embedding space (the median cosine between two Members is
about 0.8), so raw cosine barely tells them apart. `centred` makes the vectors unit length, subtracts the mean of the
topic's Members and Seeds (the Seeds only anchor the mean), and makes them unit length again: centred, two Members'
cosine centres on 0 and a Member's nearest neighbour sits around 0.3 to 0.4. The kernel K(a, b) is the centred
cosine floored at 0.

**Coverage.** A topic's covered set S holds its cards of the last `select.window_days` days, from every venue; papers
that failed or were rejected are not in it. Member u is covered by min(tau, max over S of K(s, u)), and a candidate i
gains the capped facility-location gain

    gain(i) = sum over Members u of w_u * (min(tau, max over S + {i} of K(., u)) - min(tau, max over S of K(., u)))

with w_u the membership probability of u (`Coverage.gains`). Above `tau` a nearer card adds nothing, so one cluster
of similar papers cannot keep winning. When no candidate gains anything (S covers the whole topic up to `tau`), each
candidate scores 1 - max over S of K(i, s) instead: the one least like every card (`best`).

**Prior on quality.** The gain is multiplied by `pre_quality`, 0.6 to 1, what the venue says about a paper before it
is read: its review rating's percentile in its venue edition and its decision tier, or the tier alone where a venue
publishes no ratings, or a small recency bonus where it publishes neither.

**Tiers.** When the reader's Interest model ranks papers within a topic well enough, a slot ranks its unread Members by
Interest and cuts them into tiers (`interest_tiers`, sizes as Explore's tiers, `discovery.tier_sizes`); each pick
draws a tier (`draw_tier`) and takes the best-scoring Member in it.
"""

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from random import Random

import numpy as np
from scipy.stats import rankdata

from paperglean.discovery import FALLBACK, TIERS, tier_sizes
from paperglean.models import DecisionType

EPSILON = 1e-9
# Candidates whose kernel rows are computed at once; bounds memory for topics with thousands of Members.
CHUNK = 1024

# The prior on quality. A reviewed edition maps the rating percentile (and the decision tier, 30%) onto 0.6 to 1.
LOWEST_PRIOR = 0.6
RATING_SHARE = 0.7
RATED_TIER = {DecisionType.ORAL: 1.0, DecisionType.SPOTLIGHT: 0.5, DecisionType.POSTER: 0.0}
# A venue that publishes decisions but no ratings.
DECISION_PRIOR = {DecisionType.ORAL: 1.0, DecisionType.SPOTLIGHT: 0.85, DecisionType.POSTER: 0.65}
# A venue that publishes neither (feeds, journals): 0.8, plus up to 0.1 for the newest of its papers.
UNREVIEWED_PRIOR = 0.8
RECENCY_BONUS = 0.1


def _unit(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > EPSILON)


def centred(vectors: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """The rows of `vectors`, made unit length, moved by the mean of the unit rows of `anchor` and made unit length
    again. A row equal to the mean becomes zero, like nothing."""
    if not len(vectors):
        return np.zeros((0, np.asarray(anchor).shape[-1]))
    centre = _unit(anchor).mean(axis=0) if len(anchor) else 0.0
    return _unit(_unit(vectors) - centre)


class Coverage:
    """A topic's Members (centred rows and membership probabilities) and how well its covered set covers them."""

    def __init__(self, members: np.ndarray, weights: np.ndarray, tau: float):
        self.members = np.asarray(members, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.tau = tau
        self.cover = np.zeros(len(self.members))
        self.covered: list[int] = []
        self._rows: list[np.ndarray] = []

    def add(self, paper_id: int, row: np.ndarray) -> None:
        """Put a card in the covered set."""
        kernel = np.clip(self.members @ row, 0.0, None)
        self.cover = np.maximum(self.cover, np.minimum(self.tau, kernel))
        self.covered.append(paper_id)
        self._rows.append(np.asarray(row, dtype=np.float64))

    def gains(self, rows: np.ndarray) -> np.ndarray:
        """Each candidate row's capped facility-location gain over the covered set."""
        gains = np.zeros(len(rows))
        for start in range(0, len(rows), CHUNK):
            kernel = np.clip(rows[start:start + CHUNK] @ self.members.T, 0.0, None)
            gains[start:start + CHUNK] = (
                np.clip(np.minimum(self.tau, kernel) - self.cover, 0.0, None) @ self.weights
            )
        return gains

    def nearest(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For each candidate row, its kernel value with the nearest covered card and that card's index (-1 when
        nothing is covered)."""
        if not self._rows:
            return np.zeros(len(rows)), np.full(len(rows), -1)
        kernel = np.clip(rows @ np.stack(self._rows).T, 0.0, None)
        index = kernel.argmax(axis=1)
        return kernel[np.arange(len(rows)), index], index


@dataclass(frozen=True)
class Pick:
    """The candidate `best` chose and why."""

    paper_id: int
    gain: float
    fallback: bool  # the covered set saturates every candidate in reach: scored by 1 - nearest instead of the gain
    pre_quality: float
    score: float
    nearest: int | None  # the covered card nearest to it, if any
    similarity: float  # K with that card, 0 when there is none


def best(
    paper_ids: Sequence[int], rows: np.ndarray, pre_quality: Sequence[float], coverage: Coverage,
) -> Pick:
    """The candidate with the highest score: gain * pre_quality, or (1 - nearest) * pre_quality when no candidate
    gains anything. Ties go to the higher prior, then the lower paper id."""
    gains = coverage.gains(rows)
    similarity, index = coverage.nearest(rows)
    prior = np.asarray(pre_quality, dtype=np.float64)
    fallback = not bool((gains > EPSILON).any())
    scores = (1.0 - similarity) * prior if fallback else gains * prior
    chosen = max(range(len(paper_ids)), key=lambda row: (scores[row], prior[row], -paper_ids[row]))
    return Pick(
        paper_id=paper_ids[chosen], gain=float(gains[chosen]), fallback=fallback, pre_quality=float(prior[chosen]),
        score=float(scores[chosen]),
        nearest=coverage.covered[index[chosen]] if index[chosen] >= 0 else None,
        similarity=float(similarity[chosen]),
    )


@dataclass(frozen=True)
class VenueFacts:
    """What the venue says about a paper before it is read."""

    paper_id: int
    venue: str | None
    year: int | None
    rating: float | None
    decision: str | None
    paper_date: date


def _percentiles(values: Mapping[int, float]) -> dict[int, float]:
    """Each key's mid-rank percentile among `values` (ties share their average rank), in (0, 1)."""
    keys = list(values)
    ranks = rankdata([values[key] for key in keys], method="average")
    return {key: float((rank - 0.5) / len(keys)) for key, rank in zip(keys, ranks, strict=True)}


def pre_quality(*, rating_percentile: float | None, decision: str | None, recency: float) -> float:
    """The prior on quality, 0.6 to 1: from the rating percentile in its edition (with the decision tier) when there
    is a rating, else from the decision tier, else 0.8 plus up to 0.1 for recency (the date's percentile at its
    venue)."""
    if rating_percentile is not None:
        tier = RATED_TIER.get(decision)
        mix = rating_percentile if tier is None else RATING_SHARE * rating_percentile + (1 - RATING_SHARE) * tier
        return LOWEST_PRIOR + (1 - LOWEST_PRIOR) * mix
    if decision in DECISION_PRIOR:
        return DECISION_PRIOR[decision]
    return UNREVIEWED_PRIOR + RECENCY_BONUS * recency


def pre_qualities(pool: Sequence[VenueFacts], wanted: Collection[int]) -> dict[int, float]:
    """The prior of each paper in `wanted`, ranked against the whole `pool` (its edition's ratings, its venue's
    dates)."""
    ratings: dict[tuple, dict[int, float]] = defaultdict(dict)
    dates: dict[str | None, dict[int, float]] = defaultdict(dict)
    for facts in pool:
        if facts.rating is not None:
            ratings[(facts.venue, facts.year)][facts.paper_id] = facts.rating
        dates[facts.venue][facts.paper_id] = facts.paper_date.toordinal()
    rating_percentiles: dict[tuple, dict[int, float]] = {}
    date_percentiles: dict[str | None, dict[int, float]] = {}
    result = {}
    for facts in pool:
        if facts.paper_id not in wanted:
            continue
        rating = None
        if facts.rating is not None:
            edition = (facts.venue, facts.year)
            if edition not in rating_percentiles:
                rating_percentiles[edition] = _percentiles(ratings[edition])
            rating = rating_percentiles[edition][facts.paper_id]
        if facts.venue not in date_percentiles:
            date_percentiles[facts.venue] = _percentiles(dates[facts.venue])
        result[facts.paper_id] = pre_quality(
            rating_percentile=rating, decision=facts.decision, recency=date_percentiles[facts.venue][facts.paper_id],
        )
    return result

def interest_tiers(
    interest: Mapping[int, float], fractions: Sequence[float], shares: Sequence[float],
) -> dict[int, str]:
    """Each paper's tier: ranked by Interest (ties by paper id), cut by `discovery.tier_sizes`."""
    ranked = sorted(interest, key=lambda paper_id: (-interest[paper_id], paper_id))
    tiers, start = {}, 0
    for tier, size in zip(TIERS, tier_sizes(len(ranked), fractions, shares), strict=True):
        tiers.update(dict.fromkeys(ranked[start:start + size], tier))
        start += size
    return tiers


def draw_tier(rng: Random, shares: Sequence[float], present: Collection[str]) -> str | None:
    """Draw a tier with `shares`; a drawn tier that is not `present` passes the pick on (`discovery.FALLBACK`)."""
    if not present:
        return None
    draw, total, drawn = rng.random(), 0.0, TIERS[-1]
    for tier, share in zip(TIERS, shares, strict=True):
        total += share
        if draw < total:
            drawn = tier
            break
    return next(tier for tier in FALLBACK[drawn] if tier in present)
