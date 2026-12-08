"""Pure scoring and tier functions shared by the Interest and Explore paths."""

import math
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from random import Random

import numpy as np
from scipy.stats import rankdata

from paperglean.models import DecisionType
from paperglean.select_settings import TIERS, SelectSettings

EPSILON = 1e-9
TAU_SAMPLE = 3000
KERNEL_ENTRIES = 4_000_000
FALLBACK = {"high": ("high", "medium", "low"), "medium": ("medium", "high", "low"), "low": ("low", "medium", "high")}
RATED_TIER = {DecisionType.ORAL: 1.0, DecisionType.SPOTLIGHT: 0.5, DecisionType.POSTER: 0.0}
DECISION_PRIOR = {DecisionType.ORAL: 1.0, DecisionType.SPOTLIGHT: 0.625, DecisionType.POSTER: 0.125}


def unit(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix, dtype=norms.dtype), where=norms > EPSILON)


def centred(vectors: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Unit rows moved by the mean unit anchor row and made unit length again."""
    rows = unit(vectors)
    anchor_rows = rows if anchor is vectors else unit(anchor)
    centre = anchor_rows.mean(axis=0, dtype=np.float64).astype(rows.dtype) if len(anchor_rows) else 0.0
    return unit(rows - centre)


def _chunk_size(columns: int) -> int:
    return max(1, min(1024, KERNEL_ENTRIES // max(columns, 1)))


def coverage_tau(rows: np.ndarray, percentile: float) -> float:
    """Percentile of each sampled row's largest K to another row in the universe."""
    if len(rows) < 2:
        return 0.0
    sample = np.arange(len(rows)) if len(rows) <= TAU_SAMPLE else np.random.default_rng(0).choice(
        len(rows), TAU_SAMPLE, replace=False,
    )
    nearest = np.empty(len(sample))
    chunk = _chunk_size(len(rows))
    for start in range(0, len(sample), chunk):
        ids = sample[start:start + chunk]
        kernel = rows[ids] @ rows.T
        kernel[np.arange(len(ids)), ids] = 0
        nearest[start:start + len(ids)] = np.clip(kernel.max(axis=1), 0, 1)
    return float(np.percentile(nearest, percentile))


class Coverage:
    """A universe's centred rows, weights and capped similarity to its covered set S."""

    def __init__(self, universe: np.ndarray, weights: np.ndarray, tau: float):
        self.universe = universe
        self.weights = weights
        self.tau = tau
        self.cover = np.zeros(len(universe), dtype=universe.dtype)
        self.covered: list[int] = []
        self._rows: list[np.ndarray] = []

    def add(self, paper_id: int, row: np.ndarray) -> None:
        self.extend([paper_id], row[None, :])

    def extend(self, paper_ids: Sequence[int], rows: np.ndarray) -> None:
        """Map more Cards into S, in chunks when loading its initial window."""
        chunk = _chunk_size(len(self.universe))
        for start in range(0, len(rows), chunk):
            kernel = np.clip(rows[start:start + chunk] @ self.universe.T, 0, self.tau)
            np.maximum(self.cover, kernel.max(axis=0), out=self.cover)
        self.covered.extend(paper_ids)
        self._rows.extend(rows)

    def gains(self, rows: np.ndarray) -> np.ndarray:
        """Capped facility-location gain for each row."""
        gains = np.empty(len(rows))
        chunk = _chunk_size(len(self.universe))
        for start in range(0, len(rows), chunk):
            kernel = rows[start:start + chunk] @ self.universe.T
            np.minimum(kernel, self.tau, out=kernel)
            kernel -= self.cover
            np.maximum(kernel, 0, out=kernel)
            gains[start:start + chunk] = kernel @ self.weights
        return gains

    def nearest(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each row's maximum K to a Card and that Card's index (-1 for an empty S)."""
        if not self._rows:
            return np.zeros(len(rows)), np.full(len(rows), -1)
        similarity, index = np.empty(len(rows)), np.empty(len(rows), dtype=int)
        covered = np.stack(self._rows)
        chunk = _chunk_size(len(covered))
        for start in range(0, len(rows), chunk):
            kernel = np.clip(rows[start:start + chunk] @ covered.T, 0, 1)
            nearest = kernel.argmax(axis=1)
            subset = slice(start, start + len(nearest))
            similarity[subset] = kernel[np.arange(len(nearest)), nearest]
            index[subset] = nearest
        return similarity, index


@dataclass(frozen=True)
class Diversity:
    value: float
    gain: float
    fallback: bool
    nearest: int | None
    similarity: float


def diversity_scores(rows: np.ndarray, coverage: Coverage, initial_max: float) -> list[Diversity]:
    """Normalise gains by the run's initial maximum G, or novelty by this tier's maximum."""
    gains = coverage.gains(rows)
    similarity, indices = coverage.nearest(rows)
    fallback = not bool((gains > EPSILON).any())
    values = 1 - similarity if fallback else gains
    scale = values.max(initial=0) if fallback else initial_max
    normalised = np.clip(values / scale, 0, 1) if scale > EPSILON else np.zeros(len(rows))
    return [
        Diversity(float(value), float(gain), fallback,
                  coverage.covered[index] if index >= 0 else None, float(sim))
        for value, gain, index, sim in zip(normalised, gains, indices, similarity, strict=True)
    ]


def best(
    paper_ids: Sequence[int], diversity: Sequence[Diversity], quality: Sequence[float], config: SelectSettings,
) -> tuple[int, float]:
    """Index and score of the best paper in the drawn tier."""
    weight = config.quality_share
    scores = [(1 - weight) * d.value + weight * q for d, q in zip(diversity, quality, strict=True)]

    def order(index: int) -> tuple:
        d = diversity[index]
        if config.mode == "quality":
            return d.gain > EPSILON, scores[index], round(d.value, 12), -paper_ids[index]
        return round(scores[index], 12), quality[index], -paper_ids[index]

    chosen = max(range(len(paper_ids)), key=order)
    return chosen, scores[chosen]


@dataclass(frozen=True)
class VenueFacts:
    paper_id: int
    venue: str | None
    year: int | None
    rating: float | None
    decision: str | None


def pre_quality(*, rating_percentile: float | None, decision: str | None) -> float:
    """Pre-read quality q, on 0–1."""
    if rating_percentile is None:
        return DECISION_PRIOR.get(decision, 0.5)
    tier = RATED_TIER.get(decision)
    return rating_percentile if tier is None else 0.7 * rating_percentile + 0.3 * tier


def pre_qualities(pool: Sequence[VenueFacts], wanted: Collection[int]) -> dict[int, float]:
    """Each wanted paper's q, with rating mid-ranks computed over its whole venue edition."""
    ratings: dict[tuple, dict[int, float]] = defaultdict(dict)
    for facts in pool:
        if facts.rating is not None:
            ratings[(facts.venue, facts.year)][facts.paper_id] = facts.rating
    percentiles = {}
    result = {}
    for facts in pool:
        if facts.paper_id not in wanted:
            continue
        rating = None
        if facts.rating is not None:
            edition = (facts.venue, facts.year)
            if edition not in percentiles:
                values = ratings[edition]
                ranks = rankdata(list(values.values()), method="average")
                percentiles[edition] = dict(zip(values, (ranks - 0.5) / len(values), strict=True))
            rating = float(percentiles[edition][facts.paper_id])
        result[facts.paper_id] = pre_quality(rating_percentile=rating, decision=facts.decision)
    return result


def tier_chances(sizes: Sequence[int], shares: Sequence[float]) -> tuple[float | None, ...]:
    """Each tier's per-paper chance, including shares passed on by empty tiers."""
    present = {tier for tier, size in zip(TIERS, sizes, strict=True) if size}
    totals = dict.fromkeys(TIERS, 0.0)
    for tier, share in zip(TIERS, shares, strict=True):
        target = next((other for other in FALLBACK[tier] if other in present), None)
        if target is not None:
            totals[target] += share
    return tuple(totals[tier] / size if size else None for tier, size in zip(TIERS, sizes, strict=True))


def tier_sizes(count: int, fractions: Sequence[float], shares: Sequence[float], minimum: int = 0) -> tuple[int, int, int]:
    """Round the fractions, fix inversions from rounding, and fill the high and medium minimum in order."""
    if not count:
        return 0, 0, 0
    high = max(1, math.floor(fractions[0] * count + 0.5 + EPSILON))
    upper = math.floor(sum(fractions[:2]) * count + 0.5 + EPSILON)
    upper = max(high, upper)
    sizes = [high, upper - high, count - upper]
    while True:
        chances = tier_chances(sizes, shares)
        present = [index for index, size in enumerate(sizes) if size]
        wrong = next((above for above, below in pairwise(present) if chances[above] <= chances[below]), None)
        if wrong is None:
            break
        sizes[wrong] -= 1
        sizes[wrong + 1] += 1
    high = max(sizes[0], min(minimum, count))
    medium = min(count - high, max(sizes[1], minimum))
    return high, medium, count - high - medium


def interest_tiers(
    interest: Mapping[int, float], fractions: Sequence[float], shares: Sequence[float], minimum: int, rng: Random,
) -> dict[int, str]:
    """Assign papers to tiers once per Slot, breaking Interest ties by a seeded draw."""
    ranked = sorted(interest)
    rng.shuffle(ranked)
    ranked.sort(key=interest.__getitem__, reverse=True)
    tiers, start = {}, 0
    for tier, size in zip(TIERS, tier_sizes(len(ranked), fractions, shares, minimum), strict=True):
        tiers.update(dict.fromkeys(ranked[start:start + size], tier))
        start += size
    return tiers


def draw_tier(rng: Random, shares: Sequence[float], present: Collection[str]) -> str | None:
    if not present:
        return None
    draw, total, drawn = rng.random(), 0.0, TIERS[-1]
    for tier, share in zip(TIERS, shares, strict=True):
        total += share
        if draw < total:
            drawn = tier
            break
    return next(tier for tier in FALLBACK[drawn] if tier in present)
