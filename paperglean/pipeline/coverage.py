"""Pure scoring and tier functions shared by the Interest and Explore paths."""

import math
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from random import Random
from typing import NamedTuple

import numpy as np
from scipy.stats import rankdata

from paperglean.models import DecisionType
from paperglean.select_settings import TIERS, SelectSettings

EPSILON = 1e-9
TAU_SAMPLE = 3000
KERNEL_ENTRIES = 4_000_000
# Decision bands of an edition, bottom to top: everything else (poster, untiered, none), then spotlight, then oral.
BANDS = ("base", "spotlight", "oral")
_BAND = {DecisionType.ORAL: "oral", DecisionType.SPOTLIGHT: "spotlight"}
# Pre-read quality of a venue without in-venue signal when `select.venue_quality` does not name it.
DEFAULT_VENUE_QUALITY = 0.5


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

    def cards_reaching(self, fraction: float) -> set[int]:
        """Cards that individually reach a fraction of tau for at least one universe row."""
        if self.tau <= 0 or not len(self.universe) or not self._rows:
            return set()
        threshold = self.tau * fraction
        chunk = _chunk_size(len(self.universe))
        found = set()
        for start in range(0, len(self._rows), chunk):
            rows = np.stack(self._rows[start:start + chunk])
            reaches = (rows @ self.universe.T).max(axis=1) >= threshold
            ids = self.covered[start:start + len(rows)]
            found.update(paper_id for paper_id, reaches_any in zip(ids, reaches, strict=True) if reaches_any)
        return found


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


def window_ranks(values: Sequence[float]) -> list[float]:
    """Mid-rank percentile of each value within the window: ties share their average rank, one value gets 0.5."""
    if not len(values):
        return []
    ranks = rankdata([round(float(value), 12) for value in values], method="average")
    return [float(rank) for rank in (ranks - 0.5) / len(values)]


class Pick(NamedTuple):
    """The chosen index in the drawn window, its score and the window ranks the score was made of."""

    index: int
    score: float
    diversity_rank: float
    quality_rank: float


def best(
    paper_ids: Sequence[int], diversity: Sequence[Diversity], quality: Sequence[float], config: SelectSettings,
) -> Pick:
    """The best paper in the drawn window.

    Coverage gain (or novelty, when the window fell back to it) and pre-read quality are each ranked within the
    window, and the score is `(1 - λ) * d_rank + λ * q_rank`. Diversity mode (λ 0) takes the highest gain, breaking
    ties by q; quality mode (λ 1) puts zero-gain papers last and breaks ties by d; weighted mode breaks score ties
    by raw q. The lower paper id decides last.
    """
    weight = config.quality_share
    d_ranks = window_ranks([1 - d.similarity if d.fallback else d.gain for d in diversity])
    q_ranks = window_ranks(quality)
    scores = [(1 - weight) * d + weight * q for d, q in zip(d_ranks, q_ranks, strict=True)]

    def order(index: int) -> tuple:
        d = diversity[index]
        if config.mode == "quality":
            return d.gain > EPSILON, round(scores[index], 12), round(d_ranks[index], 12), -paper_ids[index]
        return round(scores[index], 12), quality[index], -paper_ids[index]

    chosen = max(range(len(paper_ids)), key=order)
    return Pick(chosen, scores[chosen], d_ranks[chosen], q_ranks[chosen])


@dataclass(frozen=True)
class VenueFacts:
    paper_id: int
    venue: str | None
    year: int | None
    rating: float | None
    decision: str | None


def decision_band(decision: str | None) -> str:
    return _BAND.get(decision, "base")


@dataclass(frozen=True)
class Band:
    """One decision band of an edition: its percentile interval and how many of its papers have a rating."""

    lower: float
    width: float
    papers: int
    rated: int

    @property
    def upper(self) -> float:
        return self.lower + self.width

    def to_json(self) -> dict:
        return {"lower": round(self.lower, 4), "upper": round(self.upper, 4), "papers": self.papers,
                "rated": self.rated}


@dataclass(frozen=True)
class Edition:
    """The papers of one venue edition (venue, year) in the pool, stacked into decision bands."""

    venue: str | None
    year: int | None
    bands: dict[str, Band]
    signal: bool  # more than one band or any rating; without it, papers take the venue's quality


def _editions(pool: Sequence[VenueFacts]) -> dict[tuple, list[VenueFacts]]:
    editions: dict[tuple, list[VenueFacts]] = defaultdict(list)
    for facts in pool:
        editions[(facts.venue, facts.year)].append(facts)
    return editions


def _bands(papers: Sequence[VenueFacts]) -> dict[str, list[VenueFacts]]:
    bands: dict[str, list[VenueFacts]] = {}
    for band in BANDS:
        members = [facts for facts in papers if decision_band(facts.decision) == band]
        if members:
            bands[band] = members
    return bands


def edition_bands(pool: Sequence[VenueFacts]) -> list[Edition]:
    """Every edition in the pool with its band intervals, in (venue, year) order."""
    result = []
    for (venue, year), papers in sorted(_editions(pool).items(), key=lambda item: (str(item[0][0]), item[0][1] or 0)):
        bands, lower = {}, 0.0
        for band, members in _bands(papers).items():
            width = len(members) / len(papers)
            bands[band] = Band(lower, width, len(members), sum(facts.rating is not None for facts in members))
            lower += width
        signal = len(bands) > 1 or any(band.rated for band in bands.values())
        result.append(Edition(venue, year, bands, signal))
    return result


def edition_percentiles(pool: Sequence[VenueFacts], wanted: Collection[int] | None = None) -> dict[int, float]:
    """Each paper's estimated percentile within its venue edition, for editions with in-venue signal only.

    An edition stacks its decision bands from the bottom (everything else, spotlight, oral), each as wide as its share
    of the edition. Inside a band, rated papers spread by `rating_mean` mid-rank and unrated ones take its midpoint.
    `wanted` limits the result to some papers; the bands still count every paper of their edition.
    """
    result = {}
    for papers in _editions(pool).values():
        if wanted is not None and not any(facts.paper_id in wanted for facts in papers):
            continue
        bands = _bands(papers)
        rated = [facts for facts in papers if facts.rating is not None]
        if len(bands) < 2 and not rated:
            continue
        lower = 0.0
        for members in bands.values():
            width = len(members) / len(papers)
            ratings = [facts for facts in members if facts.rating is not None]
            ranks = rankdata([facts.rating for facts in ratings], method="average") if ratings else []
            spread = {facts.paper_id: lower + width * (rank - 0.5) / len(ratings)
                      for facts, rank in zip(ratings, ranks, strict=True)}
            for facts in members:
                if wanted is None or facts.paper_id in wanted:
                    result[facts.paper_id] = float(spread.get(facts.paper_id, lower + width / 2))
            lower += width
    return result


def pre_qualities(
    pool: Sequence[VenueFacts], wanted: Collection[int], venue_quality: Mapping[str, float] | None = None,
) -> dict[int, float]:
    """Each wanted paper's pre-read quality q on 0–1: its edition percentile, or its venue's quality when the edition
    has no in-venue signal (`select.venue_quality`, 0.5 for a venue it does not name)."""
    venue_quality = venue_quality or {}
    percentiles = edition_percentiles(pool, wanted)
    return {
        facts.paper_id: percentiles.get(facts.paper_id, venue_quality.get(facts.venue, DEFAULT_VENUE_QUALITY))
        for facts in pool if facts.paper_id in wanted
    }


def tier_windows(count: int, reach: Sequence[float], step: int) -> dict[str, int]:
    """Each tier's exclusive upper rank in the original Slot ranking."""
    # Round the configured decimal fractions up without adding a paper to an exact integer.
    high_reach, medium_reach = (math.ceil(Decimal(str(fraction)) * count) for fraction in reach)
    high = min(count, max(high_reach, step))
    medium = min(count, max(medium_reach, high + step))
    return {"high": high, "medium": medium, "low": count}


def interest_ranks(interest: Mapping[int, float], rng: Random) -> dict[int, int]:
    """Rank the Slot once, breaking Interest ties with its seeded shuffle."""
    ranked = sorted(interest)
    rng.shuffle(ranked)
    ranked.sort(key=interest.__getitem__, reverse=True)
    return {paper_id: rank for rank, paper_id in enumerate(ranked)}


def draw_tier(rng: Random, draws: Sequence[float]) -> str:
    return rng.choices(TIERS, weights=draws)[0]


def tier_candidates(
    pool: Sequence[int], ranks: Mapping[int, int], windows: Mapping[str, int], drawn: str,
) -> tuple[list[int], int]:
    """Remaining papers in the first available window and the drawn window's remaining size."""
    for tier in TIERS[TIERS.index(drawn):]:
        candidates = [paper_id for paper_id in pool if ranks[paper_id] < windows[tier]]
        if candidates:
            return candidates, len(candidates) if tier == drawn else 0
    return [], 0
