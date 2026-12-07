"""Facets of a topic and how the Interest queue spreads its picks over them; pure functions, no database.

The interest gate decides whether a paper belongs to a topic. Among the papers that belong, the queue picks a
facet first and then that facet's best paper, so one dense part of a topic cannot fill its every card.
`paperglean/facets.py` stores the facets and feeds these functions.
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

# A paper belongs to a topic when its membership model scores it at least this. Measured on a real multi-topic
# profile: at 0.5 about 90% of the members of the collapsed topic mention it in their title or abstract, at 0.4
# about 80% and at 0.3 about 40%, and a looser membership let facet allocation reach into neighbouring topics.
MEMBER_PROBABILITY = 0.5
# A membership model whose scores (logits) over the pool span less than this separates nothing.
SEPARATION = 1e-6
# A rebuilt facet keeps an old facet's id when at least this share of the smaller one's members are shared.
MATCH_OVERLAP = 0.5


def member_rows(logits: np.ndarray) -> np.ndarray:
    """Indices of the papers whose membership logit reaches `MEMBER_PROBABILITY`.

    Scores that are all alike (a model trained without negatives, or on identical vectors) separate nothing, so
    there are no members; comparing such scores with the threshold would depend on rounding.
    """
    if not len(logits) or np.ptp(logits) < SEPARATION:
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(logits >= np.log(MEMBER_PROBABILITY / (1 - MEMBER_PROBABILITY)))


def seed_closeness(seed_groups: Sequence[np.ndarray]) -> list[dict[int, int]]:
    """For each declared facet, how many of its seeds sit closer to another facet's anchor than to their own.

    A seed's own anchor is the mean of its facet's other seeds, so a seed does not count toward itself; another
    facet's anchor is the mean of all its seeds. A one-seed facet has no own anchor and reports nothing.
    """
    groups = [normalize(np.asarray(group, dtype=np.float64)) for group in seed_groups]
    anchors = normalize(np.stack([group.mean(axis=0) for group in groups]))
    result = []
    for index, group in enumerate(groups):
        closer: Counter[int] = Counter()
        if len(group) >= 2:
            total = group.sum(axis=0)
            for seed in group:
                own = seed @ normalize(total - seed)
                similarity = anchors @ seed
                similarity[index] = -np.inf
                other = int(similarity.argmax())
                if len(groups) > 1 and similarity[other] > own:
                    closer[other] += 1
        result.append(dict(closer))
    return result


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def facet_count(members: int, max_facets: int, min_members: int) -> int:
    """How many facets `members` papers make: at most `max_facets`, each with about `min_members` or more."""
    return max(1, min(max_facets, members // max(1, min_members)))


def cluster_members(vectors: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Group member vectors into `count` facets; returns (unit centroids, each member's facet index).

    Members join their most similar centroid, the rule new papers follow later, and empty facets are dropped.
    Deterministic for the same vectors in the same order.
    """
    unit = normalize(np.asarray(vectors, dtype=np.float64))
    if count <= 1 or len(unit) <= count:
        centroids = normalize(unit.mean(axis=0, keepdims=True))
        return centroids, np.zeros(len(unit), dtype=np.int64)
    labels = KMeans(count, random_state=0, n_init=10).fit_predict(unit)
    groups = [unit[labels == label] for label in range(count) if (labels == label).any()]
    centroids = normalize(np.stack([group.mean(axis=0) for group in groups]))
    assigned = (unit @ centroids.T).argmax(axis=1)
    kept = np.unique(assigned)
    return centroids[kept], np.searchsorted(kept, assigned)


def assign(vectors: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Each vector's most similar centroid, by index."""
    if not len(vectors):
        return np.empty(0, dtype=np.int64)
    return (normalize(np.asarray(vectors, dtype=np.float64)) @ centroids.T).argmax(axis=1)


def seed_radius(seeds: np.ndarray) -> float | None:
    """How close a declared facet's seeds sit to one another: the lowest cosine of a seed to the mean of the others.

    None for a single seed, which has no others to compare with.
    """
    unit = normalize(np.asarray(seeds, dtype=np.float64))
    if len(unit) < 2:
        return None
    total = unit.sum(axis=0)
    return float(min(unit[index] @ normalize(total - unit[index]) for index in range(len(unit))))


@dataclass(frozen=True)
class AnchoredFacets:
    """Facets built around declared anchors: declared first (in the order given), then discovered ones.

    `centroids` are unit vectors, `labels` give each member's facet index, and `claimed` each member's declared
    facet index when a declared facet claimed it, else -1.
    """

    centroids: np.ndarray
    labels: np.ndarray
    claimed: np.ndarray
    declared: int


def anchor_facets(
    members: np.ndarray, seed_groups: Sequence[np.ndarray], max_facets: int, min_members: int,
) -> AnchoredFacets:
    """Group a topic's member vectors around its declared facets and discover facets among the rest.

    Each declared facet's anchor is the mean of its seeds. A member is *claimed* by the nearest anchor when it is at
    least as close to it as that facet's seeds are to one another (`seed_radius`; a one-seed facet uses the median
    radius of the others, or claims every member nearest to it when no facet has two seeds). The members no
    declared facet claims are clustered into discovered facets, up to `max_facets` facets in all and about
    `min_members` members each; too few of them for one facet join their nearest declared facet. Each declared
    centroid is then the mean of its seeds and claimed members, and every member goes to its nearest centroid,
    the rule later papers follow. A declared facet always exists, even when it claims nothing.
    """
    unit = normalize(np.asarray(members, dtype=np.float64))
    groups = [normalize(np.asarray(group, dtype=np.float64)) for group in seed_groups]
    anchors = normalize(np.stack([group.mean(axis=0) for group in groups]))
    radii = [seed_radius(group) for group in groups]
    known = [radius for radius in radii if radius is not None]
    fallback = float(np.median(known)) if known else -1.0
    radii = np.array([fallback if radius is None else radius for radius in radii])
    nearest = (unit @ anchors.T).argmax(axis=1) if len(unit) else np.empty(0, dtype=np.int64)
    closeness = (unit @ anchors.T)[np.arange(len(unit)), nearest] if len(unit) else np.empty(0)
    claimed = np.where(closeness >= radii[nearest] - 1e-9, nearest, -1)
    rest = np.flatnonzero(claimed < 0)
    room = max_facets - len(groups)
    discovered = np.empty((0, unit.shape[1] if unit.ndim == 2 else anchors.shape[1]))
    if room > 0 and len(rest) >= min_members:
        discovered, _ = cluster_members(unit[rest], facet_count(len(rest), room, min_members))
    declared = normalize(np.stack([
        np.concatenate([group, unit[claimed == index]]).mean(axis=0) for index, group in enumerate(groups)
    ]))
    centroids = np.concatenate([declared, discovered]) if len(discovered) else declared
    labels = assign(unit, centroids) if len(unit) else np.empty(0, dtype=np.int64)
    return AnchoredFacets(centroids, labels, claimed, len(groups))


def allocation_weights(
    mass: Mapping[int, float], declared: Iterable[int], exponent: float,
) -> dict[int, float]:
    """How much each facet counts in the allocation: its mass, or `mass ** exponent` in a topic that declares facets.

    Without declared facets the allocation stays proportional: the small facets at a topic's edge are mostly
    neighbouring topics, and flattening toward them cost precision. A topic that declares facets has most of its
    sub-areas anchored by seeds, and flattening (0: every facet equal, 1: by mass) moves picks from its largest
    facets toward its declared ones; the total weight is kept.
    """
    weights = {facet: float(value) for facet, value in mass.items()}
    if not any(facet in mass for facet in declared) or exponent == 1:
        return weights
    powered = {facet: value ** exponent if value > 0 else 0.0 for facet, value in weights.items()}
    scale = sum(weights.values()) / sum(powered.values()) if sum(powered.values()) else 0.0
    return {facet: value * scale for facet, value in powered.items()}


def match_facets(
    new_members: np.ndarray, old_members: np.ndarray, new_count: int, old_ids: Sequence[int],
) -> list[int | None]:
    """The old facet id each new facet continues, or None for a facet that is new.

    `new_members` and `old_members` give, for the same member papers, their facet index under the new and the old
    centroids. Facets are paired to maximize shared members (Hungarian), and a pair counts when the shared members
    are at least `MATCH_OVERLAP` of the smaller facet. Overlap of members works where centroid similarity would not:
    every facet of a topic is close to every other in embedding space.
    """
    matched: list[int | None] = [None] * new_count
    if not len(old_ids) or not len(new_members):
        return matched
    overlap = np.zeros((new_count, len(old_ids)), dtype=np.int64)
    np.add.at(overlap, (new_members, old_members), 1)
    new_sizes = np.bincount(new_members, minlength=new_count)
    old_sizes = np.bincount(old_members, minlength=len(old_ids))
    for new, old in zip(*linear_sum_assignment(-overlap), strict=True):
        smaller = min(new_sizes[new], old_sizes[old])
        if smaller and overlap[new, old] >= MATCH_OVERLAP * smaller:
            matched[new] = int(old_ids[old])
    return matched


@dataclass
class FacetAllocator:
    """Choose the facet of each next Interest pick of one topic, across the venues of a run.

    Each facet's share is its weight (`weights`, by default its membership mass) over the total. A pick goes to
    the facet with the highest Sainte-Laguë priority `share / (2 * shown + 1)`, where `shown` counts the facet's
    recent cards and the picks made earlier in this run, so a facet's cards approach its share of the topic and a
    facet that already had many waits. Ties go to the larger mass, then the lower id.

    Exploration picks are owed while they are fewer than `explore_share` of the topic's facet picks (`picked` of
    them recent, `explored` of those exploration picks, plus this run's); counting the shortfall rather than
    spacing picks evenly keeps the share whatever number of cards a day brings. An exploration pick goes to the
    *target*: of the facets in `reachable` (those with a member paper in some venue of the run; every facet with
    mass when None), the one with the fewest recent cards, whatever its mass. When the target has no available
    paper in this venue, the pick is a proportional one and the exploration pick stays owed, so a later venue of
    the run, or the next run, pays it; a facet reachable in no venue of the run is never the target. Otherwise only
    facets with an available paper in the venue take part (`choose`'s `available`).
    """

    mass: Mapping[int, float]
    shown: dict[int, int]
    explore_share: float
    picked: int = 0
    explored: int = 0
    picks: dict[int, int] = field(default_factory=dict)
    reachable: frozenset[int] | None = None
    # How much each facet counts in the proportional picks (`allocation_weights`); its mass when None.
    weights: Mapping[int, float] | None = None
    # Facets that take no picks this run, not even exploration ones (a facet the reader rested).
    blocked: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        self.shown = {facet: self.shown.get(facet, 0) for facet in self.mass}
        candidates = self.mass if self.reachable is None else self.reachable
        self._targets = sorted(facet for facet in candidates if self.mass.get(facet, 0) > 0)
        weights = self.mass if self.weights is None else self.weights
        total = sum(weights.get(facet, 0.0) for facet in self.mass)
        self._share = {facet: weights.get(facet, 0.0) / total if total else 0.0 for facet in self.mass}

    def _explore_turn(self) -> bool:
        return self.explore_share > 0 and self.explored < self.explore_share * (self.picked + 1) - 1e-9

    def target(self) -> int | None:
        """The facet the next exploration pick is for: the reachable facet with the fewest recent cards."""
        if not self._targets:
            return None
        return min(self._targets, key=lambda facet: (self.shown[facet], -self.mass[facet], facet))

    def choose(self, available: Iterable[int]) -> tuple[int, bool] | None:
        """The facet the next pick comes from and whether it is an exploration pick; None when none is available.

        The caller takes the facet's best available paper and reports it with `record`.
        """
        options = sorted(facet for facet in set(available) if facet in self.mass and facet not in self.blocked)
        if not options:
            return None
        if self._explore_turn() and (target := self.target()) in options:
            return target, True
        return max(
            options, key=lambda facet: (self._share[facet] / (2 * self.shown[facet] + 1), self.mass[facet], -facet),
        ), False

    def copy(self) -> "FacetAllocator":
        """An independent allocator in the same state, to choose spare picks without counting them as shown."""
        return FacetAllocator(self.mass, dict(self.shown), self.explore_share, self.picked, self.explored,
                              dict(self.picks), self.reachable, self.weights, self.blocked)

    def record(self, facet: int, explore: bool) -> None:
        """Count a pick from `facet`; picks outside the facets (`choose` returned None) are not counted."""
        self.shown[facet] += 1
        self.picks[facet] = self.picks.get(facet, 0) + 1
        self.picked += 1
        self.explored += explore


def coverage(facets: Sequence[int], mass: Mapping[int, float]) -> dict[str, Any]:
    """How these cards spread over a topic's facets: the largest facet's id, its share of the cards and of the
    topic's members (`mass`), and how many facets the cards cover."""
    if not facets:
        return {"cards": 0, "largest_facet": None, "largest_share": None, "largest_mass_share": None,
                "facets_covered": 0}
    counts = Counter(facets)
    largest = min(counts, key=lambda facet: (-counts[facet], facet))
    total = sum(mass.values())
    return {
        "cards": len(facets), "largest_facet": largest, "largest_share": round(counts[largest] / len(facets), 3),
        "largest_mass_share": round(mass.get(largest, 0) / total, 3) if total else None,
        "facets_covered": len(counts),
    }
