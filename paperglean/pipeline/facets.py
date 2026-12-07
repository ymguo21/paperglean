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

# A rebuilt facet keeps an old facet's id when at least this share of the smaller one's members are shared.
MATCH_OVERLAP = 0.5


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

    Each facet's share is its membership mass over the topic's total. A pick goes to the facet with the highest
    Sainte-Laguë priority `share / (2 * shown + 1)`, where `shown` counts the facet's recent cards and the picks
    made earlier in this run, so a facet's cards approach its share of the topic and a facet that already had
    many waits. Ties go to the larger mass, then the lower id.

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

    def __post_init__(self) -> None:
        self.shown = {facet: self.shown.get(facet, 0) for facet in self.mass}
        candidates = self.mass if self.reachable is None else self.reachable
        self._targets = sorted(facet for facet in candidates if self.mass.get(facet, 0) > 0)
        total = sum(self.mass.values())
        self._share = {facet: mass / total if total else 0.0 for facet, mass in self.mass.items()}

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
        options = sorted(facet for facet in set(available) if facet in self.mass)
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
                              dict(self.picks), self.reachable)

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
