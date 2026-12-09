"""Read the current selection spaces for the local Research Map."""

from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from random import Random
from statistics import median
from threading import Lock
from typing import Any

import numpy as np
from scipy.linalg import eigh
from sklearn.manifold import MDS

from paperglean.attributes.base import PRIOR_EVIDENCE, RunContext
from paperglean.attributes.interest import InterestModel, Outcome, interest_status
from paperglean.cards import local_date
from paperglean.config import Settings, load_settings
from paperglean.discovery import emerging_summary, has_map
from paperglean.membership import load_models, members, profile_seed_ids, topic_seed_ids
from paperglean.models import Path as CardPath
from paperglean.paths import UserPaths
from paperglean.pipeline.coverage import VenueFacts, edition_percentiles, interest_ranks, tier_windows, unit
from paperglean.pipeline.selection import SelectionDiversity, Universe, pre_read_quality
from paperglean.profile import Profile, load_profile
from paperglean.read import placed_topics
from paperglean.select import explore_candidates, explore_venues, venue_pool
from paperglean.select_settings import TIERS, SelectSettings
from paperglean.sources import registry
from paperglean.store.db import Database, decode_vector
from paperglean.venues import venue_id_for

LANDMARK_THRESHOLD = 800
LANDMARK_COUNT = 250
# The Topic tree layout: rounds of repulsion between rods of fixed length, their strength (divided by the node
# count) and the share of the last step each round keeps.
LAYOUT_ROUNDS = 600
LAYOUT_STRENGTH = 0.02
LAYOUT_MOMENTUM = 0.6
# The canvas a Topic map opens at, and the share of it map.js leaves as padding when it fits the positions.
NOMINAL_CANVAS = (720, 520)
CANVAS_PADDING = 0.12
# Glyph radii in pixels as map.js draws them: Card squares (half their diagonal), Seeds, and Members by Quality.
CARD_RADIUS = 6 * np.sqrt(2)
BORROWED_CARD_RADIUS = 5 * np.sqrt(2)
SEED_RADIUS = 5.0
MEMBER_RADIUS = 3.5
MEMBER_RADIUS_RANGE = 7.5
# Decluttering: the gap kept between glyphs, the largest overlap left in pixels, and the most rounds.
DECLUTTER_GAP = 1.5
DECLUTTER_TOLERANCE = 0.3
DECLUTTER_ROUNDS = 300
# A Cluster's Quality share counts its papers from the conferences Quality percentiles are calibrated against, in
# editions with in-venue signal; with fewer such papers than the minimum it is not computed.
CALIBRATION_VENUES = frozenset({"iclr", "icml", "neurips"})
QUALITY_SHARE_MINIMUM = 20
# A paper is covered when some Card reaches the universe's cap tau for it; float32 rounding stays inside this.
COVERED_TOLERANCE = 1e-6


class MapNotFound(LookupError):
    """The requested Topic, venue or Cluster has no map."""


def _distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.clip(1 - left @ right.T, 0, 2)


def _oriented(vectors: np.ndarray) -> np.ndarray:
    """Flip each eigenvector so its largest entry is positive, which fixes the map's orientation."""
    signs = np.sign(vectors[np.abs(vectors).argmax(axis=0), np.arange(vectors.shape[1])])
    return vectors * np.where(signs == 0, 1, signs)


def _top_axes(gram: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values, vectors = eigh(gram, subset_by_index=(len(gram) - 2, len(gram) - 1))
    return values[::-1], _oriented(vectors[:, ::-1])


def classical_mds(rows: np.ndarray) -> np.ndarray:
    """Classical (Torgerson) MDS of the cosine distances between unit-space rows: the top two axes of the
    double-centred squared distances, so positions are a fixed linear function of the distances."""
    squared = _distances(rows, rows).astype(np.float64) ** 2
    np.fill_diagonal(squared, 0)
    means = squared.mean(axis=0)
    gram = -0.5 * (squared - means[:, None] - means + means.mean())
    values, vectors = _top_axes(gram)
    return vectors * np.sqrt(np.clip(values, 0, None))


def _landmark_projection(rows: np.ndarray) -> np.ndarray:
    """Use farthest-first landmarks, classical MDS and Gower's out-of-sample projection."""
    # Bound the landmark search on large pools. All rows still get projected.
    candidates = rows if len(rows) <= 4096 else rows[np.random.default_rng(0).choice(len(rows), 4096, replace=False)]
    nearest = np.full(len(candidates), np.inf)
    index = 0
    landmarks = []
    for _ in range(LANDMARK_COUNT):
        point = candidates[index]
        landmarks.append(point)
        distance = np.clip(1 - np.einsum("ij,j->i", candidates, point), 0, 2)
        np.minimum(nearest, distance, out=nearest)
        nearest[index] = -1
        index = int(nearest.argmax())
    anchors = np.stack(landmarks)
    squared = _distances(anchors, anchors).astype(np.float64) ** 2
    np.fill_diagonal(squared, 0)
    means = squared.mean(axis=0)
    gram = -0.5 * (squared - means[:, None] - means + means.mean())
    values, vectors = _top_axes(gram)
    scales = np.sqrt(np.clip(values, 0, None))
    axes = np.divide(vectors, scales, out=np.zeros_like(vectors), where=scales > 1e-9)
    positions = np.empty((len(rows), 2))
    for start in range(0, len(rows), 2048):
        squared = _distances(rows[start:start + 2048], anchors).astype(np.float64) ** 2
        cross = -0.5 * (squared - squared.mean(axis=1, keepdims=True) - means + means.mean())
        positions[start:start + len(cross)] = cross @ axes
    return positions


def project(rows: np.ndarray) -> np.ndarray:
    """Project cosine distances from unit-space rows by classical MDS, exactly for two points and through
    landmarks for large sets."""
    count = len(rows)
    if count < 2:
        return np.zeros((count, 2))
    if count == 2:
        half = float(_distances(rows[:1], rows[1:])[0, 0]) / 2
        return np.array([[-half, 0.0], [half, 0.0]])
    if count > LANDMARK_THRESHOLD:
        return _landmark_projection(rows.astype(np.float32))
    return classical_mds(rows)


def stress_projection(rows: np.ndarray) -> np.ndarray:
    """Project cosine distances by deterministic metric (stress) MDS, exactly for two points and through classical
    landmarks for large sets. On Explore Cluster centroids it keeps rank order and neighbours better than
    classical MDS."""
    count = len(rows)
    if count <= 2 or count > LANDMARK_THRESHOLD:
        return project(rows)
    distances = _distances(rows, rows)
    np.fill_diagonal(distances, 0)
    if distances.max() <= 1e-7:
        return np.zeros((count, 2))
    # scikit-learn renamed the metric-MDS switch and the precomputed-distance argument.
    options = (
        {"metric_mds": True, "metric": "precomputed", "init": "random"}
        if hasattr(MDS(), "metric_mds") else {"metric": True, "dissimilarity": "precomputed"}
    )
    return MDS(n_components=2, random_state=0, normalized_stress="auto", n_init=1, **options).fit_transform(distances)


def card_backbone(ids: list[int], rows: np.ndarray) -> list[dict]:
    """Prim's minimum spanning tree over the Cards' cosine distances, joining every Card."""
    if len(ids) < 2:
        return []
    similarity = np.clip(rows @ rows.T, -1, 1)
    remaining = np.ones(len(ids), dtype=bool)
    parents = np.full(len(ids), -1, dtype=int)
    best = np.full(len(ids), -np.inf)
    best[0] = np.inf
    edges = []
    for _ in ids:
        node = int(np.where(remaining, best, -np.inf).argmax())
        if parents[node] >= 0:
            edges.append({"source": ids[parents[node]], "target": ids[node], "similarity": float(best[node])})
        remaining[node] = False
        improved = remaining & (similarity[node] > best)
        best[improved] = similarity[node, improved]
        parents[improved] = node
    return edges


def hang_leaves(similarity: np.ndarray, own: np.ndarray, tau: float) -> np.ndarray:
    """The Card each leaf hangs from, by column of `similarity` (leaves by Cards of the window).

    A covered leaf hangs from a Card that covers it (similarity at least tau): the nearest such own Card, or else
    the nearest such Card from elsewhere. Any other leaf hangs from its nearest own Card, or its nearest Card when
    the Topic has none. So a Card from elsewhere is drawn only when it covers something.
    """
    covering = similarity >= tau - COVERED_TOLERANCE if tau > 0 else np.zeros_like(similarity, dtype=bool)
    candidates = np.where(
        (covering & own).any(axis=1, keepdims=True), covering & own,
        np.where(covering.any(axis=1, keepdims=True), covering, own if own.any() else True),
    )
    return np.where(candidates, similarity, -np.inf).argmax(axis=1)


def rooted_tree(
    distances: np.ndarray, cards: int, edges: Iterable[tuple[int, int]], own: Collection[int] | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Each node's parent (-1 for the root) and the breadth-first order from the medoid Card.

    Nodes `0..cards-1` are Cards joined by `edges`; every later node is a leaf whose parent is already set to its
    nearest Card by the caller and is kept. The root is the medoid of the Topic's own Cards (`own`, indices), the
    one with the smallest sum of distances to the others, or of all Cards when it has none of its own.
    """
    parents = np.full(len(distances), -1)
    if not cards:
        return parents, []
    neighbours = defaultdict(list)
    for left, right in edges:
        neighbours[left].append(right)
        neighbours[right].append(left)
    candidates = sorted(own) if own else list(range(cards))
    root = candidates[int(distances[np.ix_(candidates, candidates)].sum(axis=1).argmin())]
    order, seen = [root], {root}
    for node in order:
        for other in neighbours[node]:
            if other not in seen:
                seen.add(other)
                parents[other] = node
                order.append(other)
    return parents, order


class _Rods:
    """A tree of rods: each child is put back at exactly its true distance from its parent, in the direction it
    has, parents before children. Nodes `order` lists come first, then the leaves hanging from them."""

    def __init__(self, distances: np.ndarray, parents: np.ndarray, order: list[int]):
        count = len(distances)
        self.parents = parents
        self.rng = np.random.default_rng(0)
        visited = set(order)
        children = [node for node in order if parents[node] >= 0]
        children += [node for node in range(count) if parents[node] >= 0 and node not in visited]
        depth = np.zeros(count, dtype=int)
        for node in children:
            depth[node] = depth[parents[node]] + 1
        # Children of one depth are placed together, after their parents.
        self.levels = [
            np.array([node for node in children if depth[node] == level]) for level in range(1, depth.max(initial=0) + 1)
        ]
        self.lengths = [distances[level, parents[level]] for level in self.levels]

    def place(self, positions: np.ndarray) -> None:
        for level, length in zip(self.levels, self.lengths, strict=True):
            offset = positions[level] - positions[self.parents[level]]
            norm = np.hypot(offset[:, 0], offset[:, 1])
            stuck = norm < 1e-9
            if stuck.any():
                angle = self.rng.uniform(0, 2 * np.pi, int(stuck.sum()))
                offset[stuck] = np.column_stack((np.cos(angle), np.sin(angle)))
                norm[stuck] = 1.0
            positions[level] = positions[self.parents[level]] + offset * (length / norm)[:, None]


def _pairwise(positions: np.ndarray) -> np.ndarray:
    norms = (positions ** 2).sum(axis=1)
    return np.maximum(norms[:, None] + norms[None, :] - 2 * positions @ positions.T, 0)


def tree_layout(distances: np.ndarray, parents: np.ndarray, order: list[int], start: np.ndarray) -> np.ndarray:
    """Positions in which every node sits at exactly its true distance from its parent, the rods turned apart by
    repulsion between all nodes. Pairs that no rod joins have no rest length, and nothing pulls to the centre."""
    count = len(distances)
    positions = start.astype(np.float64).copy()
    if count < 2 or not order:
        return positions
    rods = _Rods(distances, parents, order)
    rods.place(positions)
    strength = LAYOUT_STRENGTH / count
    velocity = np.zeros_like(positions)
    for step in range(LAYOUT_ROUNDS):
        alpha = 0.001 ** (step / LAYOUT_ROUNDS)
        # Sum over j of (x_i - x_j) / |x_i - x_j|^2, as x_i * sum(w) - w @ x with w = 1 / |x_i - x_j|^2.
        weights = 1 / np.maximum(_pairwise(positions), 1e-6)
        np.fill_diagonal(weights, 0)
        force = strength * (positions * weights.sum(axis=1)[:, None] - weights @ positions)
        previous = positions.copy()
        positions += LAYOUT_MOMENTUM * velocity + alpha * force
        rods.place(positions)
        velocity = positions - previous
    return positions


def canvas_scale(positions: np.ndarray, canvas: tuple[float, float] = NOMINAL_CANVAS) -> float:
    """Pixels per layout unit when the map first fits these positions to the canvas, as map.js does for a Topic."""
    width, height = canvas
    span = np.ptp(positions, axis=0) if len(positions) else np.zeros(2)
    room = (width - min(160, width * CANVAS_PADDING), height - min(100, height * CANVAS_PADDING))
    scales = [side / extent for side, extent in zip(room, span, strict=True) if extent > 1e-12]
    return min(scales) if scales else 1.0


def glyph_overlaps(positions: np.ndarray, radii: np.ndarray, canvas: tuple[float, float] = NOMINAL_CANVAS) -> int:
    """Nodes whose glyph overlaps another's on the canvas: centres closer than the sum of their radii in pixels."""
    if len(positions) < 2:
        return 0
    shown = np.sqrt(_pairwise(positions)) * canvas_scale(positions, canvas)
    np.fill_diagonal(shown, np.inf)
    return int((shown < radii[:, None] + radii[None, :]).any(axis=1).sum())


def declutter(
    positions: np.ndarray, distances: np.ndarray, parents: np.ndarray, order: list[int], radii: np.ndarray,
    canvas: tuple[float, float] = NOMINAL_CANVAS,
) -> np.ndarray:
    """Turn rods until no two glyphs overlap on the canvas the map opens with, keeping every rod's length.

    Each round pushes every overlapping pair apart along the line between their centres, each by half the overlap
    (glyph radii in pixels plus a small gap), then puts the rods back from the root. It stops when the largest
    overlap is under `DECLUTTER_TOLERANCE` pixels or after `DECLUTTER_ROUNDS` rounds; where a Card has more
    leaves at nearly one distance than fit around it, some overlaps remain for zoom to resolve.
    """
    positions = positions.astype(np.float64).copy()
    if len(positions) < 2 or not order:
        return positions
    rods = _Rods(distances, parents, order)
    need_pixels = radii[:, None] + radii[None, :] + DECLUTTER_GAP
    for _ in range(DECLUTTER_ROUNDS):
        scale = canvas_scale(positions, canvas)
        shown = np.sqrt(_pairwise(positions))
        np.fill_diagonal(shown, np.inf)
        overlap = np.clip(need_pixels / scale - shown, 0, None)
        if overlap.max() * scale < DECLUTTER_TOLERANCE:
            break
        # Sum over j of overlap_ij * (x_i - x_j) / |x_i - x_j|; coincident pairs have no direction and stay.
        push = np.divide(overlap, shown, out=np.zeros_like(overlap), where=np.isfinite(shown) & (shown > 1e-9))
        positions += 0.5 * (positions * push.sum(axis=1)[:, None] - push @ positions)
        rods.place(positions)
    return positions


def quality_shares(
    pool: Sequence[VenueFacts], clusters: Mapping[int, int], top_fraction: float,
) -> dict[int, tuple[float | None, int]]:
    """Each Cluster's Quality share and the papers it rests on: of its ICLR, ICML and NeurIPS papers in editions with
    in-venue signal, the share whose Quality percentile is in the top `top_fraction`. None below
    `QUALITY_SHARE_MINIMUM` papers. Every paper counts, not only the Explore candidates, which all passed its gate."""
    percentiles = edition_percentiles([facts for facts in pool if facts.venue in CALIBRATION_VENUES])
    cut = round(1 - top_fraction, 12)
    found = defaultdict(list)
    for paper_id, value in percentiles.items():
        if (cluster_id := clusters.get(paper_id)) is not None:
            found[cluster_id].append(round(value, 12) >= cut)
    return {
        cluster_id: (sum(top) / len(top) if len(top) >= QUALITY_SHARE_MINIMUM else None, len(top))
        for cluster_id, top in found.items()
    }


def top_covered(values: Mapping[int, float], covered: Collection[int], fraction: float) -> tuple[float, int]:
    """Covered papers among the top `fraction` by value, and the size of that top.

    Papers tied at the cut share the remaining places, each counting by its chance of a place under a random
    tie-break, so the result does not depend on paper ids.
    """
    if not values:
        return 0.0, 0
    limit = tier_windows(len(values), (fraction, fraction), step=0)["high"]
    rounded = {paper_id: round(float(value), 12) for paper_id, value in values.items()}
    cut = sorted(rounded.values(), reverse=True)[limit - 1]
    above = [paper_id for paper_id, value in rounded.items() if value > cut]
    tied = [paper_id for paper_id, value in rounded.items() if value == cut]
    found = sum(paper_id in covered for paper_id in above)
    found += (limit - len(above)) * sum(paper_id in covered for paper_id in tied) / len(tied)
    return float(found), limit


@dataclass(frozen=True)
class _Score:
    coverage: float
    covered: bool
    interest: float
    prior: bool
    quality: float


@dataclass(frozen=True)
class _Ranking:
    """Whether a path ranks by Interest, and why not."""

    ranked: bool
    reason: str | None

    def payload(self) -> dict:
        return {"ranked": self.ranked, "reason": self.reason}


class _Cohort:
    """One Topic, Explore Slot or subset of a Slot, in stable paper-ID order."""

    def __init__(self, scores: dict[int, _Score], select: SelectSettings):
        self.scores = scores
        self.select = select

    @cached_property
    def covered(self) -> set[int]:
        return {paper_id for paper_id, score in self.scores.items() if score.covered}

    def top(self, attribute: str) -> tuple[float, int]:
        values = {paper_id: getattr(score, attribute) for paper_id, score in self.scores.items()}
        return top_covered(values, self.covered, self.select.tier_reach[1])

    def tiers(self) -> dict[int, str]:
        ranks = interest_ranks({paper_id: score.interest for paper_id, score in self.scores.items()}, Random(0))
        windows = tier_windows(len(self.scores), self.select.tier_reach, self.select.tier_step)
        return {paper_id: next(tier for tier in TIERS if rank < windows[tier]) for paper_id, rank in ranks.items()}


def _share(found: float, total: int) -> dict:
    return {"covered": found, "count": total, "share": found / total if total else None}


def _progress(cohorts: Iterable[_Cohort], ranking: _Ranking, engagement: tuple[int, int]) -> dict:
    """Covered shares of all papers, of the top Quality percentiles and of the top Interest (or, when the path
    does not rank by Interest, the engagement rate on its rated Cards)."""
    groups = list(cohorts)
    coverage = sum(len(group.covered) for group in groups), sum(len(group.scores) for group in groups)
    quality = [group.top("quality") for group in groups]
    result = {
        "coverage": _share(*coverage),
        "quality": _share(sum(found for found, _ in quality), sum(total for _, total in quality)),
    }
    if ranking.ranked:
        interest = [group.top("interest") for group in groups]
        result["interest"] = {
            "ranked": True, **_share(sum(found for found, _ in interest), sum(total for _, total in interest)),
        }
    else:
        engaged, rated = engagement
        result["interest"] = {
            "ranked": False, "engaged": engaged, "rated": rated, "share": engaged / rated if rated else None,
            "reason": ranking.reason,
        }
    return result


@dataclass(frozen=True)
class _Topic:
    name: str
    universe: Universe
    cohort: _Cohort


@dataclass(frozen=True)
class _Explore:
    cohorts: dict[str, _Cohort]
    clusters: dict[int, dict[str, _Cohort]]
    nodes: dict[int, dict]
    centroids: dict[int, np.ndarray]
    diversity: dict[int, float]
    evidence: dict[int, float]
    vectors: dict[int, np.ndarray]


def _paper(row: dict) -> dict:
    venue = venue_id_for(row["bucket"], row["venue"])
    spec = registry.get(venue) if venue is not None else None
    return {"id": row["id"], "title": row["title"], "url": row["url"],
            "venue": spec.name if spec else row["venue"] or "Unknown venue"}


def _card(row: dict, paper: dict) -> dict:
    number = row["card_no"]
    return {
        **_paper(paper), "ref": f"{row['run_date']}/{number}" if number is not None else None,
        "date": row["run_date"], "path": row["path"], "read": bool(row["read"]),
        "reader_interest": row["interest"], "screened_quality": row["quality"],
    }


class MapView:
    """One read transaction, with reusable calculations detached from the connection."""

    def __init__(self, db: Database, settings: Settings, profile: Profile, paths: UserPaths, cache: dict | None = None):
        self.db = db
        self.settings = settings
        self.profile = profile
        self.paths = paths
        self.cache = {} if cache is None else cache
        self.today = local_date(profile)
        self.venues = explore_venues(profile)
        self.topics = {topic.id: topic.name for topic in profile.active_topics}

    def _cached(self, key: tuple, build: Callable[[], Any]):
        if key not in self.cache:
            self.cache[key] = build()
        return self.cache[key]

    @cached_property
    def ctx(self) -> RunContext:
        models = load_models(self.paths.gate_dir)
        if models is not None:
            active = {key: model for key, model in models.topics.items() if key in self.topics}
            embedding = self.settings.embedding
            if models.embedding_model != embedding.space or any(
                model.coefficients.shape != (embedding.dimensions,) for model in active.values()
            ):
                models = None
            else:
                models = replace(models, topics=active, seed_ids=profile_seed_ids(self.db, self.profile))
        found = members(self.db, self.settings, models, preferred=placed_topics(self.db, self.profile))
        return RunContext(self.db, self.settings, self.profile, self.today, found, models)

    @cached_property
    def cards(self) -> dict[int, dict]:
        """The covered set S: every Card of the coverage window, read or not, as selection uses it."""
        def build():
            ids = self.selection.initial
            rows = self.db.map_card_rows(ids)
            return {paper_id: rows[paper_id] for paper_id in ids}

        return self._cached(("cards",), build)

    @cached_property
    def topic_cards(self) -> dict[str, list[int]]:
        return {
            topic: [
                paper_id for paper_id, card in self.cards.items()
                if card["topic_id"] == topic or paper_id in self.ctx.members.get(topic, {})
            ]
            for topic in self.topics
        }

    @cached_property
    def selection(self) -> SelectionDiversity:
        return SelectionDiversity(self.ctx)

    @cached_property
    def interest(self) -> InterestModel:
        return InterestModel.from_context(self.ctx)

    @cached_property
    def rankings(self) -> dict[str, _Ranking]:
        def build():
            report = interest_status(self.paths.interest_model) or {}
            config = self.settings.interest
            minimum = self.settings.select.min_interest_auc
            result = {}
            for path, prefix, auc_key, label in (
                ("interest", "", "cv_auc_within_topic", "within-Topic AUC"),
                ("explore", "explore_", "explore_cv_auc", "Explore AUC"),
            ):
                auc = report.get(auc_key)
                measured = isinstance(auc, (int, float))
                if not config.enabled:
                    reason = "Interest is turned off (interest.enabled)."
                elif not report:
                    reason = "The Interest model has not been validated yet."
                elif report.get(f"{prefix}reason"):
                    reason = f"The Interest model {report[f'{prefix}reason']}."
                elif not measured:
                    reason = f"The Interest model has no {label} yet."
                elif auc < minimum:
                    reason = f"Its {label} {auc:.2f} is under select.min_interest_auc ({minimum:g})."
                elif report.get(f"{prefix}validated") is not True:
                    reason = "The Interest model did not pass validation."
                else:
                    reason = None
                result[path] = _Ranking(reason is None, reason)
            return result

        return self._cached(("rankings",), build)

    @cached_property
    def engagement(self) -> dict[tuple[str, str | None], tuple[int, int]]:
        """Engaged and rated Cards by path and Topic (None for Explore), as the Interest model counts them."""
        def build():
            counts = defaultdict(lambda: [0, 0])
            for example in self.interest.evidence.examples:
                key = (example.path.value, example.group if example.path == CardPath.INTEREST else None)
                counts[key][0] += example.outcome == Outcome.POSITIVE
                counts[key][1] += 1
            return {key: (engaged, rated) for key, (engaged, rated) in counts.items()}

        return self._cached(("engagement",), build)

    def _engagement(self, path: str, topics: Iterable[str | None]) -> tuple[int, int]:
        pairs = [self.engagement.get((path, topic), (0, 0)) for topic in topics]
        return sum(engaged for engaged, _ in pairs), sum(rated for _, rated in pairs)

    def _scores(self, ids: list[int], universe: Universe, topic: str | None = None) -> dict[int, _Score]:
        if not ids:
            return {}
        wanted = set(ids)
        model = self.interest.scores(ids, topic)
        quality = pre_read_quality(self.ctx, ids)
        coverage = universe.coverage
        tau = coverage.tau
        normalized = np.clip(coverage.cover / tau, 0, 1) if tau > 0 else np.zeros(len(coverage.cover))
        cards = self.cards
        return {
            paper_id: _Score(
                float(covered),
                paper_id in cards or (tau > 0 and float(cover) >= tau - COVERED_TOLERANCE),
                model[paper_id].value, model[paper_id].on_prior, quality[paper_id],
            )
            for paper_id, cover, covered in zip(universe.ids, coverage.cover, normalized, strict=True)
            if paper_id in wanted
        }

    def _topic(self, topic_id: str) -> _Topic:
        def build():
            universe = self.selection.universe(topic_id)
            return _Topic(self.topics[topic_id], universe, _Cohort(
                self._scores(list(universe.ids), universe, topic_id), self.settings.select,
            ))

        return self._cached(("topic", topic_id), build)

    def _emerging_clusters(self) -> set[int]:
        themes = emerging_summary(self.db, self.profile, self.paths.topic_themes)["emerging"]
        return {
            self.ctx.clusters[paper_id]
            for theme in themes for card in theme["cards"]
            if (paper_id := self.db.card_paper_id(card["ref"])) in self.ctx.clusters
        }

    def _explore(self) -> _Explore:
        def build():
            empty = _Explore({}, {}, {}, {}, {}, {}, {})
            if not self.venues:
                return empty
            pools = explore_candidates(
                self.db, self.venues, excluded=profile_seed_ids(self.db, self.profile) | self.selection.membership.keys(),
                min_percentile=self.settings.select.explore_min_percentile, screened_through=self.today,
            )
            ids = sorted(paper_id for pool in pools.values() for paper_id in pool if paper_id in self.ctx.vectors)
            if not ids:
                return empty
            universe = self.selection.universe(None)
            scores = self._scores(ids, universe)
            cohorts = {}
            clusters = defaultdict(dict)
            for venue in self.venues:
                pool = {paper_id: scores[paper_id] for paper_id in sorted(pools.get(venue, ())) if paper_id in scores}
                cohorts[venue] = _Cohort(pool, self.settings.select)
                by_cluster = defaultdict(dict)
                if self.map_built:
                    for paper_id, score in pool.items():
                        if (cluster_id := self.ctx.clusters.get(paper_id)) is not None:
                            by_cluster[cluster_id][paper_id] = score
                for cluster_id, group in by_cluster.items():
                    clusters[cluster_id][venue] = _Cohort(group, self.settings.select)
            centroids, nodes = {}, {}
            if clusters:
                meta = self.db.research_map()
                emerging = self._emerging_clusters()
                cluster_rows = self.db.cluster_names()
                for cluster_id, encoded, _ in self.db.cluster_centroids():
                    if cluster_id not in clusters:
                        continue
                    centroids[cluster_id] = unit(decode_vector(encoded, meta.dim))
                    label, keywords = cluster_rows[cluster_id]
                    nodes[cluster_id] = {
                        "id": cluster_id, "label": label or " / ".join(keywords[:2]) or f"Cluster {cluster_id}",
                        "kind": self.ctx.cluster_kinds[cluster_id], "emerging": cluster_id in emerging,
                    }
                shares = quality_shares(venue_pool(self.db), self.ctx.clusters, self.settings.select.tier_reach[1])
                for cluster_id, node in nodes.items():
                    node["quality_share"], node["quality_papers"] = shares.get(cluster_id, (None, 0))
                positions = stress_projection(np.stack(list(centroids.values())))
                for node, position in zip(nodes.values(), positions, strict=True):
                    node["x"], node["y"] = position.tolist()
            diversity = {paper_id: score.value for paper_id, score in zip(ids, universe.scores(ids), strict=True)}
            evidence = {paper_id: score.evidence_weight for paper_id, score in self.interest.scores(ids).items()}
            return _Explore(cohorts, clusters, nodes, centroids, diversity, evidence, self.ctx.vectors)

        return self._cached(("explore",), build)

    @cached_property
    def map_built(self) -> bool:
        return has_map(self.db) and self.db.research_map() is not None

    @cached_property
    def cluster_cards(self) -> dict[int, list[int]]:
        """Cards of the covered set S by the Research Map Cluster their paper sits in, oldest first."""
        found = defaultdict(list)
        for paper_id in self.cards:
            if (cluster_id := self.ctx.clusters.get(paper_id)) is not None:
                found[cluster_id].append(paper_id)
        return found

    def _check_venue(self, venue: str | None) -> None:
        if venue is not None and venue not in self.venues:
            raise MapNotFound("Explore venue not found")

    def _cluster_view(self, explore: _Explore, cluster_id: int, venue: str | None) -> tuple[dict, list[int]]:
        by_venue = explore.clusters[cluster_id]
        papers = {
            paper_id: score for key, group in by_venue.items() if venue is None or key == venue
            for paper_id, score in group.scores.items()
        }
        count = len(papers)
        cards = [self.cards[paper_id] for paper_id in self.cluster_cards.get(cluster_id, ())]
        read = sum(bool(card["read"]) for card in cards)
        cohort = _Cohort(papers, self.settings.select)
        top_quality, top_interest = cohort.top("quality"), cohort.top("interest")
        summary = {
            **explore.nodes[cluster_id], "count": count,
            "interest": sum(score.interest for score in papers.values()) / count if count else None,
            # A Cluster rests on its prior when the median paper has less than one Card's worth of evidence.
            "interest_prior": median(explore.evidence[paper_id] for paper_id in papers) < PRIOR_EVIDENCE
            if count else True,
            # Covered shares of its candidates, as the Topic rows count them: all, top by Quality percentile, top by
            # Interest.
            "coverage": {
                "coverage": len(cohort.covered) / count if count else None,
                "quality": top_quality[0] / top_quality[1] if top_quality[1] else None,
                "interest": top_interest[0] / top_interest[1] if top_interest[1] else None,
            },
            "cards": {"read": read, "unread": len(cards) - read},
        }
        return summary, list(papers)

    def _anchors(self, explore: _Explore) -> list[dict]:
        """Each active Topic, by the Explore Cluster that holds most of its Members."""
        anchors = []
        for key, name in self.topics.items():
            homes = Counter(
                cluster_id for paper_id in self.ctx.members.get(key, {})
                if (cluster_id := self.ctx.clusters.get(paper_id)) in explore.nodes
            )
            if homes:
                cluster_id = min(homes, key=lambda cluster: (-homes[cluster], cluster))
                anchors.append({"id": key, "name": name, "cluster": cluster_id, "members": homes[cluster_id]})
        return anchors

    def _common(self, path: str) -> dict:
        return {"top_fraction": self.settings.select.tier_reach[1], "ranking": self.rankings[path].payload()}

    def overview(self, venue: str | None = None) -> dict:
        self._check_venue(venue)
        topics = {key: self._topic(key) for key in self.topics}
        ranking = self.rankings["interest"]
        explore = self._explore()
        cohorts = [cohort for key, cohort in explore.cohorts.items() if venue is None or key == venue]
        return {
            "has_map": self.map_built,
            "interest": {
                **self._common("interest"), "enabled": self.profile.paths["interest"],
                "progress": _progress(
                    (topic.cohort for topic in topics.values()), ranking, self._engagement("interest", topics),
                ),
                "topics": [
                    {"id": key, "name": topic.name, "count": len(topic.cohort.scores),
                     "progress": _progress([topic.cohort], ranking, self._engagement("interest", [key]))}
                    for key, topic in topics.items()
                ],
            },
            "explore": {
                **self._common("explore"), "enabled": bool(self.venues), "venue": venue,
                "venues": [{"id": key, "name": registry.get(key).name} for key in self.venues],
                "progress": _progress(cohorts, self.rankings["explore"], self._engagement("explore", [None])),
                "anchors": self._anchors(explore),
                "count": sum(len(cohort.scores) for cohort in cohorts),
                "clusters": [self._cluster_view(explore, key, venue)[0] for key in explore.nodes],
            },
        }

    def topic(self, topic_id: str) -> dict:
        if topic_id not in self.topics:
            raise MapNotFound("Active Topic not found")
        topic = self._topic(topic_id)
        universe, cohort = topic.universe, topic.cohort
        ranking = self.rankings["interest"]
        tau = universe.coverage.tau
        member_ids = list(cohort.scores)
        seed_ids = sorted(topic_seed_ids(self.db, self.profile)[topic_id])
        own_cards = set(self.topic_cards[topic_id])
        # Every Member that is not a Card, and every Seed, hangs from its nearest own Card, or from a Card that covers
        # it (`hang_leaves`); the Cards drawn are the Topic's own and the Cards from elsewhere that cover something.
        window = [paper_id for paper_id in self.cards if paper_id in universe.vectors]
        leaves = [paper_id for paper_id in member_ids if paper_id not in self.cards]
        leaves += [paper_id for paper_id in seed_ids if paper_id in universe.vectors and paper_id not in self.cards]
        hung: dict[int, tuple[int, float]] = {}
        if window and leaves:
            similarity = universe.rows(leaves) @ universe.rows(window).T
            chosen = hang_leaves(similarity, np.array([paper_id in own_cards for paper_id in window]), tau)
            hung = {
                paper_id: (window[index], float(similarity[row, index]))
                for row, (paper_id, index) in enumerate(zip(leaves, chosen, strict=True))
            }
        parent_cards = {card for card, _ in hung.values()}
        card_ids = [paper_id for paper_id in self.cards if paper_id in own_cards or paper_id in parent_cards]
        drawn = [paper_id for paper_id in card_ids if paper_id in universe.vectors]
        backbone = card_backbone(drawn, universe.rows(drawn))
        radii = np.array(
            [CARD_RADIUS if paper_id in own_cards else BORROWED_CARD_RADIUS for paper_id in drawn]
            + [MEMBER_RADIUS + MEMBER_RADIUS_RANGE * cohort.scores[paper_id].quality if paper_id in cohort.scores
               else SEED_RADIUS for paper_id in leaves]
        )
        points, card_parents = self._tree(universe, drawn, leaves, hung, backbone, radii, own_cards)
        papers = self.db.map_paper_rows(sorted(set(member_ids + card_ids + seed_ids)))
        tiers = cohort.tiers() if ranking.ranked else {}
        gains = dict(zip(member_ids, universe.scores(member_ids), strict=True))
        members_out, edges, seed_edges = [], [], []
        covers = defaultdict(int)
        for paper_id in leaves:
            card, similarity = hung.get(paper_id, (None, None))
            if paper_id not in cohort.scores:
                if card is not None:
                    seed_edges.append({"seed": paper_id, "card": card, "similarity": similarity})
                continue
            score = cohort.scores[paper_id]
            if card is not None:
                edges.append({
                    "member": paper_id, "card": card, "similarity": similarity,
                    "coverage": min(1.0, max(similarity, 0.0) / tau) if tau > 0 else 0.0,
                })
                covers[card] += 1
            members_out.append({
                **_paper(papers[paper_id]), "position": points[paper_id],
                "interest": score.interest, "interest_prior": score.prior, "quality": score.quality,
                "coverage": score.coverage, "covered": score.covered, "gain": gains[paper_id].value,
                "tier": tiers.get(paper_id), "covering_card": card, "similarity": similarity,
            })
        seeds_out = []
        for key in seed_ids:
            card, similarity = hung.get(key, (key, 1.0) if key in points and key in card_parents else (None, None))
            seeds_out.append({**_paper(papers[key]), "position": points.get(key), "parent": card,
                              "similarity": similarity})
        return {
            **self._common("interest"), "id": topic_id, "name": topic.name, "tau": tau,
            "progress": _progress([cohort], ranking, self._engagement("interest", [topic_id])),
            "members": members_out, "edges": edges, "seed_edges": seed_edges,
            "card_edges": [
                {"source": parent, "target": child, "similarity": similarity}
                for child, (parent, similarity) in card_parents.items() if parent is not None
            ],
            "root": next((card for card, (parent, _) in card_parents.items() if parent is None), None),
            "cards": [
                {**_card(self.cards[paper_id], papers[paper_id]), "position": points.get(paper_id),
                 "covers": covers[paper_id], "in_topic": paper_id in own_cards, "source": self._source(paper_id),
                 "parent": card_parents.get(paper_id, (None, None))[0],
                 "similarity": card_parents.get(paper_id, (None, None))[1]}
                for paper_id in card_ids
            ],
            "seeds": seeds_out,
        }

    def _source(self, paper_id: int) -> str:
        """Where a Card comes from: the active Topic it was screened under or is a Member of, Explore, or Other."""
        card = self.cards[paper_id]
        if card["path"] == "explore":
            return "Explore"
        topic = card["topic_id"] if card["topic_id"] in self.topics else self.selection.membership.get(paper_id)
        return self.topics.get(topic, "Other")

    def _tree(
        self, universe: Universe, cards: list[int], leaves: list[int], hung: Mapping[int, tuple[int, float]],
        backbone: list[dict], radii: np.ndarray, own: Collection[int],
    ) -> tuple[dict[int, list[float]], dict[int, tuple[int | None, float | None]]]:
        """Positions of the drawn Cards and leaves, and each Card's parent with their similarity (None for the root).

        With Cards, every line (backbone edge or leaf to its Card) is drawn at its true cosine distance at one scale,
        and its rods are turned until no glyphs overlap on the nominal canvas where they fit; without any, the papers
        keep their classical MDS positions.
        """
        ids = cards + leaves
        if not ids:
            return {}, {}
        rows = universe.rows(ids)
        distances = _distances(rows, rows)
        np.fill_diagonal(distances, 0)
        start = project(rows)
        if not cards:
            return dict(zip(ids, start.tolist(), strict=True)), {}
        index = {paper_id: position for position, paper_id in enumerate(ids)}
        edges = [(index[edge["source"]], index[edge["target"]]) for edge in backbone]
        own_index = [position for position, paper_id in enumerate(cards) if paper_id in own]
        parents, order = rooted_tree(distances, len(cards), edges, own_index)
        for paper_id in leaves:
            parents[index[paper_id]] = index[hung[paper_id][0]]
        positions = declutter(tree_layout(distances, parents, order, start), distances, parents, order, radii)
        similarity = {(edge["source"], edge["target"]): edge["similarity"] for edge in backbone}
        card_parents = {}
        for paper_id in cards:
            parent = parents[index[paper_id]]
            if parent < 0:
                card_parents[paper_id] = (None, None)
            else:
                key = ids[parent]
                card_parents[paper_id] = (key, similarity.get((key, paper_id), similarity.get((paper_id, key))))
        return dict(zip(ids, positions.tolist(), strict=True)), card_parents

    def cluster(self, cluster_id: int, venue: str | None) -> dict:
        self._check_venue(venue)
        explore = self._explore()
        if cluster_id not in explore.nodes:
            raise MapNotFound("Explore Cluster not found")
        summary, ids = self._cluster_view(explore, cluster_id, venue)
        groups = [group for key, group in explore.clusters[cluster_id].items() if venue is None or key == venue]
        covered = sum(len(group.covered) for group in groups)
        representative = None
        centroid = explore.centroids[cluster_id]
        if ids:
            meta = self.db.research_map()
            if (meta.embedding_model, meta.dim) == (self.settings.embedding.space, self.settings.embedding.dimensions):
                vectors = {key: explore.vectors[key] for key in ids}
            else:
                vectors = self.db.embedding_vectors_for(ids, meta.embedding_model, meta.dim)
            if vectors:
                ordered = sorted(vectors)
                rows = unit(np.stack([vectors[key] for key in ordered]))
                key = ordered[int((rows @ centroid).argmax())]
                representative = _paper(self.db.map_paper_rows([key])[key])
        recent = sorted(
            (self.cards[paper_id] for paper_id in self.cluster_cards.get(cluster_id, ())
             if self.cards[paper_id]["card_no"] is not None),
            key=lambda row: (row["run_date"], row["card_no"]), reverse=True,
        )[:5]
        papers = self.db.map_paper_rows(row["paper_id"] for row in recent)
        return {
            **summary, **self._common("explore"), "covered": _share(covered, len(ids)),
            "gain": sum(explore.diversity[key] for key in ids) / len(ids) if ids else None,
            "representative": representative,
            "recent_cards": [_card(row, papers[row["paper_id"]]) for row in recent],
        }


def _stamp(path: Path, *, ignore_empty: bool = False) -> tuple | None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    if ignore_empty and info.st_size == 0:
        return None
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size


class MapCache:
    """One generation per server, invalidated by SQLite, profile, gate or model changes."""

    def __init__(self, paths: UserPaths):
        self.paths = paths
        self.db_path = paths.db.resolve()
        self.lock = Lock()
        self.stamp = None
        self.data = {}
        self.day = self.settings = self.profile = None

    def _fingerprint(self) -> tuple:
        paths = self.paths
        models = sorted((paths.gate_dir / "models").glob("*.json"))
        gates = sorted(paths.gate_dir.glob("*.yaml"))
        files = [self.db_path, paths.profile, paths.user_settings, paths.interest_model, paths.topic_themes,
                 *gates, *models[-1:]]
        return (_stamp(self.db_path.with_name(f"{self.db_path.name}-wal"), ignore_empty=True),
                *((path, _stamp(path)) for path in files))

    def get(self, route: str, key: str | int | None, venue: str | None) -> dict:
        with self.lock:
            stamp = self._fingerprint()
            if self.stamp != stamp or self.day != local_date(self.profile):
                self.settings = load_settings(credentials=False, paths=self.paths)
                self.profile = load_profile(self.paths.profile, self.settings.gate)
                self.day = local_date(self.profile)
                self.stamp = stamp
                self.data.clear()
            response = ("response", route, key, venue)
            if response not in self.data:
                with Database(self.db_path) as db, db.transaction():
                    view = MapView(db, self.settings, self.profile, self.paths, self.data)
                    if route == "/api/map/topic":
                        value = view.topic(key)
                    elif route == "/api/map/cluster":
                        value = view.cluster(key, venue)
                    else:
                        value = view.overview(venue)
                self.data[response] = value
            return self.data[response]
