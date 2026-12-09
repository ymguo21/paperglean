"""Read the current selection spaces for the local Research Map."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from random import Random
from threading import Lock
from typing import Any

import numpy as np
from scipy.linalg import eigh
from sklearn.manifold import MDS

from paperglean.attributes.base import RunContext
from paperglean.attributes.interest import InterestModel, Outcome, interest_status
from paperglean.cards import local_date
from paperglean.config import Settings, load_settings
from paperglean.discovery import emerging_summary, has_map
from paperglean.membership import load_models, members, profile_seed_ids, topic_seed_ids
from paperglean.paths import UserPaths
from paperglean.pipeline.coverage import interest_ranks, tier_windows, unit
from paperglean.pipeline.selection import SelectionDiversity, Universe, covering_cards, pre_read_quality
from paperglean.profile import Profile, load_profile
from paperglean.read import placed_topics
from paperglean.select import explore_candidates, explore_venues
from paperglean.select_settings import TIERS, SelectSettings
from paperglean.sources import registry
from paperglean.store.db import Database, decode_vector
from paperglean.venues import venue_id_for

EDGE_MINIMUM = 0.5
CARD_BRIDGE_MINIMUM = 0.35
LANDMARK_THRESHOLD = 800
LANDMARK_COUNT = 250


class MapNotFound(LookupError):
    """The requested Topic, venue or Cluster has no map."""


def _distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.clip(1 - left @ right.T, 0, 2)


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
    values, vectors = eigh(gram, subset_by_index=(len(anchors) - 2, len(anchors) - 1))
    values, vectors = values[::-1], vectors[:, ::-1]
    scales = np.sqrt(np.clip(values, 0, None))
    axes = np.divide(vectors, scales, out=np.zeros_like(vectors), where=scales > 1e-9)
    positions = np.empty((len(rows), 2))
    for start in range(0, len(rows), 2048):
        squared = _distances(rows[start:start + 2048], anchors).astype(np.float64) ** 2
        cross = -0.5 * (squared - squared.mean(axis=1, keepdims=True) - means + means.mean())
        positions[start:start + len(cross)] = cross @ axes
    return positions


def project(rows: np.ndarray) -> np.ndarray:
    """Project cosine distances from unit-space rows, using the exact solution for two points."""
    count = len(rows)
    if count < 2:
        return np.zeros((count, 2))
    if count == 2:
        half = float(_distances(rows[:1], rows[1:])[0, 0]) / 2
        return np.array([[-half, 0.0], [half, 0.0]])
    if count > LANDMARK_THRESHOLD:
        return _landmark_projection(rows.astype(np.float32))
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
    """Prim's maximum spanning tree, with bridges below the minimum similarity omitted."""
    if len(ids) < 2:
        return []
    similarity = np.clip(rows @ rows.T, -1, 1)
    remaining = np.ones(len(ids), dtype=bool)
    parents = np.full(len(ids), -1, dtype=int)
    best = np.full(len(ids), -np.inf)
    edges = []
    for _ in ids:
        node = int(best.argmax())
        if best[node] >= CARD_BRIDGE_MINIMUM:
            edges.append({"source": ids[parents[node]], "target": ids[node], "similarity": float(best[node])})
        remaining[node] = False
        best[node] = -np.inf
        improved = remaining & (similarity[node] > best)
        best[improved] = similarity[node, improved]
        parents[improved] = node
    return edges


@dataclass(frozen=True)
class _Score:
    weight: float
    coverage: float
    interest: float
    quality: float


@dataclass(frozen=True)
class _Calibration:
    validated: bool
    current: int
    required: int

    def progress(self) -> dict:
        return {"validated": self.validated, "current": self.current, "required": self.required}


class _Cohort:
    """One Topic, Explore Slot or subset of a Slot, in stable paper-ID order."""

    def __init__(self, scores: dict[int, _Score], select: SelectSettings):
        self.scores = scores
        self.select = select

    @cached_property
    def ranks(self) -> dict[int, int]:
        return interest_ranks({paper_id: score.interest for paper_id, score in self.scores.items()}, Random(0))

    def top(self, attribute: str) -> Iterable[_Score]:
        limit = tier_windows(len(self.scores), self.select.tier_reach, step=0)["medium"]
        if attribute == "interest":
            return (score for paper_id, score in self.scores.items() if self.ranks[paper_id] < limit)
        return sorted(self.scores.values(), key=lambda score: -score.quality)[:limit]

    def tiers(self) -> dict[int, str]:
        windows = tier_windows(len(self.scores), self.select.tier_reach, self.select.tier_step)
        return {paper_id: next(tier for tier in TIERS if rank < windows[tier]) for paper_id, rank in self.ranks.items()}


def _coverage(scores: Iterable[_Score]) -> float:
    weight = covered = 0.0
    for score in scores:
        weight += score.weight
        covered += score.coverage * score.weight
    return covered / weight if weight else 0.0


def _progress(cohorts: Iterable[_Cohort], calibration: _Calibration) -> dict:
    groups = list(cohorts)
    return {
        "interest": _coverage(score for group in groups for score in group.top("interest"))
        if calibration.validated else None,
        "coverage": _coverage(score for group in groups for score in group.scores.values()),
        "quality": _coverage(score for group in groups for score in group.top("quality")),
    }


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
        "date": row["run_date"], "reader_interest": row["interest"], "screened_quality": row["quality"],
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
    def read_cards(self) -> dict[int, dict]:
        def build():
            ids = covering_cards(self.ctx, read_only=True)
            rows = self.db.map_card_rows(ids)
            return {paper_id: rows[paper_id] for paper_id in ids}

        return self._cached(("read_cards",), build)

    @cached_property
    def topic_cards(self) -> dict[str, list[int]]:
        return {
            topic: [
                paper_id for paper_id, card in self.read_cards.items()
                if card["topic_id"] == topic or paper_id in self.ctx.members.get(topic, {})
            ]
            for topic in self.topics
        }

    @cached_property
    def selection(self) -> SelectionDiversity:
        return SelectionDiversity(self.ctx, covering={None: list(self.read_cards), **self.topic_cards})

    @cached_property
    def interest(self) -> InterestModel:
        return InterestModel.from_context(self.ctx)

    @cached_property
    def calibrations(self) -> dict[str, _Calibration]:
        def build():
            report = interest_status(self.paths.interest_model) or {}
            config = self.settings.interest
            result = {}
            for path, prefix, auc_key in (
                ("interest", "", "cv_auc_within_topic"), ("explore", "explore_", "explore_cv_auc"),
            ):
                examples = report.get(f"{prefix}examples")
                counts = examples if examples is not None else Counter(
                    item.outcome for item in self.interest.evidence.examples if item.path == path
                )
                current = min(counts.get(Outcome.POSITIVE, 0),
                              counts.get(Outcome.NEGATIVE, 0) + counts.get(Outcome.WEAK_NEGATIVE, 0))
                auc = report.get(auc_key)
                valid = config.enabled and report.get(f"{prefix}validated") is True and isinstance(auc, (int, float))
                result[path] = _Calibration(
                    valid and auc >= self.settings.select.min_interest_auc, current, config.min_examples,
                )
            return result

        return self._cached(("calibration",), build)

    def _scores(self, ids: list[int], universe: Universe, topic: str | None = None) -> dict[int, _Score]:
        if not ids:
            return {}
        wanted = set(ids)
        model = self.interest.scores(ids, topic)
        quality = pre_read_quality(self.ctx, ids)
        coverage = universe.coverage
        normalized = np.clip(coverage.cover / coverage.tau, 0, 1) if coverage.tau > 0 else coverage.cover
        return {
            paper_id: _Score(
                float(weight), float(covered), model[paper_id].value, quality[paper_id],
            )
            for paper_id, weight, covered in zip(universe.ids, coverage.weights, normalized, strict=True)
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
            if not self.venues:
                return _Explore({}, {}, {}, {}, {}, {})
            pools = explore_candidates(
                self.db, self.venues, excluded=profile_seed_ids(self.db, self.profile) | self.selection.membership.keys(),
                min_percentile=self.settings.select.explore_min_percentile, screened_through=self.today,
            )
            ids = sorted(paper_id for pool in pools.values() for paper_id in pool if paper_id in self.ctx.vectors)
            if not ids:
                return _Explore({}, {}, {}, {}, {}, {})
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
                for node, position in zip(nodes.values(), project(np.stack(list(centroids.values()))), strict=True):
                    node["x"], node["y"] = position.tolist()
            diversity = {paper_id: score.value for paper_id, score in zip(ids, universe.scores(ids), strict=True)}
            return _Explore(cohorts, clusters, nodes, centroids, diversity, self.ctx.vectors)

        return self._cached(("explore",), build)

    @cached_property
    def map_built(self) -> bool:
        return has_map(self.db) and self.db.research_map() is not None

    def _check_venue(self, venue: str | None) -> None:
        if venue is not None and venue not in self.venues:
            raise MapNotFound("Explore venue not found")

    def _cluster_view(self, explore: _Explore, cluster_id: int, venue: str | None) -> tuple[dict, list[int]]:
        by_venue = explore.clusters[cluster_id]
        groups = [group for key, group in by_venue.items() if venue is None or key == venue]
        papers = {paper_id: score for group in groups for paper_id, score in group.scores.items()}
        count = len(papers)
        calibration = self.calibrations["explore"]
        summary = {
            **explore.nodes[cluster_id], "count": count, "progress": _progress(groups, calibration),
            "avg_interest": sum(score.interest for score in papers.values()) / count if count else None,
            "avg_quality": sum(score.quality for score in papers.values()) / count if count else None,
            "avg_coverage": _coverage(papers.values()),
            "avg_diversity": sum(explore.diversity[paper_id] for paper_id in papers) / count if count else None,
        }
        return summary, list(papers)

    def _common(self, path: str) -> dict:
        return {
            "top_fraction": self.settings.select.tier_reach[1],
            "calibration": self.calibrations[path].progress(),
        }

    def overview(self, venue: str | None = None) -> dict:
        self._check_venue(venue)
        topics = {key: self._topic(key) for key in self.topics}
        calibration = self.calibrations["interest"]
        explore = self._explore()
        cohorts = [cohort for key, cohort in explore.cohorts.items() if venue is None or key == venue]
        return {
            "has_map": self.map_built,
            "interest": {
                **self._common("interest"), "enabled": self.profile.paths["interest"],
                "progress": _progress((topic.cohort for topic in topics.values()), calibration),
                "topics": [
                    {"id": key, "name": topic.name, "count": len(topic.cohort.scores),
                     "progress": _progress([topic.cohort], calibration)}
                    for key, topic in topics.items()
                ],
            },
            "explore": {
                **self._common("explore"), "enabled": bool(self.venues), "venue": venue,
                "venues": [{"id": key, "name": registry.get(key).name} for key in self.venues],
                "progress": _progress(cohorts, self.calibrations["explore"]),
                "count": sum(len(cohort.scores) for cohort in cohorts),
                "clusters": [self._cluster_view(explore, key, venue)[0] for key in explore.nodes],
            },
        }

    def topic(self, topic_id: str) -> dict:
        if topic_id not in self.topics:
            raise MapNotFound("Active Topic not found")
        topic = self._topic(topic_id)
        universe, cohort = topic.universe, topic.cohort
        calibration = self.calibrations["interest"]
        member_ids = list(cohort.scores)
        seed_ids = sorted(topic_seed_ids(self.db, self.profile)[topic_id])
        card_ids = self.topic_cards[topic_id]
        diversity_scores = universe.scores(member_ids)
        nearest_cards = {
            paper_id: score.nearest for paper_id, score in zip(member_ids, diversity_scores, strict=True)
            if score.nearest is not None and cohort.scores[paper_id].coverage >= EDGE_MINIMUM
        }
        ids = sorted(set(member_ids + card_ids + seed_ids))
        embedded = [paper_id for paper_id in ids if paper_id in universe.vectors]
        points = dict(zip(embedded, project(universe.rows(embedded)).tolist(), strict=True))
        embedded_cards = sorted(set(card_ids) & points.keys())
        papers = self.db.map_paper_rows(ids)
        tiers = cohort.tiers() if calibration.validated else {}
        members_out, edges = [], []
        covers = Counter()
        for paper_id, diversity in zip(member_ids, diversity_scores, strict=True):
            score = cohort.scores[paper_id]
            nearest = nearest_cards.get(paper_id)
            if nearest is not None:
                edges.append({"member": paper_id, "card": nearest, "coverage": score.coverage})
                covers[nearest] += 1
            members_out.append({
                **_paper(papers[paper_id]), "position": points[paper_id], "weight": score.weight,
                "interest": score.interest, "coverage": score.coverage, "quality": score.quality,
                "diversity": diversity.value, "tier": tiers.get(paper_id, "prior"), "covering_card": nearest,
            })
        return {
            **self._common("interest"), "id": topic_id, "name": topic.name,
            "progress": _progress([cohort], calibration), "members": members_out, "edges": edges,
            "card_edges": card_backbone(embedded_cards, universe.rows(embedded_cards)),
            "cards": [
                {**_card(self.read_cards[paper_id], papers[paper_id]),
                 "position": points.get(paper_id), "covers": covers[paper_id]}
                for paper_id in card_ids
            ],
            "seeds": [{**_paper(papers[key]), "position": points.get(key)} for key in seed_ids],
        }

    def cluster(self, cluster_id: int, venue: str | None) -> dict:
        self._check_venue(venue)
        explore = self._explore()
        if cluster_id not in explore.nodes:
            raise MapNotFound("Explore Cluster not found")
        summary, ids = self._cluster_view(explore, cluster_id, venue)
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
        cards = self.db.map_card_rows(ids)
        recent = sorted(
            (row for row in cards.values() if row["path"] == "explore" and row["card_no"] is not None),
            key=lambda row: (row["run_date"], row["card_no"]), reverse=True,
        )[:5]
        papers = self.db.map_paper_rows(row["paper_id"] for row in recent)
        return {**summary, **self._common("explore"), "representative": representative,
                "recent_cards": [_card(row, papers[row["paper_id"]]) for row in recent]}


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
