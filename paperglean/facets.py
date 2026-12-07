"""Each topic's facets: build them from the papers that belong to the topic and keep their ids across rebuilds.

A topic's membership model (`gate._membership`, seeds without feedback) decides which papers belong to it: those it
scores at `MEMBER_PROBABILITY` (`pipeline/facets.py`) or more, among every paper with a vector. A topic that
declares facets in the profile gets them first, each anchored by its own seeds, and the member papers no declared
facet claims are clustered into discovered facets (`pipeline.facets.anchor_facets`); a topic without declared facets
clusters all its members. A topic has at most `facets.max_facets` facets, unless it declares more. The
Interest queue then picks a facet by its weight (`pipeline.facets.allocation_weights`), discounted by the topic's
recent cards in it, and takes that facet's best paper.

Facets are rebuilt on the research map's schedule, when the declared facets change, and when the membership grows
or shrinks by more than `GROWTH_REBUILD`; in between, the stored centroids place papers. A declared facet keeps its
stored id by its id in the profile, and a rebuilt discovered facet the id of the old facet whose members it mostly
shares. Counts of a facet's recent cards never depend on that matching: each card is placed in the current facets
again from its vector, so the counts carry over when facets are split, merged or renumbered.
"""

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from hashlib import sha256
from typing import Any

import numpy as np

from paperglean.config import Settings
from paperglean.discovery import title_keywords
from paperglean.gate import GateModels, resolved_seed_ids
from paperglean.pipeline import facets as pure
from paperglean.profile import DeclaredFacet, Profile, Topic
from paperglean.store.db import Database, decode_vector, encode_vector
from paperglean.store.facets import FacetRow

# A facet holds about this many member papers or more, so a small topic gets fewer facets.
MIN_FACET_MEMBERS = 15
# Rebuild a topic's facets when its member count moves beyond this factor of the count at the last build.
GROWTH_REBUILD = 1.2
# The collapse indicator: the largest facet's share of the topic's last `RECENT_CARDS` on-topic cards. A topic is
# flagged when that share is at least `COLLAPSE_SHARE` and `COLLAPSE_RATIO` times the facet's share of the topic's
# members, over at least `COLLAPSE_MIN_CARDS` cards: a large facet may fairly get many cards, so the share alone
# does not tell collapse from proportion. Measured on a real multi-topic profile: the collapsed topic's last 20
# cards gave one facet 0.40 against 0.17 of its members (flagged), while a topic whose largest facet holds a third
# of its members gave it 0.45 (not flagged). In a replay, facet allocation brought the collapsed topic to 0.20.
RECENT_CARDS = 20
COLLAPSE_SHARE = 0.4
COLLAPSE_RATIO = 1.5
COLLAPSE_MIN_CARDS = 10


@dataclass
class TopicFacets:
    """A topic's facets for this run: their ids, unit centroids (row for row), and member papers.

    `mass` counts each facet's current member papers; `facet_of` maps every member paper to its facet id, and each
    declared facet's seeds to that facet. `declared` maps the id of each declared facet to its id in the profile.
    """

    topic_id: str
    ids: list[int]
    centroids: np.ndarray
    facet_of: dict[int, int]
    status: str  # rebuilt or current
    declared: dict[int, str] = field(default_factory=dict)
    mass: dict[int, int] = field(init=False)

    def __post_init__(self) -> None:
        counts = Counter(self.facet_of.values())
        self.mass = {facet_id: counts.get(facet_id, 0) for facet_id in self.ids}

    def nearest(self, vectors: np.ndarray) -> list[int]:
        """The facet id nearest each vector, member of the topic or not."""
        return [self.ids[index] for index in pure.assign(vectors, self.centroids).tolist()]


@dataclass(frozen=True)
class _Declared:
    """A declared facet with the rows (in the pool matrix) of its seeds that have a vector."""

    facet: DeclaredFacet
    rows: np.ndarray


def _declared(db: Database, topic: Topic, row_of: dict[int, int]) -> list[_Declared]:
    """The topic's declared facets that have at least one seed with a vector, in profile order."""
    declared = []
    for facet in topic.facets:
        rows = sorted({row_of[paper_id] for paper_id in resolved_seed_ids(db, facet.seeds) if paper_id in row_of})
        if rows:
            declared.append(_Declared(facet, np.array(rows, dtype=np.int64)))
    return declared


def _signature(declared: list[_Declared], ids: np.ndarray) -> str | None:
    """What a build of the declared facets depends on: their ids, names and seed papers; None without any."""
    if not declared:
        return None
    content = [[item.facet.id, item.facet.name, ids[item.rows].tolist()] for item in declared]
    return sha256(json.dumps(content).encode()).hexdigest()[:16]


def _stale(
    build, facets, settings: Settings, today: date, members: int, rebuild: bool, signature: str | None,
) -> bool:
    dim = settings.embedding.dimensions
    return (
        rebuild
        or build is None
        or not facets
        or build.declared != signature
        or sum(facet.source == "discovered" for facet in facets) > settings.facets.max_facets
        or build.embedding_model != settings.embedding.space
        or build.dim != dim
        or any(len(facet.centroid) != 2 * dim for facet in facets)
        or date.fromisoformat(build.built_on) + timedelta(days=settings.discovery.rebuild_days) <= today
        or members > build.members * GROWTH_REBUILD
        or members * GROWTH_REBUILD < build.members
    )


def update_facets(
    db: Database, settings: Settings, profile: Profile, models: GateModels | None, today: date, *,
    rebuild: bool = False,
) -> tuple[dict[str, TopicFacets], dict[str, dict[str, Any]]]:
    """Rebuild stale facets and load every active topic's facets; returns them and their run statistics.

    `rebuild` forces a rebuild (the research map was rebuilt this run). A topic without a membership model, or
    without member papers (whatever facets it declares), gets no facets, and its Interest queue keeps the plain
    score order.
    """
    if models is None or not models.membership:
        return {}, {}
    vectors = db.embedding_vectors(settings.embedding.space, settings.embedding.dimensions)
    if not vectors:
        return {}, {}
    ids = np.fromiter(vectors, dtype=np.int64, count=len(vectors))
    matrix = np.stack(list(vectors.values()))
    del vectors
    row_of = {int(paper_id): row for row, paper_id in enumerate(ids.tolist())}
    result, stats = {}, {}
    for topic in profile.active_topics:
        model = models.membership.get(topic.id)
        if model is None:
            continue
        rows = pure.member_rows(matrix @ model.coefficients + model.intercept)
        declared = _declared(db, topic, row_of)
        if not len(rows):
            # No usable boundary, even with declared facets: the queue keeps its score order.
            stats[topic.id] = {"status": "no_members", "facets": 0, "members": 0}
            continue
        stored = db.topic_facets(topic.id)
        signature = _signature(declared, ids)
        if _stale(db.facet_build(topic.id), stored, settings, today, len(rows), rebuild, signature):
            facets = _rebuild(db, settings, topic.id, ids, matrix, rows, declared, stored, today, signature)
        else:
            facets = _current(settings, topic.id, ids, matrix, rows, declared, stored)
        result[topic.id] = facets
        stats[topic.id] = {"status": facets.status, "facets": len(facets.ids), "members": len(rows)}
        if declared:
            stats[topic.id]["declared"] = len(facets.declared)
    return result, stats


def _facet_of(
    ids: np.ndarray, rows: np.ndarray, labels: np.ndarray, facet_ids: list[int],
    declared: list[_Declared], declared_ids: list[int],
) -> dict[int, int]:
    """Each member's facet id from its label, then each declared facet's seeds pinned to that facet."""
    facet_of = {int(paper_id): facet_ids[label] for paper_id, label in zip(ids[rows].tolist(), labels.tolist())}
    for item, facet_id in zip(declared, declared_ids, strict=True):
        facet_of.update(dict.fromkeys(ids[item.rows].tolist(), facet_id))
    return facet_of


def _current(
    settings: Settings, topic_id: str, ids: np.ndarray, matrix: np.ndarray, rows: np.ndarray,
    declared: list[_Declared], stored: list,
) -> TopicFacets:
    centroids = pure.normalize(np.stack([decode_vector(facet.centroid, settings.embedding.dimensions)
                                         for facet in stored]))
    facet_ids = [facet.id for facet in stored]
    by_declared = {facet.declared_id: facet.id for facet in stored if facet.source == "declared"}
    declared_ids = [by_declared[item.facet.id] for item in declared]
    labels = pure.assign(matrix[rows], centroids) if len(rows) else np.empty(0, dtype=np.int64)
    return TopicFacets(
        topic_id, facet_ids, centroids, _facet_of(ids, rows, labels, facet_ids, declared, declared_ids), "current",
        {facet_id: item.facet.id for item, facet_id in zip(declared, declared_ids, strict=True)},
    )


def _rebuild(
    db: Database, settings: Settings, topic_id: str, ids: np.ndarray, matrix: np.ndarray, rows: np.ndarray,
    declared: list[_Declared], stored: list, today: date, signature: str | None,
) -> TopicFacets:
    dim = settings.embedding.dimensions
    members = matrix[rows]
    if declared:
        built = pure.anchor_facets(
            members, [matrix[item.rows] for item in declared], settings.facets.max_facets, MIN_FACET_MEMBERS,
        )
        centroids, labels, count = built.centroids, built.labels, built.declared
    else:
        centroids, labels = pure.cluster_members(
            members, pure.facet_count(len(rows), settings.facets.max_facets, MIN_FACET_MEMBERS),
        )
        count = 0
    # Declared facets keep their stored id by their id in the profile, discovered ones by shared members.
    by_declared = {facet.declared_id: facet.id for facet in stored if facet.source == "declared"}
    matched: list[int | None] = [by_declared.get(item.facet.id) for item in declared]
    matched += [None] * (len(centroids) - count)
    previous = [facet for facet in stored if facet.source == "discovered" and len(facet.centroid) == 2 * dim]
    found = labels >= count
    if previous and found.any():
        old = pure.normalize(np.stack([decode_vector(facet.centroid, dim) for facet in previous]))
        matched[count:] = pure.match_facets(
            labels[found] - count, pure.assign(members[found], old), len(centroids) - count,
            [facet.id for facet in previous],
        )
    # Seeds count toward their declared facet's keywords and size, as they do toward its mass.
    seed_rows = np.concatenate([item.rows for item in declared]) if declared else np.empty(0, dtype=np.int64)
    seed_labels = np.concatenate([np.full(len(item.rows), index) for index, item in enumerate(declared)]) \
        if declared else np.empty(0, dtype=np.int64)
    in_seeds = np.isin(rows, seed_rows)
    all_rows = np.concatenate([rows[~in_seeds], seed_rows])
    all_labels = np.concatenate([labels[~in_seeds], seed_labels]).astype(np.int64)
    keywords = title_keywords(db, ids[all_rows], all_labels, len(centroids))
    sizes = np.bincount(all_labels, minlength=len(centroids))
    facet_ids = db.replace_topic_facets(
        topic_id,
        [
            FacetRow(
                id=matched[index], centroid=encode_vector(centroids[index]), members=int(sizes[index]),
                keywords=keywords[index],
                **({"source": "declared", "declared_id": declared[index].facet.id, "label": declared[index].facet.name}
                   if index < count else {}),
            )
            for index in range(len(centroids))
        ],
        built_on=today, embedding_model=settings.embedding.space, dim=dim, members=len(rows), declared=signature,
    )
    declared_ids = facet_ids[:count]
    return TopicFacets(
        topic_id, facet_ids, centroids, _facet_of(ids, rows, labels, facet_ids, declared, declared_ids), "rebuilt",
        {facet_id: item.facet.id for item, facet_id in zip(declared, declared_ids, strict=True)},
    )


def place(db: Database, settings: Settings, facets: TopicFacets, paper_ids: Iterable[int]) -> dict[int, int]:
    """The nearest facet id of each paper with a vector, member of the topic or not."""
    vectors = db.embedding_vectors_for(paper_ids, settings.embedding.space, settings.embedding.dimensions)
    if not vectors:
        return {}
    return dict(zip(vectors, facets.nearest(np.stack(list(vectors.values()))), strict=True))


@dataclass(frozen=True)
class RecentCards:
    """The topic's cards from the last `facets.recent_days` days: how many fall in each current facet, and of those
    its queue picked by facet, how many and how many as exploration picks."""

    shown: dict[int, int]
    picked: int
    explored: int


def recent_cards(db: Database, settings: Settings, facets: TopicFacets, today: date) -> RecentCards:
    """Count the topic's recent cards (today's earlier rounds included), placing each in the current facets by its
    vector, so the counts do not depend on the facet ids stored with them.

    A card counts as shown for a facet only when it belongs to the topic: screening placed it under the topic, or
    its paper is a current member. A card screening placed under another topic, or one picked before the topic
    had a membership boundary, would otherwise be charged to whichever facet sits nearest and cost it real picks.
    """
    since = today - timedelta(days=settings.facets.recent_days - 1)
    cards = db.topic_cards(facets.topic_id, since=since, until=today)
    belonging = [paper_id for paper_id, on_topic, _ in cards if on_topic or paper_id in facets.facet_of]
    counts = Counter(place(db, settings, facets, belonging).values())
    picked = [facet for _, _, facet in cards if isinstance(facet, dict) and facet.get("member")]
    return RecentCards(
        {facet_id: counts.get(facet_id, 0) for facet_id in facets.ids},
        len(picked), sum(bool(facet.get("explore")) for facet in picked),
    )


def coverage(db: Database, settings: Settings, facets: TopicFacets) -> dict[str, Any]:
    """The collapse indicator: the largest facet's share of the topic's last `RECENT_CARDS` on-topic cards, and
    how many facets those cards cover."""
    cards = db.on_topic_cards(facets.topic_id, RECENT_CARDS)
    placed = place(db, settings, facets, cards)
    return pure.coverage([placed[paper_id] for paper_id in cards if paper_id in placed], facets.mass)


def collapsed(recent: dict[str, Any] | None) -> bool:
    """Whether a topic's recent on-topic cards (`coverage`) crowd into one facet beyond its share of the topic."""
    if not recent or recent.get("largest_share") is None or recent.get("cards", 0) < COLLAPSE_MIN_CARDS:
        return False
    share, mass_share = recent["largest_share"], recent.get("largest_mass_share") or 0.0
    return share >= COLLAPSE_SHARE and share >= COLLAPSE_RATIO * mass_share
