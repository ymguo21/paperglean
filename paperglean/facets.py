"""Each topic's facets: build them from the papers that belong to the topic and keep their ids across rebuilds.

A topic's membership model (`gate._membership`, seeds without feedback) decides which papers belong to it: those it
scores at `MEMBER_PROBABILITY` or more, among every paper with a vector. Those member papers are clustered into at
most `facets.max_facets` facets. The Interest queue then picks a facet in proportion to its members, discounted by
the topic's recent cards in it, and takes that facet's best paper (`paperglean/pipeline/facets.py`).

Facets are rebuilt on the research map's schedule, and also when the membership grows or shrinks by more than
`GROWTH_REBUILD`; in between, the stored centroids place papers. A rebuilt facet keeps the id of the old facet whose
members it mostly shares. Counts of a facet's recent cards never depend on that matching: each card is placed in
the current facets again from its vector, so the counts carry over when facets are split, merged or renumbered.
"""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np

from paperglean.config import Settings
from paperglean.discovery import title_keywords
from paperglean.gate import GateModels
from paperglean.pipeline import facets as pure
from paperglean.profile import Profile
from paperglean.store.db import Database, decode_vector, encode_vector

# A paper belongs to a topic when its membership model scores it at least this. Measured on a real multi-topic
# profile: at 0.5 about 90% of the members of the collapsed topic mention it in their title or abstract, at 0.4
# about 80% and at 0.3 about 40%, and a looser membership let facet allocation reach into neighbouring topics.
MEMBER_PROBABILITY = 0.5
# A membership model whose scores (logits) over the pool span less than this separates nothing.
SEPARATION = 1e-6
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

    `mass` counts each facet's current member papers; `facet_of` maps every member paper to its facet id.
    """

    topic_id: str
    ids: list[int]
    centroids: np.ndarray
    facet_of: dict[int, int]
    status: str  # rebuilt or current
    mass: dict[int, int] = field(init=False)

    def __post_init__(self) -> None:
        counts = Counter(self.facet_of.values())
        self.mass = {facet_id: counts.get(facet_id, 0) for facet_id in self.ids}

    def nearest(self, vectors: np.ndarray) -> list[int]:
        """The facet id nearest each vector, member of the topic or not."""
        return [self.ids[index] for index in pure.assign(vectors, self.centroids).tolist()]


def _member_rows(model, matrix: np.ndarray) -> np.ndarray:
    """Row indices of the papers the membership model scores at `MEMBER_PROBABILITY` or more.

    A model that scores every paper alike (trained without negatives, or on identical vectors) separates nothing,
    so the topic has no members; comparing such scores with the threshold would depend on rounding.
    """
    logits = matrix @ model.coefficients + model.intercept
    if not len(logits) or np.ptp(logits) < SEPARATION:
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(logits >= np.log(MEMBER_PROBABILITY / (1 - MEMBER_PROBABILITY)))


def _stale(build, facets, settings: Settings, today: date, members: int, rebuild: bool) -> bool:
    dim = settings.embedding.dimensions
    return (
        rebuild
        or build is None
        or not facets
        or len(facets) > settings.facets.max_facets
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

    `rebuild` forces a rebuild (the research map was rebuilt this run). A topic without a membership model or
    without member papers gets no facets, and its Interest queue keeps the plain score order.
    """
    if models is None or not models.membership:
        return {}, {}
    vectors = db.embedding_vectors(settings.embedding.space, settings.embedding.dimensions)
    if not vectors:
        return {}, {}
    ids = np.fromiter(vectors, dtype=np.int64, count=len(vectors))
    matrix = np.stack(list(vectors.values()))
    del vectors
    result, stats = {}, {}
    for topic in profile.active_topics:
        model = models.membership.get(topic.id)
        if model is None:
            continue
        rows = _member_rows(model, matrix)
        if not len(rows):
            stats[topic.id] = {"status": "no_members", "facets": 0, "members": 0}
            continue
        stored = db.topic_facets(topic.id)
        if _stale(db.facet_build(topic.id), stored, settings, today, len(rows), rebuild):
            facets = _rebuild(db, settings, topic.id, ids[rows], matrix[rows], stored, today)
        else:
            centroids = pure.normalize(np.stack([decode_vector(facet.centroid, settings.embedding.dimensions)
                                                 for facet in stored]))
            facet_ids = [facet.id for facet in stored]
            labels = pure.assign(matrix[rows], centroids)
            facets = TopicFacets(
                topic.id, facet_ids, centroids,
                {int(paper_id): facet_ids[label] for paper_id, label in zip(ids[rows].tolist(), labels.tolist())},
                "current",
            )
        result[topic.id] = facets
        stats[topic.id] = {"status": facets.status, "facets": len(facets.ids), "members": len(rows)}
    return result, stats


def _rebuild(
    db: Database, settings: Settings, topic_id: str, member_ids: np.ndarray, member_vectors: np.ndarray,
    stored: list, today: date,
) -> TopicFacets:
    dim = settings.embedding.dimensions
    count = pure.facet_count(len(member_ids), settings.facets.max_facets, MIN_FACET_MEMBERS)
    centroids, labels = pure.cluster_members(member_vectors, count)
    previous = [facet for facet in stored if facet.source == "discovered" and len(facet.centroid) == 2 * dim]
    matched: list[int | None] = [None] * len(centroids)
    if previous:
        old = pure.normalize(np.stack([decode_vector(facet.centroid, dim) for facet in previous]))
        matched = pure.match_facets(labels, pure.assign(member_vectors, old), len(centroids),
                                    [facet.id for facet in previous])
    keywords = title_keywords(db, member_ids, labels, len(centroids))
    sizes = np.bincount(labels, minlength=len(centroids))
    facet_ids = db.replace_topic_facets(
        topic_id,
        [(matched[index], encode_vector(centroids[index]), int(sizes[index]), keywords[index])
         for index in range(len(centroids))],
        built_on=today, embedding_model=settings.embedding.space, dim=dim, members=len(member_ids),
    )
    return TopicFacets(
        topic_id, facet_ids, centroids,
        {int(paper_id): facet_ids[label] for paper_id, label in zip(member_ids.tolist(), labels.tolist())},
        "rebuilt",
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
