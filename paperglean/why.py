"""Record why a paper became a candidate and explain it on its card."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from paperglean.membership import topic_seed_ids
from paperglean.profile import Profile
from paperglean.store.db import Database

NEIGHBORS = 3


@dataclass(frozen=True, kw_only=True)
class _Item:
    paper_id: int
    kind: str  # seed or rated
    title: str
    topic: str | None
    ref: str | None
    interest: int | None


def _vectors(db: Database, paper_ids: Iterable[int], model: str, dim: int) -> dict[int, np.ndarray]:
    vectors = {}
    for paper_id, vector in db.embedding_vectors_for(paper_ids, model, dim).items():
        norm = np.linalg.norm(vector)
        if norm:
            vectors[paper_id] = vector / norm
    return vectors


class Evidence:
    """Active topic seeds and Interest-rated cards, ready for nearest-neighbor lookups."""

    def __init__(self, db: Database, profile: Profile, model: str, dim: int):
        self.db, self.model, self.dim = db, model, dim
        titles = {}
        items = []
        for topic_id, ids in topic_seed_ids(db, profile).items():
            for paper_id in sorted(ids):
                items.append(_Item(paper_id=paper_id, kind="seed", title="", topic=topic_id, ref=None, interest=None))
        for row in db.interest_rated_cards():
            items.append(_Item(
                paper_id=row["paper_id"], kind="rated", title=row["title"], topic=None,
                ref=f"{row['run_date']}/{row['card_no']}", interest=row["interest"],
            ))
        titles.update(db.paper_titles([item.paper_id for item in items if item.kind == "seed"]))
        vectors = _vectors(db, (item.paper_id for item in items), model, dim)
        self.items = [
            item if item.kind != "seed" else _Item(**{**item.__dict__, "title": titles.get(item.paper_id, "")})
            for item in items if item.paper_id in vectors
        ]
        self.matrix = (
            np.stack([vectors[item.paper_id] for item in self.items]) if self.items else np.empty((0, dim))
        )

    def vector(self, paper_id: int) -> np.ndarray | None:
        return _vectors(self.db, (paper_id,), self.model, self.dim).get(paper_id)

    def nearest(self, paper_id: int, *, topic: str | None = None) -> list[dict[str, Any]]:
        """Return the closest seeds (of `topic` when given) and rated cards, excluding the paper."""
        vector = self.vector(paper_id)
        if vector is None or not self.items:
            return []
        similarity = self.matrix @ vector
        neighbors, seen = [], set()
        for index in np.argsort(-similarity, kind="stable"):
            item = self.items[index]
            if item.paper_id == paper_id or item.paper_id in seen:
                continue
            if item.kind == "seed" and topic is not None and item.topic != topic:
                continue
            seen.add(item.paper_id)
            neighbors.append({
                "kind": item.kind, "paper_id": item.paper_id, "title": item.title, "topic": item.topic,
                "ref": item.ref, "interest": item.interest, "similarity": round(float(similarity[index]), 3),
            })
            if len(neighbors) == NEIGHBORS:
                break
        return neighbors


def _coverage(selection: Mapping[str, Any], queue: str) -> dict[str, Any]:
    """The pick's recorded scores, with `queue`, the slot it filled after its path: a feed id or `published` (all the
    topic's published venues together) for Interest, a venue for Explore."""
    nearest = selection.get("nearest_covered")
    fields = (
        "tier", "tier_size", "score", "coverage_gain", "fallback", "pre_quality", "interest", "membership", "covered",
        "path", "venue", "mode", "quality_weight", "diversity", "interest_prior", "interest_evidence",
        "initial_max_gain", "tau", "cluster_id", "cluster_kind", "diversity_rank", "quality_rank",
    )
    return {
        key: selection[key] for key in fields if key in selection
    } | {
        "queue": queue.split(".", 1)[-1],
        "nearest_covered": {"title": nearest["title"], "similarity": nearest["similarity"]} if nearest else None,
    }


def _embedding_model(db: Database) -> tuple[str, int] | None:
    if (meta := db.research_map()) is not None:
        return meta.embedding_model, meta.dim
    return db.most_common_embedding_space()


class WhyReader:
    """Turn a screening's selection snapshot into the card's explanation."""

    def __init__(self, db: Database, profile: Profile):
        self.db = db
        self.profile = profile
        self.names = {topic.id: topic.name for topic in profile.topics}
        self.active = {topic.id for topic in profile.active_topics}
        self.clusters = db.cluster_names()
        self._evidence: Evidence | None | bool = False

    def _current_evidence(self) -> Evidence | None:
        if self._evidence is False:
            model = _embedding_model(self.db)
            self._evidence = Evidence(self.db, self.profile, *model) if model else None
        return self._evidence

    def _legacy(self, row: Mapping[str, Any]) -> dict[str, Any]:
        """Rebuild what we can for cards screened before selections were recorded."""
        topic = row["queue_topic"] or row["gate_topic_id"]
        evidence = self._current_evidence()
        return {
            "method": "interest" if row["path"] == "interest" else "random",
            "pool": None,
            "topics": [{"id": topic, "score": row["gate_score"], "rank": None}]
            if topic and row["gate_score"] is not None else [],
            "neighbors": evidence.nearest(
                row["paper_id"], topic=row["queue_topic"] if row["path"] == "interest" else None,
            ) if evidence else [],
        }

    def why(self, row: Mapping[str, Any], output: dict[str, Any]) -> dict[str, Any]:
        recorded = bool(row["selection_json"])
        selection = json.loads(row["selection_json"]) if recorded else self._legacy(row)
        cluster = selection.get("cluster")
        if cluster is not None:
            label, keywords = self.clusters.get(cluster["id"], (None, []))
            cluster = {
                "id": cluster["id"], "label": label, "keywords": cluster.get("keywords") or keywords,
                "kind": cluster["kind"], "liked": cluster["liked"], "disliked": cluster["disliked"],
                "near_topics": [self.names.get(topic, topic) for topic in cluster["near_topics"]],
                # Selections recorded before gate-scored kinds and passed-over counts, before Explore drew core
                # clusters (`map_kind`), or before interest tiers (`tier` to `recent_days`), lack these: None.
                "interest_share": cluster.get("interest_share"), "passed_over": cluster.get("passed_over"),
                "map_kind": cluster.get("map_kind"), "tier": cluster.get("tier"), "interest": cluster.get("interest"),
                "recent_cards": cluster.get("recent_cards"), "recent_days": cluster.get("recent_days"),
                # Picks this run made from the cluster before this one; None before clusters could repeat in a day.
                "run_picks": cluster.get("run_picks"),
            }
        screened_topic = row["topic_id"] if row["topic_id"] in self.active else None
        queue_topic = row["queue_topic"] if row["path"] == "interest" else None
        # The stored ids decide, as in the daily run's `adjacent` count, even if a topic was deactivated since.
        matches = row["topic_id"] == queue_topic if queue_topic else None
        return {
            "recorded": recorded,
            "method": selection["method"],
            "pool": selection.get("pool"),
            "topics": [
                {"id": entry["id"], "name": self.names.get(entry["id"], entry["id"]),
                 "score": entry["score"], "rank": entry.get("rank")}
                for entry in selection.get("topics", [])
            ],
            "neighbors": [
                {key: value for key, value in neighbor.items() if key != "paper_id"}
                | {"topic": self.names.get(neighbor["topic"], neighbor["topic"]) if neighbor["topic"] else None}
                for neighbor in selection.get("neighbors", [])
            ],
            "cluster": cluster,
            # How Select scored an Interest card from the Reserve, for cards selected before the Interest loop; None
            # for other methods.
            "select": {key: selection[key] for key in ("score", "factors", "quality", "interest")}
            if selection["method"] == "select" else None,
            # The shared pick score, or the original Interest coverage score for older Cards.
            "coverage": _coverage(selection, row["queue"]) if selection["method"] == "coverage" else None,
            "screening": {
                "topic_id": screened_topic,
                "topic": self.names[screened_topic] if screened_topic else "Other",
                "matches": matches,
                "reason": output["topic"]["reason"],
                # An Interest card picked by the ranking gate that screening placed outside its queue's topic: it did
                # not count toward that topic's quota. Membership decides for cards the Interest loop or Select took.
                "adjacent": matches is False and selection["method"] == "interest",
                "queue_topic_id": queue_topic,
                "queue_topic": self.names.get(queue_topic, queue_topic) if queue_topic else None,
                # The active topic a Card the Screening left outside your topics was moved to when that topic was first
                # activated, because its Membership Model takes the paper; None otherwise.
                "relabeled_to": self.names[row["relabeled_topic"]] if row["relabeled_topic"] in self.active else None,
            },
        }
