"""Record why a paper became a candidate and explain it on its card."""

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from paperglean.gate import topic_seed_ids
from paperglean.profile import Profile
from paperglean.store.db import Database, decode_vector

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
    ids = sorted(set(paper_ids))
    vectors = {}
    for start in range(0, len(ids), 500):
        chunk = ids[start:start + 500]
        for row in db.conn.execute(
            f"""
            SELECT paper_id, vector FROM embeddings
            WHERE model = ? AND dim = ? AND paper_id IN ({', '.join('?' * len(chunk))})
            """,
            (model, dim, *chunk),
        ):
            vector = decode_vector(row["vector"], dim)
            norm = np.linalg.norm(vector)
            if norm:
                vectors[row["paper_id"]] = vector / norm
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
        for row in db.conn.execute(
            """
            SELECT s.paper_id, s.run_date, s.card_no, f.interest, p.title
            FROM feedback f JOIN screenings s USING (paper_id) JOIN papers p ON p.id = f.paper_id
            WHERE s.card_no IS NOT NULL AND f.interest IS NOT NULL ORDER BY s.paper_id
            """
        ):
            items.append(_Item(
                paper_id=row["paper_id"], kind="rated", title=row["title"], topic=None,
                ref=f"{row['run_date']}/{row['card_no']}", interest=row["interest"],
            ))
        seed_ids = [item.paper_id for item in items if item.kind == "seed"]
        for start in range(0, len(seed_ids), 500):
            chunk = seed_ids[start:start + 500]
            titles.update(db.conn.execute(
                f"SELECT id, title FROM papers WHERE id IN ({', '.join('?' * len(chunk))})", chunk,
            ).fetchall())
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


def _embedding_model(db: Database) -> tuple[str, int] | None:
    row = db.conn.execute(
        "SELECT embedding_model AS model, dim FROM research_map WHERE id = 1"
    ).fetchone() or db.conn.execute(
        "SELECT model, dim FROM embeddings GROUP BY model, dim ORDER BY COUNT(*) DESC LIMIT 1"
    ).fetchone()
    return (row["model"], row["dim"]) if row else None


class WhyReader:
    """Turn a screening's selection snapshot into the card's explanation."""

    def __init__(self, db: Database, profile: Profile):
        self.db = db
        self.profile = profile
        self.names = {topic.id: topic.name for topic in profile.topics}
        self.active = {topic.id for topic in profile.active_topics}
        self.clusters = {
            row["id"]: (row["label"], json.loads(row["keywords_json"]))
            for row in db.conn.execute("SELECT id, label, keywords_json FROM clusters")
        }
        self._evidence: Evidence | None | bool = False

    def _current_evidence(self) -> Evidence | None:
        if self._evidence is False:
            model = _embedding_model(self.db)
            self._evidence = Evidence(self.db, self.profile, *model) if model else None
        return self._evidence

    def _legacy(self, row: sqlite3.Row) -> dict[str, Any]:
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

    def why(self, row: sqlite3.Row, output: dict[str, Any]) -> dict[str, Any]:
        recorded = bool(row["selection_json"])
        selection = json.loads(row["selection_json"]) if recorded else self._legacy(row)
        cluster = selection.get("cluster")
        if cluster is not None:
            label, keywords = self.clusters.get(cluster["id"], (None, []))
            cluster = {
                "id": cluster["id"], "label": label, "keywords": cluster.get("keywords") or keywords,
                "kind": cluster["kind"], "liked": cluster["liked"], "disliked": cluster["disliked"],
                "near_topics": [self.names.get(topic, topic) for topic in cluster["near_topics"]],
            }
        screened_topic = row["topic_id"] if row["topic_id"] in self.active else None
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
            "screening": {
                "topic_id": screened_topic,
                "topic": self.names[screened_topic] if screened_topic else "Other",
                "matches": screened_topic == row["queue_topic"] if row["path"] == "interest" and row["queue_topic"]
                else None,
                "reason": output["topic"]["reason"],
            },
        }
