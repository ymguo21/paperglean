"""Queries on the research map: the research_map row, clusters and paper_clusters."""

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import date
from typing import Any

import numpy as np

from paperglean.store.base import CHUNK, StoreBase
from paperglean.store.encoding import FLOAT16, placeholders, utc_now
from paperglean.store.feedback import DISLIKED, ENGAGED
from paperglean.store.records import Cluster, ResearchMap

# A published card the user marked read without engaging with it or rating it 1-2, for the alias `f` of
# `feedback`: the Explore bandit's zero reward, weaker evidence than an explicit dislike. Never NULL.
PASSED_OVER = f"(f.read = 1 AND NOT COALESCE({ENGAGED}, 0) AND NOT COALESCE({DISLIKED}, 0))"


class ResearchMapQueries(StoreBase):
    """The clustered research map and how cards and feedback fall into it."""

    def research_map(self) -> ResearchMap | None:
        row = self.conn.execute("SELECT * FROM research_map WHERE id = 1").fetchone()
        if row is None:
            return None
        return ResearchMap(
            version=row["version"], built_on=row["built_on"], embedding_model=row["embedding_model"],
            dim=row["dim"], papers=row["papers"],
        )

    def has_clusters(self) -> bool:
        return self.conn.execute("SELECT 1 FROM clusters LIMIT 1").fetchone() is not None

    def replace_research_map(
        self, clusters: Iterable[tuple[int, int, int, bytes, list[str], str | None]],
        members: Iterable[tuple[int, int]], *, built_on: date, embedding_model: str, dim: int, papers: int,
    ) -> None:
        """Replace every cluster and membership and record the rebuild, in one transaction.

        `clusters` holds (id, area, size, encoded centroid, keywords, label); `members` holds (paper id, cluster id).
        """
        with self.transaction() as conn:
            conn.execute("DELETE FROM paper_clusters")
            conn.execute("DELETE FROM clusters")
            conn.executemany(
                "INSERT INTO clusters (id, area, size, centroid, keywords_json, label) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    (cluster_id, area, size, centroid, json.dumps(keywords, ensure_ascii=False), label)
                    for cluster_id, area, size, centroid, keywords, label in clusters
                ),
            )
            conn.executemany("INSERT INTO paper_clusters (paper_id, cluster_id) VALUES (?, ?)", members)
            conn.execute(
                """
                INSERT INTO research_map (id, version, built_on, embedding_model, dim, papers)
                VALUES (1, ?, ?, ?, ?, ?)
                ON CONFLICT (id) DO UPDATE SET version = excluded.version, built_on = excluded.built_on,
                    embedding_model = excluded.embedding_model, dim = excluded.dim, papers = excluded.papers
                """,
                (utc_now(), built_on.isoformat(), embedding_model, dim, papers),
            )

    def add_cluster_members(self, paper_ids: Sequence[int], cluster_ids: Sequence[int]) -> None:
        """Place papers in clusters and grow the clusters' sizes, in one transaction."""
        with self.transaction() as conn:
            conn.executemany(
                "INSERT INTO paper_clusters (paper_id, cluster_id) VALUES (?, ?)",
                zip(paper_ids, cluster_ids, strict=True),
            )
            conn.executemany(
                "UPDATE clusters SET size = size + ? WHERE id = ?",
                ((added, cluster_id) for cluster_id, added in Counter(cluster_ids).items()),
            )

    def cluster_centroids(self) -> list[tuple[int, bytes, str | None]]:
        """(id, encoded centroid, label) for every cluster, by id."""
        return [
            (row["id"], row["centroid"], row["label"])
            for row in self.conn.execute("SELECT id, centroid, label FROM clusters ORDER BY id").fetchall()
        ]

    def cluster_centroid(self, cluster_id: int) -> bytes | None:
        """A cluster's encoded centroid; its length tells which dimensions it was built with."""
        row = self.conn.execute("SELECT centroid FROM clusters WHERE id = ?", (cluster_id,)).fetchone()
        return row["centroid"] if row else None

    def cluster_areas(self) -> dict[int, int]:
        """Each cluster's area, by cluster id."""
        return {row["id"]: row["area"] for row in self.conn.execute("SELECT id, area FROM clusters ORDER BY id")}

    def cluster_keywords(self) -> dict[int, list[str]]:
        """Each cluster's keywords, by cluster id."""
        return {
            row["id"]: json.loads(row["keywords_json"])
            for row in self.conn.execute("SELECT id, keywords_json FROM clusters")
        }

    def get_cluster_keywords(self, cluster_id: int) -> list[str]:
        return json.loads(self.conn.execute(
            "SELECT keywords_json FROM clusters WHERE id = ?", (cluster_id,)
        ).fetchone()[0])

    def cluster_names(self) -> dict[int, tuple[str | None, list[str]]]:
        """Each cluster's (label, keywords)."""
        return {
            row["id"]: (row["label"], json.loads(row["keywords_json"]))
            for row in self.conn.execute("SELECT id, label, keywords_json FROM clusters")
        }

    def clusters_by_id(self, cluster_ids: Iterable[int]) -> dict[int, Cluster]:
        ids = sorted(set(cluster_ids))
        if not ids:
            return {}
        return {
            row["id"]: Cluster(
                id=row["id"], area=row["area"], size=row["size"], label=row["label"],
                keywords=json.loads(row["keywords_json"]),
            )
            for row in self.conn.execute(
                f"SELECT id, area, size, label, keywords_json FROM clusters WHERE id IN ({placeholders(ids)})",
                ids,
            )
        }

    def unlabeled_clusters(self, cluster_ids: Iterable[int]) -> list[int]:
        """The given clusters that have no label, by id."""
        ids = sorted(set(cluster_ids))
        if not ids:
            return []
        return [
            row["id"] for row in self.conn.execute(
                f"SELECT id FROM clusters WHERE label IS NULL AND id IN ({placeholders(ids)}) ORDER BY id",
                ids,
            )
        ]

    def set_cluster_label(self, cluster_id: int, label: str) -> None:
        self.conn.execute("UPDATE clusters SET label = ? WHERE id = ?", (label, cluster_id))

    def count_clusters_and_areas(self) -> tuple[int, int]:
        clusters, areas = self.conn.execute("SELECT COUNT(*), COUNT(DISTINCT area) FROM clusters").fetchone()
        return clusters, areas

    def clustered_paper_ids(self) -> set[int]:
        return {row[0] for row in self.conn.execute("SELECT paper_id FROM paper_clusters")}

    def paper_clusters(self, paper_ids: Iterable[int] | None = None) -> dict[int, int]:
        """Map papers to their cluster ids: every placed paper, or only the given ones."""
        if paper_ids is None:
            return dict(self.conn.execute("SELECT paper_id, cluster_id FROM paper_clusters").fetchall())
        ids = list(paper_ids)
        clusters = {}
        for start in range(0, len(ids), CHUNK):
            chunk = ids[start:start + CHUNK]
            clusters.update(self.conn.execute(
                f"SELECT paper_id, cluster_id FROM paper_clusters WHERE paper_id IN ({placeholders(chunk)})",
                chunk,
            ).fetchall())
        return clusters

    def paper_cluster_names(self) -> dict[int, dict[str, Any]]:
        """Each placed paper's cluster as {id, label, keywords}, by paper id."""
        return {
            row["paper_id"]: {"id": row["id"], "label": row["label"], "keywords": json.loads(row["keywords_json"])}
            for row in self.conn.execute(
                """
                SELECT pc.paper_id, c.id, c.label, c.keywords_json
                FROM paper_clusters pc JOIN clusters c ON c.id = pc.cluster_id
                """
            )
        }

    def cluster_ratings(self, *, path: str | None = None) -> dict[int, tuple[int, int, int]]:
        """(engaged, disliked, passed over) published cards by cluster, for clusters with any of them.

        Engaged and disliked follow `ENGAGED` and `DISLIKED`; passed over are cards marked read that are neither.
        With `path` (`interest` or `explore`), only the cards of that reading path count.
        """
        return {
            row["cluster_id"]: (row["liked"], row["disliked"], row["passed_over"])
            for row in self.conn.execute(
                f"""
                SELECT pc.cluster_id,
                       SUM(CASE WHEN {ENGAGED} THEN 1 ELSE 0 END) AS liked,
                       SUM(CASE WHEN {DISLIKED} THEN 1 ELSE 0 END) AS disliked,
                       SUM(CASE WHEN {PASSED_OVER} THEN 1 ELSE 0 END) AS passed_over
                FROM feedback f
                JOIN screenings s ON s.paper_id = f.paper_id AND s.card_no IS NOT NULL
                JOIN paper_clusters pc ON pc.paper_id = f.paper_id
                WHERE ? IS NULL OR s.path = ?
                GROUP BY pc.cluster_id
                HAVING liked + disliked + passed_over > 0
                """, (path, path),
            )
        }

    def clustered_vectors(self, model: str, dim: int) -> tuple[np.ndarray, np.ndarray]:
        """(cluster id per paper, float32 vectors) for every placed paper with a vector in the space.

        One pass over the stored vectors, decoded in a single buffer, for scoring the whole map at once.
        """
        rows = self.conn.execute(
            """
            SELECT pc.cluster_id, e.vector FROM paper_clusters pc
            JOIN embeddings e ON e.paper_id = pc.paper_id AND e.model = ? AND e.dim = ?
            ORDER BY pc.paper_id
            """, (model, dim),
        ).fetchall()
        clusters = np.fromiter((row[0] for row in rows), dtype=np.int64, count=len(rows))
        buffer = b"".join(row[1] for row in rows)
        if len(buffer) != len(rows) * dim * FLOAT16.itemsize:
            raise ValueError("Embedding BLOB length does not match its dimension")
        vectors = np.frombuffer(buffer, dtype=FLOAT16).reshape(len(rows), dim).astype(np.float32)
        return clusters, vectors

    def explore_clusters_used(self, run_date: date) -> set[int]:
        """Clusters of the papers screened on the Explore path on a day."""
        return {
            row[0] for row in self.conn.execute(
                """
                SELECT pc.cluster_id FROM screenings s JOIN paper_clusters pc USING (paper_id)
                WHERE s.run_date = ? AND s.path = 'explore'
                """, (run_date.isoformat(),),
            )
        }

    def explore_cards_by_cluster(self, start: date, end: date) -> dict[int, int]:
        """Published Explore cards per cluster (by the current map) with a run date from `start` to before `end`."""
        return dict(self.conn.execute(
            """
            SELECT pc.cluster_id, COUNT(*) FROM screenings s JOIN paper_clusters pc USING (paper_id)
            WHERE s.path = 'explore' AND s.card_no IS NOT NULL AND s.run_date >= ? AND s.run_date < ?
            GROUP BY pc.cluster_id
            """, (start.isoformat(), end.isoformat()),
        ).fetchall())

    def rated_cluster_cards(self) -> list[dict[str, Any]]:
        """Interest-rated cards of clustered papers, highest rating and newest first.

        Each row has cluster_id, run_date, card_no, paper_id, path, topic_id, suggested_topic, interest, title
        and url.
        """
        return [dict(row) for row in self.conn.execute(
            """
            SELECT pc.cluster_id, s.run_date, s.card_no, s.paper_id, s.path, s.topic_id, s.suggested_topic,
                   f.interest, p.title, p.url
            FROM feedback f
            JOIN screenings s ON s.paper_id = f.paper_id AND s.card_no IS NOT NULL
            JOIN paper_clusters pc ON pc.paper_id = f.paper_id
            JOIN papers p ON p.id = f.paper_id
            WHERE f.interest IS NOT NULL
            ORDER BY f.interest DESC, s.run_date DESC, s.card_no
            """
        )]

    def count_liked_cards_and_clusters(self) -> tuple[int, int]:
        """Engaged cards (`ENGAGED`) and the distinct clusters they fall in."""
        cards, clusters = self.conn.execute(
            f"""
            SELECT COUNT(*), COUNT(DISTINCT pc.cluster_id) FROM feedback f
            JOIN screenings s ON s.paper_id = f.paper_id AND s.card_no IS NOT NULL
            LEFT JOIN paper_clusters pc ON pc.paper_id = f.paper_id
            WHERE {ENGAGED}
            """
        ).fetchone()
        return cards, clusters
