"""Queries on the embeddings table, including the joins other areas need on stored vectors."""

from collections.abc import Iterable
from datetime import date
from typing import Any

import numpy as np

from paperglean.models import Bucket, Status
from paperglean.store.base import CHUNK, StoreBase
from paperglean.store.encoding import FLOAT16, decode_vector, encode_vector, placeholders

# Papers that still need a vector in a space: never embedded, or embedded in other spaces only.
_PENDING = """
    FROM papers p LEFT JOIN embeddings e ON e.paper_id = p.id AND e.model = ? AND e.dim = ?
    WHERE (p.status = ? OR e.paper_id IS NULL)
"""


class EmbeddingQueries(StoreBase):
    """Stored paper vectors, keyed by vector space (`model`) and dimensions."""

    def save_embedding(self, paper_id: int, model: str, vector: np.ndarray) -> None:
        blob = encode_vector(vector)
        self.conn.execute(
            """
            INSERT OR IGNORE INTO embeddings (paper_id, model, dim, vector) VALUES (?, ?, ?, ?)
            ON CONFLICT (paper_id, model) DO UPDATE SET dim = excluded.dim, vector = excluded.vector
            WHERE embeddings.dim != excluded.dim
            """,
            (paper_id, model, len(blob) // FLOAT16.itemsize, blob),
        )

    def get_embedding(self, paper_id: int, model: str) -> np.ndarray | None:
        row = self.conn.execute(
            "SELECT dim, vector FROM embeddings WHERE paper_id = ? AND model = ?", (paper_id, model)
        ).fetchone()
        return decode_vector(row["vector"], row["dim"]) if row else None

    def embedding_vectors(self, model: str, dim: int) -> dict[int, np.ndarray]:
        """Every vector in a space, by paper id in ascending order."""
        return {
            row["paper_id"]: decode_vector(row["vector"], dim)
            for row in self.conn.execute(
                "SELECT paper_id, vector FROM embeddings WHERE model = ? AND dim = ? ORDER BY paper_id",
                (model, dim),
            )
        }

    def embedding_vectors_for(self, paper_ids: Iterable[int], model: str, dim: int) -> dict[int, np.ndarray]:
        """The vectors in a space of the given papers that have one."""
        ids = sorted(set(paper_ids))
        vectors = {}
        for start in range(0, len(ids), CHUNK):
            chunk = ids[start:start + CHUNK]
            for row in self.conn.execute(
                f"""
                SELECT paper_id, vector FROM embeddings
                WHERE model = ? AND dim = ? AND paper_id IN ({placeholders(chunk)})
                """,
                (model, dim, *chunk),
            ):
                vectors[row["paper_id"]] = decode_vector(row["vector"], dim)
        return vectors

    def candidate_vectors(
        self, model: str, dim: int, *, feed_since: date, feed_until: date, exclude: frozenset[int],
    ) -> list[tuple[int, np.ndarray]]:
        """(paper id, vector) for embedded pool papers, feed papers only from the window, by paper id."""
        rows = [
            row for row in self.conn.execute(
                """
                SELECT p.id, e.dim, e.vector FROM papers p
                JOIN embeddings e ON e.paper_id = p.id AND e.model = ? AND e.dim = ?
                WHERE p.status = ? AND (p.bucket != ? OR p.paper_date BETWEEN ? AND ?)
                ORDER BY p.id
                """,
                (model, dim, Status.EMBEDDED, Bucket.FEED, feed_since.isoformat(), feed_until.isoformat()),
            )
            if row["id"] not in exclude
        ]
        return [(row["id"], decode_vector(row["vector"], row["dim"])) for row in rows]

    def cluster_member_vectors(self, cluster_id: int, model: str, dim: int) -> list[tuple[int, np.ndarray]]:
        """(paper id, vector) for a cluster's members that have a vector in the space."""
        return [
            (row["paper_id"], decode_vector(row["vector"], dim))
            for row in self.conn.execute(
                """
                SELECT e.paper_id, e.vector FROM paper_clusters pc
                JOIN embeddings e ON e.paper_id = pc.paper_id AND e.model = ? AND e.dim = ?
                WHERE pc.cluster_id = ?
                """, (model, dim, cluster_id),
            )
        ]

    def cluster_member_titles(self, cluster_id: int, model: str, dim: int) -> list[tuple[str, np.ndarray]]:
        """(title, vector) for a cluster's members that have a vector in the space, by paper id."""
        return [
            (row["title"], decode_vector(row["vector"], dim)) for row in self.conn.execute(
                """
                SELECT p.title, e.vector FROM paper_clusters pc JOIN papers p ON p.id = pc.paper_id
                JOIN embeddings e ON e.paper_id = pc.paper_id AND e.model = ? AND e.dim = ?
                WHERE pc.cluster_id = ? ORDER BY pc.paper_id
                """, (model, dim, cluster_id),
            )
        ]

    def cluster_member_papers(self, cluster_id: int, model: str, dim: int) -> list[dict[str, Any]]:
        """A cluster's members that have a vector in the space, by paper id.

        Each row has the paper's id, title, url, arxiv_id, venue, venue_year and paper_date, and its
        decoded `vector`.
        """
        return [
            {**row, "vector": decode_vector(row["vector"], dim)} for row in map(dict, self.conn.execute(
                """
                SELECT p.id, p.title, p.url, p.arxiv_id, p.venue, p.venue_year, p.paper_date, e.vector
                FROM paper_clusters pc JOIN papers p ON p.id = pc.paper_id
                JOIN embeddings e ON e.paper_id = pc.paper_id AND e.model = ? AND e.dim = ?
                WHERE pc.cluster_id = ? ORDER BY p.id
                """, (model, dim, cluster_id),
            ))
        ]

    def most_common_embedding_space(self) -> tuple[str, int] | None:
        """The (model, dim) pair holding the most vectors."""
        row = self.conn.execute(
            "SELECT model, dim FROM embeddings GROUP BY model, dim ORDER BY COUNT(*) DESC LIMIT 1"
        ).fetchone()
        return (row["model"], row["dim"]) if row else None

    def count_missing_embeddings(self, model: str, dim: int) -> int:
        """Papers that are still ingested or have no vector in the space."""
        return self.conn.execute(f"SELECT COUNT(*) {_PENDING}", (model, dim, Status.INGESTED)).fetchone()[0]

    def count_reembeddings(self, model: str, dim: int) -> int:
        """Embedded papers whose only vectors are from other spaces."""
        return self.conn.execute(
            f"SELECT COUNT(*) {_PENDING} AND p.status != ? AND EXISTS "
            "(SELECT 1 FROM embeddings other WHERE other.paper_id = p.id)",
            (model, dim, Status.INGESTED, Status.INGESTED),
        ).fetchone()[0]

    def other_embedding_spaces(self, model: str, dim: int) -> list[tuple[str, int, int]]:
        """(model, dim, papers) for every other space, most papers first."""
        return [tuple(row) for row in self.conn.execute(
            "SELECT model, dim, COUNT(*) FROM embeddings WHERE NOT (model = ? AND dim = ?) "
            "GROUP BY model, dim ORDER BY COUNT(*) DESC",
            (model, dim),
        )]

    def pending_embedding_ids(self, model: str, dim: int) -> list[int]:
        """Ids of papers that need a vector in the space, ascending."""
        return [row["id"] for row in self.conn.execute(
            f"SELECT p.id {_PENDING} ORDER BY p.id", (model, dim, Status.INGESTED),
        ).fetchall()]
