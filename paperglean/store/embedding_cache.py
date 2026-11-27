"""The shared embedding cache: vectors by text hash, shared by every user on the machine.

It is a separate SQLite file (`user/shared/embeddings.sqlite3`) with its own schema version.
"""

import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np

from paperglean.paths import lock_directory
from paperglean.store.encoding import decode_vector, encode_vector
from paperglean.store.migrations import Migration, Schema, migrate, run_script, schema_version

EMBEDDING_CACHE = Schema(
    name="shared embedding cache",
    create="""
        CREATE TABLE IF NOT EXISTS embeddings (
            model TEXT NOT NULL,
            dim INTEGER NOT NULL,
            text_sha256 TEXT NOT NULL,
            vector BLOB NOT NULL,
            PRIMARY KEY (model, dim, text_sha256)
        );
    """,
    migrations=(
        # Frozen: the only shape the cache had before versioning.
        Migration(1, "Adopt the unversioned cache", lambda conn: run_script(conn, """
            CREATE TABLE IF NOT EXISTS embeddings (
                model TEXT NOT NULL,
                dim INTEGER NOT NULL,
                text_sha256 TEXT NOT NULL,
                vector BLOB NOT NULL,
                PRIMARY KEY (model, dim, text_sha256)
            );
        """)),
    ),
)


class EmbeddingCache:
    """Look up and add vectors in an open cache file."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    @property
    def schema_version(self) -> int:
        return schema_version(self.conn)

    def lookup(self, model: str, dim: int, text_sha256: str) -> np.ndarray | None:
        row = self.conn.execute(
            "SELECT vector FROM embeddings WHERE model = ? AND dim = ? AND text_sha256 = ?",
            (model, dim, text_sha256),
        ).fetchone()
        return None if row is None else decode_vector(row[0], dim)

    def add(self, model: str, dim: int, vectors: Iterable[tuple[str, np.ndarray]]) -> None:
        """Store (text hash, vector) pairs that are not cached yet, committing them together."""
        with self.conn:
            self.conn.executemany(
                "INSERT OR IGNORE INTO embeddings (model, dim, text_sha256, vector) VALUES (?, ?, ?, ?)",
                ((model, dim, digest, encode_vector(vector)) for digest, vector in vectors),
            )


@contextmanager
def open_embedding_cache(path: Path) -> Iterator[EmbeddingCache]:
    """Open the cache, migrating it under the directory lock, and close it afterwards."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=5)) as cache:
        with lock_directory(path.parent):
            migrate(cache, EMBEDDING_CACHE, path)
            cache.execute("PRAGMA journal_mode = WAL").fetchone()
        yield EmbeddingCache(cache)
