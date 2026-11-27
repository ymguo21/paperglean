"""Store configured embeddings and move ingested papers into the pool."""

import logging
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from hashlib import sha256
from itertools import batched

import numpy as np

from paperglean.config import Settings
from paperglean.embed.base import BATCH_SIZE, EmbeddingClient, EmbeddingError, EmbeddingRateLimitError
from paperglean.models import Paper, Status
from paperglean.paths import lock_directory, shared_paths
from paperglean.store.db import Database, decode_vector, encode_vector
from paperglean.store.migrations import Migration, Schema, migrate, run_script

logger = logging.getLogger(__name__)

_CACHE_SCHEMA = Schema(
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


@contextmanager
def _embedding_cache() -> Iterator[sqlite3.Connection]:
    path = shared_paths().embeddings
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=5)) as cache:
        with lock_directory(path.parent):
            migrate(cache, _CACHE_SCHEMA, path)
            cache.execute("PRAGMA journal_mode = WAL").fetchone()
        yield cache


def _mark_embedded(db: Database, paper: Paper) -> bool:
    if paper.status == Status.INGESTED:
        current = db.get_paper(paper.id)
        if current is not None and current.status == Status.INGESTED:
            db.set_status(paper.id, Status.EMBEDDED)
            return True
    return False


def embed_papers(
    db: Database, settings: Settings, client: EmbeddingClient, papers: Iterable[Paper]
) -> tuple[int, int]:
    """Return the number of papers processed and the number of shared cache hits."""
    model = settings.embedding["model"]
    dimensions = settings.embedding["dimensions"]
    work = []
    count = 0
    with db.transaction():
        for paper in papers:
            vector = db.get_embedding(paper.id, model)
            if vector is None or vector.shape != (dimensions,):
                work.append(paper)
            elif _mark_embedded(db, paper):
                count += 1
    if not work:
        return count, 0

    with _embedding_cache() as cache:
        hits = []
        misses = []
        for paper in work:
            text = f"{paper.title}\n{paper.abstract}"
            digest = sha256(text.encode("utf-8")).hexdigest()
            row = cache.execute(
                "SELECT vector FROM embeddings WHERE model = ? AND dim = ? AND text_sha256 = ?",
                (model, dimensions, digest),
            ).fetchone()
            if row is None:
                misses.append((paper, text, digest))
            else:
                hits.append((paper, decode_vector(row[0], dimensions)))
        with db.transaction(immediate=True):
            for paper, vector in hits:
                db.save_embedding(paper.id, model, vector)
                _mark_embedded(db, paper)
        count += len(hits)

        for batch in batched(misses, BATCH_SIZE):
            texts = [text for _, text, _ in batch]
            try:
                vectors = client.embed(texts)
                if vectors.shape != (len(batch), dimensions) or not np.isfinite(vectors).all():
                    raise EmbeddingError("Embedding client returned an invalid batch")
            except EmbeddingRateLimitError as exc:
                logger.warning("Embedding paused after provider rate limits: %s", exc)
                break
            except EmbeddingError as exc:
                logger.warning("Embedding failed for %d papers: %s", len(batch), exc)
                continue
            with cache:
                cache.executemany(
                    "INSERT OR IGNORE INTO embeddings (model, dim, text_sha256, vector) VALUES (?, ?, ?, ?)",
                    ((model, dimensions, digest, encode_vector(vector))
                     for (_, _, digest), vector in zip(batch, vectors, strict=True)),
                )
            with db.transaction(immediate=True):
                for (paper, _, _), vector in zip(batch, vectors, strict=True):
                    db.save_embedding(paper.id, model, vector)
                    _mark_embedded(db, paper)
            count += len(batch)
    return count, len(hits)


def embed_pending(db: Database, settings: Settings, client: EmbeddingClient) -> tuple[int, int]:
    """Backfill missing vectors and return the number processed and shared cache hits."""
    rows = db.conn.execute(
        """
        SELECT p.id FROM papers p
        LEFT JOIN embeddings e ON e.paper_id = p.id AND e.model = ?
        WHERE p.status = ? OR e.dim IS NULL OR e.dim != ?
        ORDER BY p.id
        """,
        (settings.embedding["model"], Status.INGESTED, settings.embedding["dimensions"]),
    ).fetchall()
    papers = (paper for row in rows if (paper := db.get_paper(row["id"])) is not None)
    return embed_papers(db, settings, client, papers)
