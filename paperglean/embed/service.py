"""Store configured embeddings and move ingested papers into the pool."""

import logging
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from hashlib import sha256
from itertools import batched
from typing import Any

from paperglean.config import Settings
from paperglean.embed.base import (
    BATCH_SIZE, EmbeddingClient, EmbeddingError, EmbeddingRateLimitError, normalize_vectors,
)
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
    """Return the number of papers processed and the number of shared cache hits.

    Vectors are stored, and looked up in the shared cache, under the configured vector space
    (`settings.embedding["space"]`), so vectors from different providers or options never mix.
    """
    model = _space(settings)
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
                # Plugin clients may skip normalising; every stored vector must have unit length.
                vectors = normalize_vectors(client.embed(texts), len(batch), dimensions)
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


def _space(settings: Settings) -> str:
    return settings.embedding["space"]


_PENDING = """
    FROM papers p LEFT JOIN embeddings e ON e.paper_id = p.id AND e.model = ? AND e.dim = ?
    WHERE (p.status = ? OR e.paper_id IS NULL)
"""


def embedding_backlog(db: Database, settings: Settings) -> dict[str, Any]:
    """Describe how much of the pool lacks vectors for the configured space and size.

    `reembed` counts papers that were embedded before but not in the current space, which
    happens after a change of provider, model, dimensions or a vector-affecting option.
    `stored` maps each other "space @ dimensions" label found in the database to its paper count.
    """
    space, dimensions = _space(settings), settings.embedding["dimensions"]
    total = db.conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    missing = db.conn.execute(f"SELECT COUNT(*) {_PENDING}", (space, dimensions, Status.INGESTED)).fetchone()[0]
    reembed = db.conn.execute(
        f"SELECT COUNT(*) {_PENDING} AND p.status != ? AND EXISTS "
        "(SELECT 1 FROM embeddings other WHERE other.paper_id = p.id)",
        (space, dimensions, Status.INGESTED, Status.INGESTED),
    ).fetchone()[0]
    stored = {
        f"{row[0]} @ {row[1]}": row[2] for row in db.conn.execute(
            "SELECT model, dim, COUNT(*) FROM embeddings WHERE NOT (model = ? AND dim = ?) "
            "GROUP BY model, dim ORDER BY COUNT(*) DESC",
            (space, dimensions),
        )
    }
    return {
        "space": space, "dimensions": dimensions, "papers": total, "missing": missing, "reembed": reembed,
        "stored": stored,
    }


def describe_backlog(backlog: dict[str, Any]) -> str | None:
    """One sentence on papers to re-embed after an embedding change, or None when there are none."""
    if not backlog["reembed"]:
        return None
    others = ", ".join(backlog["stored"]) or "other settings"
    return (
        f"{backlog['reembed']} of {backlog['papers']} papers have vectors only from {others}, not from "
        f"{backlog['space']} @ {backlog['dimensions']}. Each run re-embeds them as provider limits allow; until "
        "then the gate, research map and Explore use only papers embedded with the current settings."
    )


def embed_pending(db: Database, settings: Settings, client: EmbeddingClient) -> tuple[int, int]:
    """Backfill missing vectors and return the number processed and shared cache hits."""
    space, dimensions = _space(settings), settings.embedding["dimensions"]
    if message := describe_backlog(embedding_backlog(db, settings)):
        logger.warning("Embedding settings changed: %s", message)
    rows = db.conn.execute(
        f"SELECT p.id {_PENDING} ORDER BY p.id", (space, dimensions, Status.INGESTED),
    ).fetchall()
    papers = (paper for row in rows if (paper := db.get_paper(row["id"])) is not None)
    return embed_papers(db, settings, client, papers)
