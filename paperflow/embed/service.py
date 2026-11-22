"""Store configured embeddings and move ingested papers into the pool."""

import logging
from collections.abc import Iterable
from itertools import batched

import numpy as np

from paperflow.config import Settings
from paperflow.embed.base import BATCH_SIZE, EmbeddingClient, EmbeddingError, EmbeddingRateLimitError
from paperflow.models import Paper, Status
from paperflow.store.db import Database

logger = logging.getLogger(__name__)


def embed_papers(
    db: Database, settings: Settings, client: EmbeddingClient, papers: Iterable[Paper]
) -> int:
    """Ensure the supplied papers have vectors for the configured model."""
    model = settings.embedding["model"]
    dimensions = settings.embedding["dimensions"]
    work = []
    count = 0
    with db.transaction():
        for paper in papers:
            vector = db.get_embedding(paper.id, model)
            if vector is None or vector.shape != (dimensions,):
                work.append(paper)
            elif paper.status == Status.INGESTED:
                current = db.get_paper(paper.id)
                if current is not None and current.status == Status.INGESTED:
                    db.set_status(paper.id, Status.EMBEDDED)
                    count += 1

    for batch in batched(work, BATCH_SIZE):
        texts = [f"{paper.title}\n{paper.abstract}" for paper in batch]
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
        with db.transaction():
            for paper, vector in zip(batch, vectors, strict=True):
                db.save_embedding(paper.id, model, vector)
                if paper.status == Status.INGESTED:
                    current = db.get_paper(paper.id)
                    if current is not None and current.status == Status.INGESTED:
                        db.set_status(paper.id, Status.EMBEDDED)
        count += len(batch)
    return count


def embed_pending(db: Database, settings: Settings, client: EmbeddingClient) -> int:
    """Backfill missing vectors for this model and return the number processed."""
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
