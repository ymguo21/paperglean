"""Store configured embeddings and move ingested papers into the pool."""

import logging
from collections.abc import Iterable
from contextlib import AbstractContextManager
from hashlib import sha256
from itertools import batched
from typing import Any

from paperglean.config import Settings
from paperglean.embed.base import (
    BATCH_SIZE, EmbeddingClient, EmbeddingError, EmbeddingRateLimitError, normalize_vectors,
)
from paperglean.models import Paper, Status
from paperglean.paths import shared_paths
from paperglean.store.db import Database
from paperglean.store.embedding_cache import EmbeddingCache, open_embedding_cache

logger = logging.getLogger(__name__)

def _embedding_cache() -> AbstractContextManager[EmbeddingCache]:
    return open_embedding_cache(shared_paths().embeddings)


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
            vector = cache.lookup(model, dimensions, digest)
            if vector is None:
                misses.append((paper, text, digest))
            else:
                hits.append((paper, vector))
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
            cache.add(model, dimensions, (
                (digest, vector) for (_, _, digest), vector in zip(batch, vectors, strict=True)
            ))
            with db.transaction(immediate=True):
                for (paper, _, _), vector in zip(batch, vectors, strict=True):
                    db.save_embedding(paper.id, model, vector)
                    _mark_embedded(db, paper)
            count += len(batch)
    return count, len(hits)


def _space(settings: Settings) -> str:
    return settings.embedding["space"]


def embedding_backlog(db: Database, settings: Settings) -> dict[str, Any]:
    """Describe how much of the pool lacks vectors for the configured space and size.

    `reembed` counts papers that were embedded before but not in the current space, which
    happens after a change of provider, model, dimensions or a vector-affecting option.
    `stored` maps each other "space @ dimensions" label found in the database to its paper count.
    """
    space, dimensions = _space(settings), settings.embedding["dimensions"]
    total = db.count_papers()
    missing = db.count_missing_embeddings(space, dimensions)
    reembed = db.count_reembeddings(space, dimensions)
    stored = {f"{model} @ {dim}": papers for model, dim, papers in db.other_embedding_spaces(space, dimensions)}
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
    ids = db.pending_embedding_ids(space, dimensions)
    papers = (paper for paper_id in ids if (paper := db.get_paper(paper_id)) is not None)
    return embed_papers(db, settings, client, papers)
