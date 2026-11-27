"""Protocol implemented by each PaperGlean embedding provider."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from random import uniform
from time import monotonic, sleep
from typing import Protocol

import httpx
import numpy as np

from paperglean.papers.rate import USER_AGENT
from paperglean.retry import retry_after

BATCH_SIZE = 32
_ATTEMPTS = 4
_LONGEST_WAIT = 180


class EmbeddingError(RuntimeError):
    """An embedding provider could not return usable vectors."""


class EmbeddingRateLimitError(EmbeddingError):
    """The provider still reports a rate limit after retrying."""


class EmbeddingClient(Protocol):
    """Embed a batch of titles and abstracts using one configured model."""

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return a two-dimensional array in input order with unit-length rows."""
        ...


def normalize_vectors(values: object, count: int, dimensions: int) -> np.ndarray:
    """Check `count` finite vectors of size `dimensions` and return them as unit-length float32 rows."""
    vectors = np.asarray(values, dtype=np.float64)
    if vectors.shape != (count, dimensions) or not np.isfinite(vectors).all():
        raise EmbeddingError(f"Expected {count} finite embeddings of dimension {dimensions}")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise EmbeddingError("Embedding vectors must have a finite, nonzero norm")
    return (vectors / norms).astype(np.float32)


def post_json(
    http: httpx.Client, url: str, *, headers: dict[str, str], payload: dict,
    before_retry: Callable[[], None] | None = None,
) -> dict:
    for attempt in range(_ATTEMPTS):
        delay = float(2**attempt)
        requested_delay = 0.0
        try:
            response = http.post(url, headers=headers, json=payload)
        except httpx.TransportError as exc:
            error = EmbeddingError(f"Embedding request failed ({type(exc).__name__})")
        else:
            if response.is_success:
                return response.json()
            status = response.status_code
            if status == 429:
                error = EmbeddingRateLimitError("Embedding request failed (HTTP 429)")
                delay = 15.0 * 2**attempt
            else:
                error = EmbeddingError(f"Embedding request failed (HTTP {status})")
            if status not in {408, 429} and not 500 <= status < 600:
                raise error
            requested_delay = retry_after(response.headers.get("Retry-After")) or 0.0
        if attempt + 1 == _ATTEMPTS or requested_delay > _LONGEST_WAIT:
            raise error
        if before_retry is not None:
            before_retry()
        wait = requested_delay or delay
        sleep(wait + uniform(0, min(2.0, wait / 4)))


class HttpEmbeddingClient(ABC):
    """Base for providers that call an HTTP API: batching, pacing, retries and normalisation.

    Subclasses implement `embed_batch`, which sends at most `BATCH_SIZE` texts and returns
    their raw vectors in input order, using `post_json` for requests. `post_json` retries
    timeouts, HTTP 408, 429 and 5xx with backoff and Retry-After, and counts retries in
    `retry_count` for the run statistics. `batch_interval` is the minimum seconds between batches.
    """

    batch_interval = 1.0

    def __init__(self, *, model: str, dimensions: int, api_key: str | None = None) -> None:
        self.model = model
        self.dimensions = dimensions
        self.api_key = api_key
        self.retry_count = 0
        self._next_batch = 0.0

    def post_json(self, http: httpx.Client, url: str, *, headers: dict[str, str], payload: dict) -> dict:
        def count_retry() -> None:
            self.retry_count += 1

        return post_json(http, url, headers=headers, payload=payload, before_retry=count_retry)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimensions), dtype=np.float32)
        batches = []
        with httpx.Client(timeout=60.0, headers={"User-Agent": USER_AGENT}) as http:
            for start in range(0, len(texts), BATCH_SIZE):
                batch = texts[start:start + BATCH_SIZE]
                if (delay := self._next_batch - monotonic()) > 0:
                    sleep(delay)
                try:
                    values = self.embed_batch(http, batch)
                    batches.append(normalize_vectors(values, len(batch), self.dimensions))
                except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
                    raise EmbeddingError("Invalid response from embedding provider") from exc
                finally:
                    self._next_batch = monotonic() + self.batch_interval
        return np.concatenate(batches)

    @abstractmethod
    def embed_batch(self, http: httpx.Client, texts: Sequence[str]) -> list:
        """Return one raw vector per text, in input order."""
