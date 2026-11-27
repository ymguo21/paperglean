"""Google Gemini embedding provider."""

import re
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from paperglean.embed.base import HttpEmbeddingClient
from paperglean.embed.registry import EmbeddingContext

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
# Gemini task types, e.g. CLASSIFICATION, CLUSTERING, SEMANTIC_SIMILARITY, RETRIEVAL_DOCUMENT.
# Only the form is checked so new types work without a PaperGlean release.
TASK_TYPE = re.compile(r"[A-Z][A-Z_]*")


class GoogleEmbeddingClient(HttpEmbeddingClient):
    batch_interval = 4.0

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-embedding-001",
        dimensions: int = 768,
        task_type: str = "CLASSIFICATION",
        base_url: str | None = None,
    ) -> None:
        super().__init__(model=model, dimensions=dimensions, api_key=api_key)
        self.task_type = task_type
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")

    def embed_batch(self, http: httpx.Client, texts: Sequence[str]) -> list:
        model = f"models/{self.model.removeprefix('models/')}"
        response = self.post_json(
            http,
            f"{self.base_url}/{model}:batchEmbedContents",
            headers={"x-goog-api-key": self.api_key},
            payload={
                "requests": [
                    {
                        "model": model,
                        "content": {"parts": [{"text": text}]},
                        "taskType": self.task_type,
                        "outputDimensionality": self.dimensions,
                    }
                    for text in texts
                ]
            },
        )
        return [item["values"] for item in response["embeddings"]]


def options(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate `embedding.options.google`."""
    unknown = set(raw) - {"task_type"}
    if unknown:
        raise ValueError(f"unknown options {', '.join(sorted(map(str, unknown)))} (allowed: task_type)")
    task_type = raw.get("task_type", "CLASSIFICATION")
    if not isinstance(task_type, str) or not TASK_TYPE.fullmatch(task_type):
        raise ValueError("task_type must be a Gemini task type such as CLASSIFICATION or SEMANTIC_SIMILARITY")
    return {"task_type": task_type}


def create(ctx: EmbeddingContext) -> GoogleEmbeddingClient:
    return GoogleEmbeddingClient(
        api_key=ctx.api_key, model=ctx.model, dimensions=ctx.dimensions,
        task_type=ctx.options["task_type"], base_url=ctx.base_url,
    )
