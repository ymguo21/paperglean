"""OpenAI embeddings endpoint, served by OpenAI or any compatible server at EMBED_BASE_URL."""

from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from paperglean.embed.base import EmbeddingError, HttpEmbeddingClient
from paperglean.embed.registry import EmbeddingContext

DEFAULT_BASE_URL = "https://api.openai.com/v1"
_FIXED_FIELDS = {"model", "input", "encoding_format", "dimensions"}


class OpenAIEmbeddingClient(HttpEmbeddingClient):
    def __init__(
        self, *, api_key: str | None, model: str, dimensions: int, base_url: str | None = None,
        send_dimensions: bool = True, extra_body: Mapping[str, Any] | None = None,
    ):
        super().__init__(api_key=api_key, model=model, dimensions=dimensions)
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        # text-embedding-ada-002 has a fixed size and OpenAI rejects the parameter for it.
        self.send_dimensions = send_dimensions and model != "text-embedding-ada-002"
        self.extra_body = dict(extra_body or {})

    def embed_batch(self, http: httpx.Client, texts: Sequence[str]) -> list:
        payload = {**self.extra_body, "model": self.model, "input": list(texts), "encoding_format": "float"}
        if self.send_dimensions:
            payload["dimensions"] = self.dimensions
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        response = self.post_json(http, f"{self.base_url}/embeddings", headers=headers, payload=payload)
        items = sorted(response["data"], key=lambda item: item["index"])
        if [item["index"] for item in items] != list(range(len(texts))):
            raise EmbeddingError("Embedding response indices do not match the batch")
        return [item["embedding"] for item in items]


def options(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate `embedding.options.openai`.

    `send_dimensions: false` omits the `dimensions` request field for servers and models that
    reject it; `embedding.dimensions` must then equal the model's native size. `extra_body` adds
    fields to every request, such as a task or input type that some servers accept.
    """
    unknown = set(raw) - {"send_dimensions", "extra_body"}
    if unknown:
        raise ValueError(
            f"unknown options {', '.join(sorted(map(str, unknown)))} (allowed: send_dimensions, extra_body)"
        )
    send = raw.get("send_dimensions", True)
    if type(send) is not bool:
        raise ValueError("send_dimensions must be true or false")
    extra = raw.get("extra_body", {})
    if not isinstance(extra, Mapping) or not all(isinstance(key, str) for key in extra):
        raise ValueError("extra_body must be a mapping of request fields")
    if fixed := sorted(_FIXED_FIELDS & set(extra)):
        raise ValueError(f"extra_body cannot set {', '.join(fixed)}; use embedding.model and embedding.dimensions")
    return {"send_dimensions": send, "extra_body": dict(extra)}


def needs_api_key(ctx: EmbeddingContext) -> bool:
    """api.openai.com needs a key; a compatible server at EMBED_BASE_URL may not."""
    return not ctx.base_url


def create(ctx: EmbeddingContext) -> OpenAIEmbeddingClient:
    return OpenAIEmbeddingClient(
        api_key=ctx.api_key, model=ctx.model, dimensions=ctx.dimensions, base_url=ctx.base_url,
        send_dimensions=ctx.options["send_dimensions"], extra_body=ctx.options["extra_body"],
    )
