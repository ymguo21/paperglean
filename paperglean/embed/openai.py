"""OpenAI text embedding provider."""

from collections.abc import Sequence

import httpx

from paperglean.embed.base import EmbeddingError, HttpEmbeddingClient


class OpenAIEmbeddingClient(HttpEmbeddingClient):
    def __init__(self, *, api_key: str, model: str, dimensions: int, base_url: str | None = None):
        super().__init__(api_key=api_key, model=model, dimensions=dimensions)
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")

    def _embed_batch(self, http: httpx.Client, texts: Sequence[str]) -> list:
        payload = {"model": self.model, "input": list(texts), "encoding_format": "float"}
        if self.model != "text-embedding-ada-002":
            payload["dimensions"] = self.dimensions
        response = self._post_json(
            http,
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            payload=payload,
        )
        items = sorted(response["data"], key=lambda item: item["index"])
        if [item["index"] for item in items] != list(range(len(texts))):
            raise EmbeddingError("Embedding response indices do not match the batch")
        return [item["embedding"] for item in items]
