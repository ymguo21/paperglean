"""Google Gemini embedding provider."""

from collections.abc import Sequence

import httpx

from paperglean.embed.base import HttpEmbeddingClient

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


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

    def _embed_batch(self, http: httpx.Client, texts: Sequence[str]) -> list:
        model = f"models/{self.model.removeprefix('models/')}"
        response = self._post_json(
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
