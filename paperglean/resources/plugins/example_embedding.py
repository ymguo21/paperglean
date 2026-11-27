"""Example PaperGlean embedding provider: a Text Embeddings Inference server's native `/embed` route.

PaperGlean does not load this file. To use it, or to start a provider for another service, copy
it into `<PAPERGLEAN_HOME>/shared/plugins/` (by default `user/shared/plugins/`) and select it:

    # user/<user_id>/settings.yaml
    embedding:
      provider: tei
      model: BAAI/bge-base-en-v1.5     # the model the server runs; it labels the stored vectors
      dimensions: 768                  # the model's vector size
      options:
        tei:
          prompt_name: null            # a prompt defined by the model, e.g. classification

    # user/shared/.env
    EMBED_BASE_URL=http://localhost:8080   # default when unset
    EMBED_API_KEY=                         # only for a server behind a token

`paperglean check` names the provider, tests it with one request and reports the file if
importing it fails. TEI also serves the OpenAI-compatible route, so the built-in `openai`
provider with `EMBED_BASE_URL=http://localhost:8080/v1` works too; this file shows how to write a
provider for a service whose API differs.

Rules for providers:
- The factory receives an `EmbeddingContext` (model, dimensions, api_key, base_url, validated
  options, env) and returns an object whose `embed(texts)` gives a float32 array of shape
  `(len(texts), dimensions)` with unit-length rows. Subclassing `HttpEmbeddingClient` provides
  batching, retries with backoff, Retry-After handling and normalisation.
- Raise `EmbeddingError` for a failed request and `EmbeddingRateLimitError` when the service still
  rate-limits after retries; the daily run then stops embedding and continues the next day.
- List options that change the vectors in `vector_options`: changing one re-embeds the pool
  instead of mixing vectors. Never print or log `ctx.api_key` or `ctx.env`.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from paperglean.plugin import EmbeddingContext, HttpEmbeddingClient, embedding_provider

DEFAULT_URL = "http://localhost:8080"


class TeiClient(HttpEmbeddingClient):
    batch_interval = 0.0  # a local server needs no pause between batches

    def __init__(self, ctx: EmbeddingContext) -> None:
        super().__init__(model=ctx.model, dimensions=ctx.dimensions, api_key=ctx.api_key)
        self.url = (ctx.base_url or DEFAULT_URL).rstrip("/") + "/embed"
        self.prompt_name = ctx.options["prompt_name"]

    def embed_batch(self, http: httpx.Client, texts: Sequence[str]) -> list:
        payload: dict[str, Any] = {"inputs": list(texts), "normalize": True, "truncate": True}
        if self.prompt_name:
            payload["prompt_name"] = self.prompt_name
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        return self.post_json(http, self.url, headers=headers, payload=payload)


def options(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate `embedding.options.tei`; raise ValueError to reject it."""
    unknown = set(raw) - {"prompt_name"}
    if unknown:
        raise ValueError(f"unknown options {', '.join(sorted(map(str, unknown)))} (allowed: prompt_name)")
    prompt_name = raw.get("prompt_name")
    if prompt_name is not None and (not isinstance(prompt_name, str) or not prompt_name.strip()):
        raise ValueError("prompt_name must be a nonempty string or null")
    return {"prompt_name": prompt_name}


@embedding_provider("tei", options=options, needs_api_key=False, vector_options=("prompt_name",))
def create(ctx: EmbeddingContext) -> TeiClient:
    return TeiClient(ctx)
