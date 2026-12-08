# Embedding providers

PaperGlean embeds each paper's title and abstract once. The vectors drive each topic's Membership
Model (which papers belong to it), the research map behind Explore, and the "similar papers" evidence on cards. An embedding
provider is the code that sends text to a model and returns those vectors. PaperGlean uses
Gemini embedding models through the built-in `google` provider, and plugins can add others.

| Provider | Use it for | Key |
|---|---|---|
| `google` (default) | Gemini embedding models, such as `gemini-embedding-001`, through the Gemini API | `EMBED_API_KEY` required |
| a plugin provider | Another embedding service, or a model you run yourself | Up to the plugin |

`paperglean check` lists the providers that plugins added, tests the configured one with a single
request, and reports the vector size it received.

## Settings

The provider, model and vector size live in `user/<user_id>/settings.yaml`; keys and endpoints live
in `user/shared/.env`.

```yaml
# user/<user_id>/settings.yaml
embedding:
  provider: google               # google, or a plugin provider's name
  model: gemini-embedding-001    # EMBED_MODEL in .env overrides this
  dimensions: 768                # vector size requested from the provider (default 768)
  options:                       # per provider; only the selected provider's block is used
    google:
      task_type: CLASSIFICATION  # Gemini task type
```

```sh
# user/shared/.env
EMBED_API_KEY=...                # Gemini API key, sent as x-goog-api-key
EMBED_BASE_URL=...               # optional; a relay or proxy for the Gemini API (unset: Google's endpoint)
EMBED_MODEL=...                  # optional; overrides embedding.model
```

Every key is optional in `settings.yaml`; the bundled defaults in
`paperglean/resources/settings.yaml` apply otherwise. Unknown keys and unknown options are rejected
with a message naming them.

## Write a provider

A provider is a factory registered under a lowercase name. It receives an `EmbeddingContext` and
returns a client whose `embed(texts)` returns a float32 NumPy array of shape
`(len(texts), ctx.dimensions)` with unit-length rows, in input order.

Start from [`paperglean/resources/plugins/example_embedding.py`](../paperglean/resources/plugins/example_embedding.py),
a working provider for the native route of a Text Embeddings Inference server. Copy it into
`user/shared/plugins/<name>.py` (or `$PAPERGLEAN_HOME/shared/plugins/`) and adapt it. PaperGlean
imports plugin files before it reads settings, so `embedding.provider` can name your provider.

```python
from paperglean.plugin import EmbeddingContext, HttpEmbeddingClient, embedding_provider


def options(raw):                                   # validates embedding.options.my_service
    unknown = set(raw) - {"input_type"}
    if unknown:
        raise ValueError(f"unknown options {', '.join(sorted(unknown))} (allowed: input_type)")
    return {"input_type": raw.get("input_type", "document")}


class MyClient(HttpEmbeddingClient):
    def __init__(self, ctx: EmbeddingContext):
        super().__init__(model=ctx.model, dimensions=ctx.dimensions, api_key=ctx.api_key)
        self.input_type = ctx.options["input_type"]

    def embed_batch(self, http, texts):             # at most 32 texts; return raw vectors in order
        response = self.post_json(
            http, "https://api.example.org/v1/embed",
            headers={"Authorization": f"Bearer {self.api_key}"},
            payload={"model": self.model, "texts": list(texts), "input_type": self.input_type},
        )
        return response["vectors"]


@embedding_provider("my_service", options=options, vector_options=("input_type",))
def create(ctx: EmbeddingContext) -> MyClient:
    return MyClient(ctx)
```

What the registry and `paperglean.plugin` provide:

- `embedding_provider(name, *, options=None, needs_api_key=True, vector_options=())` registers the
  decorated function or class. A second provider with the same name, or a name that is not
  lowercase letters, digits and `_`, raises an error that says where the existing one came from.
- `EmbeddingContext` carries `provider`, `model`, `dimensions`, `api_key` (from `EMBED_API_KEY`,
  None when unset), `base_url` (from `EMBED_BASE_URL`, None when unset), `options` (validated) and
  `env`. Never print or log `api_key` or `env`.
- `options` validates `embedding.options.<name>` and returns the mapping the factory receives,
  with defaults filled in. Raise `ValueError` to reject a value; PaperGlean prefixes the message
  with the setting's path. Without a validator, any option is rejected.
- `needs_api_key=False` lets the provider run without `EMBED_API_KEY`. Pass a function of the
  `EmbeddingContext` instead to decide per configuration, for example to need a key only for a
  hosted endpoint and not for a local server at `EMBED_BASE_URL`.
- `vector_options` names the options that change the vectors the model returns (a task or input
  type, a prompt). See "Switching" below.
- `HttpEmbeddingClient` batches texts, pauses `batch_interval` seconds between batches, retries
  timeouts, HTTP 408, 429 and 5xx with backoff and `Retry-After`, counts retries for the run
  statistics, and normalises the rows. Implement `embed_batch` and call `post_json`.
- `normalize_vectors(values, count, dimensions)` checks shape and finiteness and returns unit-length
  float32 rows, for providers that do not use `HttpEmbeddingClient`.
- Raise `EmbeddingError` when a request fails and `EmbeddingRateLimitError` when the service still
  rate-limits after retries. The daily run skips a failed batch and retries it the next day; a
  rate limit stops embedding for the run.

Rows are normalised again before they are stored, so a provider that returns raw vectors still
works, but the shape must match `embedding.dimensions`. A provider that runs a model in-process
(for example with sentence-transformers) belongs in a plugin that installs its own dependencies;
PaperGlean core adds none.

Test a provider offline with `respx`, as `tests/test_embedding_providers.py` does for the example.

## Switching provider, model, dimensions or options

Each stored vector carries a label and a size. The label is:

- the model name for `google`;
- `<provider>:<model>` for a plugin provider;
- followed by `(option=value, ...)` for each `vector_options` entry that differs from its default,
  for example `gemini-embedding-001 (task_type=CLUSTERING)`.

Everything that reads vectors (the Membership Models, the research map, Explore and card
evidence) uses only vectors with the current label and size, so vectors from different settings
never mix. When you change the label or the size:

1. `paperglean check` warns under "Embedding vectors" how many papers have vectors only from the
   old settings, and which labels are stored.
2. Each daily run logs the same warning (in `user/<user_id>/data/logs/daily.err.log` for scheduled runs) and
   re-embeds those papers as the provider's limits allow. A large pool can take more than one run; meanwhile the Membership Models train, and
   the research map is rebuilt, from the papers already re-embedded, and the Interest loop and Explore
   see only those papers.
3. The research map is rebuilt from scratch under the new label: cluster ids and labels are not
   carried over from the old map, so cluster names are regenerated and Explore hit rates start
   again.

The shared cache (`user/shared/embeddings.sqlite3`) is keyed by label, size and text, so users on
the same settings share vectors and switching back to earlier settings reuses cached vectors
without provider calls. Vectors stored under the old label stay in the user's database.

Changing only the size under the same label replaces each paper's stored vector rather than
keeping both, so switching sizes back and forth is served from the shared cache.

The label does not record the endpoint, so moving `EMBED_BASE_URL` between Google's API and a
relay keeps the stored vectors. Do this only when both return the same vectors.
