# LLM backends

PaperGlean asks a language model for four things: a screening of each candidate paper (summary,
topic and quality score), a short name for each research-map cluster, topic themes that
`paperglean discover` drafts from the cards you engaged with outside your topics, and, in
`paperglean check`, a connectivity test. Each is one **structured call**: instructions, an input text and a JSON schema
go in, and a JSON object matching the schema comes back. An LLM backend is the code that makes that
call over one provider protocol.

PaperGlean ships one backend, `openai_responses`, for OpenAI's Responses API and servers that
implement it. Other protocols come from plugins. The example plugin
[`example_llm_backend.py`](../paperglean/resources/plugins/example_llm_backend.py) speaks the
OpenAI-compatible Chat Completions protocol that most local and hosted servers offer.

## Choose a backend

| Backend | Use it for | Key |
|---|---|---|
| `openai_responses` (default) | OpenAI models, and any server that implements the Responses API (`POST {base}/responses`) with JSON-schema output | `LLM_API_KEY` required |
| `chat_completions` (example plugin) | Servers that speak Chat Completions (`POST {base}/chat/completions`) with `response_format` JSON schemas: vLLM, Ollama, llama.cpp, LM Studio, OpenRouter and most gateways | Required for api.openai.com; optional when `LLM_BASE_URL` is set |
| another plugin backend | A provider with its own API | Up to the plugin |

`paperglean check` names the configured backend, where it came from and the model, lists the
backends plugins added, and tests the endpoint with one structured call through the backend, the
same path screening uses.

## Settings

The backend and its options live in `user/<user_id>/settings.yaml`; the model, key and endpoint live
in `user/shared/.env`, as before.

```yaml
# user/<user_id>/settings.yaml
llm:
  backend: openai_responses        # or a plugin backend's name
  options: {}                      # per backend: llm.options.<backend>; only the selected backend's are used
  reasoning: { effort: high }      # reasoning effort for screening (cluster names always use low)
  training_cutoff: null            # the model's training cutoff, for paperglean health
```

```sh
# user/shared/.env
LLM_MODEL=...                      # required
LLM_API_KEY=...                    # required unless the backend says otherwise
LLM_BASE_URL=...                   # unset: the backend's default endpoint
```

Every key is optional in `settings.yaml`; the bundled defaults in
`paperglean/resources/settings.yaml` apply otherwise. A settings file or `.env` written before
backends became pluggable selects `openai_responses` and sends exactly the same screening and
cluster-name requests as before: the same roles (`developer` instructions, `user` paper), a strict
`text.format` JSON schema, `reasoning.effort`, `store=False`, no SDK retries and a 180-second
timeout. Only `paperglean check` changed: it now makes a structured call instead of a free-text one.

An unknown `llm.backend`, or an `llm.options` entry for an unregistered backend, is rejected with the
registered names and the plugins that failed to load. `openai_responses` takes no options.

## Use the Chat Completions example

1. Copy `paperglean/resources/plugins/example_llm_backend.py` to `user/shared/plugins/` (or
   `$PAPERGLEAN_HOME/shared/plugins/`).
2. Select it and, if needed, set its options:

   ```yaml
   llm:
     backend: chat_completions
     options:
       chat_completions:
         send_reasoning_effort: false   # true for reasoning models that accept `reasoning_effort`
         timeout: 180
         extra_body: {}                 # extra request fields, e.g. {temperature: 0}
   ```
3. Set `LLM_MODEL` and `LLM_BASE_URL` (for example `http://localhost:8000/v1` for vLLM) in
   `user/shared/.env`, and run `paperglean check`.

The server must support JSON-schema structured output. Screening quality depends on the model:
calibrate it with [Quality review](../playbooks/quality-review.md) before relying on its scores.

## Write a backend

A backend is a factory registered under a lowercase name. It receives an `LLMContext` and returns a
client whose `complete(request)` makes one call.

```python
import httpx

from paperglean.plugin import LLMContext, LLMError, LLMOutputError, LLMRequest, LLMResult, Usage, llm_backend


class MyClient:
    def __init__(self, ctx: LLMContext):
        self.model = ctx.model
        self.http = httpx.Client(headers={"x-api-key": ctx.api_key or ""}, timeout=180)

    def complete(self, request: LLMRequest) -> LLMResult:
        payload = {"model": self.model, "system": request.instructions, "prompt": request.input,
                   "schema": dict(request.schema), "effort": request.effort}
        try:
            response = self.http.post("https://llm.example.org/v1/generate", json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError.from_http(exc) from None       # transient for outages, permanent otherwise
        body = response.json()
        usage = Usage(body["tokens_in"], body.get("tokens_cached", 0), body["tokens_out"])
        if body["status"] != "done":
            raise LLMOutputError(f"generation {body['status']}", usage=usage)
        return LLMResult(body["json"], usage)

    def close(self) -> None:                             # optional
        self.http.close()


@llm_backend("my_llm", env=("MY_LLM_REGION",))
def create(ctx: LLMContext) -> MyClient:
    return MyClient(ctx)
```

What the registry and `paperglean.plugin` provide:

- `llm_backend(name, *, options=None, needs_api_key=True, env=())` registers the decorated function
  or class. A second backend with the same name, or a name that is not lowercase letters, digits and
  `_`, raises an error that says where the existing one came from.
- `LLMContext` carries `backend`, `model` (`LLM_MODEL`), `api_key` (`LLM_API_KEY`, None when unset),
  `base_url` (`LLM_BASE_URL`, None when unset), `options` (validated) and `env`. Never print or log
  `api_key` or `env`, and keep them out of error messages.
- `LLMRequest` carries `name` (a schema name such as `paper_screening`), `instructions`, `input`,
  `schema`, `effort` and `max_output_tokens` (None: no cap).
- `LLMResult(output, usage)`: `output` is the parsed JSON object; `Usage(input_tokens,
  cached_tokens, output_tokens)` feeds the token counts in `paperglean status`.
- `options` validates `llm.options.<name>` and returns the mapping the factory receives, with
  defaults filled in. Raise `ValueError` to reject a value; PaperGlean prefixes the setting's path.
  Without a validator, any option is rejected.
- `needs_api_key=False` lets the backend run without `LLM_API_KEY`; a function of the `LLMContext`
  decides per configuration (the example needs a key only for the default endpoint).
- `env=` declares extra credentials, read from the environment or `user/shared/.env` into
  `ctx.env`; `paperglean check` warns when one is unset.

### Errors and retries

Make exactly one attempt per `complete` call. PaperGlean decides what to retry:

| Raise | When | What PaperGlean does |
|---|---|---|
| `LLMError(..., transient=True)` | Unreachable, timeout, rate limit, server error | The paper stays eligible for a later run; after 3 such failures in a row the daily run stops |
| `LLMError(...)` | Any other refused request (bad key, unknown model, HTTP 400) | The paper is marked `screen_failed`; no retry |
| `LLMOutputError(..., usage=...)` | The call completed but the reply is incomplete, refused or not a JSON object | Retried once (`invalid_output_retries`), tokens counted |

`LLMError.from_http(exc)` classifies httpx errors: transport errors, timeouts, HTTP 408, 429 and
5xx are transient. Pass `status_code=` when there is one; `check` shows it. Output that parses but
fails the screening schema or the rubric's checks is retried the same way as `LLMOutputError`.

### Test a backend offline

Load the plugin in `plugin_scope` and answer its HTTP requests with `respx` (or inject an
`httpx.MockTransport`), as `tests/test_llm_rubrics.py` does for the example:

```python
from dataclasses import replace

import respx
from paperglean.config import load_settings
from paperglean.llm import LLMRequest, open_llm
from paperglean.testing import plugin_scope


def test_my_backend(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("LLM_API_KEY", "fake")
    with plugin_scope() as scope, respx.mock:
        scope.load("my_plugins/my_llm.py")
        respx.post("https://llm.example.org/v1/generate").respond(
            json={"status": "done", "json": {"reply": "OK"}, "tokens_in": 3, "tokens_out": 1})
        settings = load_settings(shared_only=True)      # bundled defaults, no user directory needed
        settings = replace(settings, llm=replace(settings.llm, backend="my_llm"))
        with open_llm(settings) as session:
            result = session.complete(LLMRequest(name="t", instructions="i", input="x", schema={}, effort="low"))
        assert result.output == {"reply": "OK"}
```

`scope.load` raises the plugin's own exception, and everything the plugin registered is removed
when the scope exits.
