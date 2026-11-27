"""Example PaperGlean LLM backend: an OpenAI-compatible Chat Completions endpoint (`POST {base}/chat/completions`).

PaperGlean does not load this file. To use it, or to start a backend for another protocol, copy it into
`<PAPERGLEAN_HOME>/shared/plugins/` (by default `user/shared/plugins/`) and select it:

    # user/<user_id>/settings.yaml
    llm:
      backend: chat_completions
      options:
        chat_completions:
          send_reasoning_effort: false   # true for reasoning models that accept `reasoning_effort`
          timeout: 180                   # seconds per request
          extra_body: {}                 # extra request fields the server accepts, e.g. {temperature: 0}

    # user/shared/.env
    LLM_MODEL=qwen3:32b                  # the model name the server expects
    LLM_BASE_URL=http://localhost:11434/v1   # the part before /chat/completions; unset: api.openai.com
    LLM_API_KEY=                         # optional when LLM_BASE_URL is set

Most local and hosted servers speak this protocol (Ollama, vLLM, llama.cpp, LM Studio, OpenRouter and other
gateways). The server must support structured output (`response_format` with a JSON schema); `paperglean check`
makes one such call and reports what went wrong.

Rules for backends:
- The factory receives an `LLMContext` (model, api_key, base_url, validated options, env) and returns an object
  whose `complete(request)` makes one call and returns `LLMResult(output, usage)`, where `output` is the parsed
  JSON object. An optional `close()` runs when PaperGlean is done with the client.
- Make exactly one attempt. Raise `LLMError(transient=True)` when the provider is unreachable, times out,
  rate-limits or has a server error (`LLMError.from_http` classifies httpx errors), `LLMError` for any other
  refused request, and `LLMOutputError` when the call completed but the reply is unusable. PaperGlean retries
  invalid replies, counts tokens and stops the daily run after repeated outages.
- Never print or log `ctx.api_key` or `ctx.env`, and keep them out of error messages.
"""

import json
from collections.abc import Mapping
from typing import Any

import httpx

from paperglean.plugin import LLMContext, LLMError, LLMOutputError, LLMRequest, LLMResult, Usage, llm_backend

DEFAULT_URL = "https://api.openai.com/v1"
_RESERVED = {"model", "messages", "response_format", "reasoning_effort", "max_completion_tokens", "stream"}


def options(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate `llm.options.chat_completions`."""
    allowed = {"send_reasoning_effort", "timeout", "extra_body"}
    if unknown := set(raw) - allowed:
        names = ", ".join(sorted(map(str, unknown)))
        raise ValueError(f"unknown options {names} (allowed: {', '.join(sorted(allowed))})")
    send_effort = raw.get("send_reasoning_effort", False)
    if not isinstance(send_effort, bool):
        raise ValueError("send_reasoning_effort must be true or false")
    timeout = raw.get("timeout", 180)
    if isinstance(timeout, bool) or not isinstance(timeout, int | float) or timeout <= 0:
        raise ValueError("timeout must be a positive number of seconds")
    extra = raw.get("extra_body") or {}
    if not isinstance(extra, Mapping) or _RESERVED & set(extra):
        raise ValueError(f"extra_body must be a mapping without {', '.join(sorted(_RESERVED))}")
    return {"send_reasoning_effort": send_effort, "timeout": float(timeout), "extra_body": dict(extra)}


class ChatCompletionsClient:
    def __init__(self, ctx: LLMContext) -> None:
        self.model = ctx.model
        self.url = (ctx.base_url or DEFAULT_URL).rstrip("/") + "/chat/completions"
        self.options = ctx.options
        headers = {"Authorization": f"Bearer {ctx.api_key}"} if ctx.api_key else {}
        self.http = httpx.Client(headers=headers, timeout=ctx.options["timeout"])

    def complete(self, request: LLMRequest) -> LLMResult:
        payload: dict[str, Any] = {
            **self.options["extra_body"],
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.instructions},
                {"role": "user", "content": request.input},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": request.name, "strict": True, "schema": dict(request.schema)},
            },
        }
        if self.options["send_reasoning_effort"]:
            payload["reasoning_effort"] = request.effort
        if request.max_output_tokens is not None:
            payload["max_completion_tokens"] = request.max_output_tokens
        try:
            response = self.http.post(self.url, json=payload)
            response.raise_for_status()
            body = response.json()
        except httpx.HTTPError as exc:
            raise LLMError.from_http(exc) from None
        except ValueError:
            raise LLMError("the server did not return JSON") from None
        used = body.get("usage") or {}
        usage = Usage(
            used.get("prompt_tokens") or 0, (used.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
            used.get("completion_tokens") or 0,
        )
        try:
            choice = body["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError):
            raise LLMOutputError("the reply has no choices", usage=usage) from None
        if message.get("refusal"):
            raise LLMOutputError("the model refused", usage=usage)
        if choice.get("finish_reason") not in (None, "stop"):
            raise LLMOutputError(f"generation stopped: {choice['finish_reason']}", usage=usage)
        try:
            output = json.loads(message.get("content") or "")
        except ValueError:
            raise LLMOutputError("reply is not valid JSON", usage=usage) from None
        if not isinstance(output, dict):
            raise LLMOutputError("reply is not a JSON object", usage=usage)
        return LLMResult(output, usage)

    def close(self) -> None:
        self.http.close()


@llm_backend("chat_completions", options=options, needs_api_key=lambda ctx: ctx.base_url is None)
def create(ctx: LLMContext) -> ChatCompletionsClient:
    return ChatCompletionsClient(ctx)
