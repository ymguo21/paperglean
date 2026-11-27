"""The built-in backend: OpenAI's Responses API, or any server that implements it at `LLM_BASE_URL`."""

import json

from openai import APIConnectionError, APIError, APIStatusError, OpenAI

from paperglean.llm.base import LLMError, LLMOutputError, LLMRequest, LLMResult, Usage
from paperglean.llm.registry import LLMContext

TIMEOUT = 180


class ResponsesClient:
    """One OpenAI SDK client; the SDK's own retries are off, because callers decide what to retry."""

    def __init__(self, ctx: LLMContext):
        self.model = ctx.model
        self._client = OpenAI(api_key=ctx.api_key, base_url=ctx.base_url, max_retries=0, timeout=TIMEOUT)

    def complete(self, request: LLMRequest) -> LLMResult:
        extra = {} if request.max_output_tokens is None else {"max_output_tokens": request.max_output_tokens}
        try:
            response = self._client.responses.create(
                model=self.model,
                input=[
                    {"role": "developer", "content": request.instructions},
                    {"role": "user", "content": request.input},
                ],
                text={"format": {
                    "type": "json_schema", "name": request.name, "strict": True, "schema": request.schema,
                }},
                reasoning={"effort": request.effort},
                store=False,
                **extra,
            )
        except APIStatusError as exc:
            status = exc.status_code
            raise LLMError(type(exc).__name__, transient=status == 429 or status >= 500, status_code=status) from None
        except APIError as exc:
            raise LLMError(type(exc).__name__, transient=isinstance(exc, APIConnectionError)) from None
        usage = Usage()
        if (used := response.usage) is not None:
            cached = used.input_tokens_details.cached_tokens if used.input_tokens_details is not None else 0
            usage = Usage(used.input_tokens, cached, used.output_tokens)
        if response.status != "completed":
            raise LLMOutputError(f"response status is {response.status}", usage=usage)
        try:
            output = json.loads(response.output_text)
        except ValueError:
            raise LLMOutputError("reply is not valid JSON", usage=usage) from None
        if not isinstance(output, dict):
            raise LLMOutputError("reply is not a JSON object", usage=usage)
        return LLMResult(output, usage)

    def close(self) -> None:
        self._client.close()


def create(ctx: LLMContext) -> ResponsesClient:
    return ResponsesClient(ctx)
