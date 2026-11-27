"""The structured call every LLM backend performs, and the errors it raises."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx


@dataclass(frozen=True)
class Usage:
    """Tokens one call used: prompt tokens, the part of them served from the provider's cache, and output tokens."""

    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.input_tokens + other.input_tokens, self.cached_tokens + other.cached_tokens,
                     self.output_tokens + other.output_tokens)


@dataclass(frozen=True, kw_only=True)
class LLMRequest:
    """One structured call: system-level `instructions`, the user `input`, and the JSON `schema` the reply must match.

    `name` names the schema (some APIs require one). `effort` is the reasoning effort (`low`, `medium`, `high`, ...).
    `max_output_tokens` caps the reply when set.
    """

    name: str
    instructions: str
    input: str
    schema: Mapping[str, Any]
    effort: str
    max_output_tokens: int | None = None


@dataclass(frozen=True)
class LLMResult:
    """The parsed JSON object the model returned, and the tokens the call used."""

    output: Any
    usage: Usage = field(default_factory=Usage)


class LLMError(RuntimeError):
    """A call failed. `transient` is True when the provider was unreachable, timed out, rate-limited or had a server
    error, so the same request may succeed later; False when the request itself was refused (for example HTTP 400 or
    401). `status_code` is the HTTP status when there was one. Messages must never contain credentials.
    """

    def __init__(self, message: str, *, transient: bool = False, status_code: int | None = None,
                 usage: Usage | None = None):
        super().__init__(message)
        self.transient = transient
        self.status_code = status_code
        self.usage = usage or Usage()

    @classmethod
    def from_http(cls, exc: httpx.HTTPError) -> "LLMError":
        """Classify an httpx error: transport errors, timeouts, HTTP 408, 429 and 5xx are transient."""
        if isinstance(exc, httpx.HTTPStatusError):
            status = exc.response.status_code
            return cls(f"HTTP {status}", transient=status in (408, 429) or status >= 500, status_code=status)
        return cls(type(exc).__name__, transient=isinstance(exc, httpx.TransportError))


class LLMOutputError(LLMError):
    """The call completed but its reply is unusable (incomplete, refused, or not a JSON object).

    Callers may retry these; `usage` reports the tokens the call still cost.
    """


class LLMClient(Protocol):
    """What a backend factory returns. `close()` is optional and runs when PaperGlean is done with the client."""

    def complete(self, request: LLMRequest) -> LLMResult: ...
