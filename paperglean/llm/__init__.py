"""Structured calls to the configured language model, through the registered LLM backend."""

from types import MappingProxyType
from typing import TYPE_CHECKING

from paperglean.llm import registry
from paperglean.llm.base import LLMClient, LLMError, LLMOutputError, LLMRequest, LLMResult, Usage
from paperglean.llm.registry import LLMBackend, LLMContext

if TYPE_CHECKING:
    from paperglean.config import Settings

__all__ = [
    "LLMBackend", "LLMClient", "LLMContext", "LLMError", "LLMOutputError", "LLMRequest", "LLMResult", "LLMSession",
    "Usage", "llm_context", "open_llm",
]


def llm_context(settings: "Settings") -> tuple[LLMBackend, LLMContext]:
    """The configured backend and the context its factory receives; raises ConfigError without `LLM_MODEL`."""
    config = settings.llm
    name = config.get("backend", registry.DEFAULT)
    backend = registry.get(name)
    if backend is None:
        from paperglean.config import ConfigError

        raise ConfigError(f"llm.backend {name!r} is not registered (registered: {', '.join(registry.names())})")
    env = settings.env
    ctx = LLMContext(
        backend=backend.name, model=settings.require_llm_model(),
        api_key=env.get(config["api_key_env"]) or None, base_url=env.get(config["base_url_env"]) or None,
        options=MappingProxyType(dict(config.get("options") or {})), env=MappingProxyType(dict(env)),
    )
    return backend, ctx


class LLMSession:
    """A backend client opened for a series of calls; use it as a context manager so the client is closed."""

    def __init__(self, backend: LLMBackend, client: LLMClient):
        self.backend = backend
        self.client = client

    def complete(self, request: LLMRequest) -> LLMResult:
        result = self.client.complete(request)
        if not isinstance(result, LLMResult):
            raise LLMOutputError(f"LLM backend {self.backend.name} returned {type(result).__name__}, not an LLMResult")
        return result

    def close(self) -> None:
        if callable(close := getattr(self.client, "close", None)):
            close()

    def __enter__(self) -> "LLMSession":
        return self

    def __exit__(self, *_) -> None:
        self.close()


def open_llm(settings: "Settings") -> LLMSession:
    """Build the configured backend's client.

    Raises ConfigError without `LLM_MODEL` and a permanent LLMError when the backend needs `LLM_API_KEY` and it is unset.
    """
    backend, ctx = llm_context(settings)
    if backend.requires_api_key(ctx) and not ctx.api_key:
        raise LLMError(f"Missing {settings.llm['api_key_env']}")
    return LLMSession(backend, backend.factory(ctx))
