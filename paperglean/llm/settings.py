"""The `llm` settings section and how PaperGlean calls the screening LLM.

The backend, its options, the reasoning effort and the training cutoff are user settings. The
model, API key and endpoint live in `user/shared/.env` under the variable names below, and the
values marked fixed are part of the software. Backends come from `paperglean.llm.registry`, so
plugins must be loaded first.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from paperglean.settings import ConfigError, Section, iso_date, mapping, register, text
from paperglean.settings.legacy import SubscriptReads
from paperglean.sources.registry import plugin_hint

API_KEY_ENV = "LLM_API_KEY"
MODEL_ENV = "LLM_MODEL"        # required for screening
BASE_URL_ENV = "LLM_BASE_URL"  # unset: the backend's default endpoint (https://api.openai.com/v1)
STORE = False                  # fixed: never ask the provider to keep requests
INVALID_OUTPUT_RETRIES = 1     # fixed: retries after output that fails the schema


@dataclass(frozen=True, kw_only=True)
class ReasoningSettings:
    effort: str


@dataclass(frozen=True, kw_only=True)
class LLMSettings(SubscriptReads):
    backend: str
    options: Mapping[str, Any]  # the selected backend's validated options
    reasoning: ReasoningSettings
    training_cutoff: date | None
    model: str | None = None  # from LLM_MODEL in .env; None when unset or credentials were not loaded
    invalid_output_retries: int = INVALID_OUTPUT_RETRIES  # fixed in code, not read from settings.yaml

    api_key_env = property(lambda self: API_KEY_ENV)
    model_env = property(lambda self: MODEL_ENV)
    base_url_env = property(lambda self: BASE_URL_ENV)
    store = property(lambda self: STORE)

    def require_model(self) -> str:
        """The model from `LLM_MODEL`; raises ConfigError when it is not set."""
        return text(self.model, MODEL_ENV)


def _backend(raw: dict) -> tuple[str, Mapping[str, Any]]:
    """Validate `llm.backend` and `llm.options` against the registered LLM backends (plugins included)."""
    from paperglean.llm import registry as backends

    name = raw.get("backend")
    backend = backends.get(name)
    if backend is None:
        raise ConfigError(f"llm.backend must be one of {', '.join(backends.names())} (got {name!r}){plugin_hint()}")
    options = mapping(raw.get("options") if raw.get("options") is not None else {}, "llm.options")
    for other in options:
        if backends.get(other) is None:
            raise ConfigError(
                f"Unknown LLM backend in llm.options: {other!r} (registered: {', '.join(backends.names())})"
                f"{plugin_hint()}"
            )
    validated = {}
    for other in {*options, backend.name}:
        try:
            validated[other] = backends.get(other).validate_options(options.get(other))
        except ValueError as exc:
            raise ConfigError(f"llm.options.{other}: {exc}") from None
    return backend.name, validated[backend.name]


def _load(raw: dict) -> LLMSettings:
    backend, options = _backend(raw)
    reasoning = mapping(raw.get("reasoning"), "llm.reasoning")
    cutoff = raw.get("training_cutoff")
    return LLMSettings(
        backend=backend, options=options,
        reasoning=ReasoningSettings(effort=text(reasoning.get("effort"), "llm.reasoning.effort")),
        training_cutoff=None if cutoff is None else iso_date(cutoff, "llm.training_cutoff"),
    )


def _finish(settings: LLMSettings, env: Mapping[str, str]) -> LLMSettings:
    """Take the model from `LLM_MODEL` in .env."""
    model = env.get(MODEL_ENV, "").strip()
    return replace(settings, model=model) if model else settings


register(Section(
    "llm", _load, keys=("backend", "options", "reasoning", "reasoning.effort", "training_cutoff"), unknown="warn",
    hint=f" (the model, key and endpoint go in user/shared/.env as {MODEL_ENV}, {API_KEY_ENV} and {BASE_URL_ENV})",
    env=(API_KEY_ENV, BASE_URL_ENV, MODEL_ENV), finish=_finish,
))
