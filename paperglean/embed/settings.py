"""The `embedding` settings section and the `.env` variables embedding providers read.

The provider, model, vector size and provider options are user settings. The API key, endpoint and
model override live in `user/shared/.env` under the variable names below, which are part of the
software. Providers come from `paperglean.embed.registry`, so plugins must be loaded first.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from paperglean.settings import ConfigError, Section, integer, mapping, register, text
from paperglean.settings.legacy import SubscriptReads
from paperglean.sources.registry import plugin_hint

API_KEY_ENV = "EMBED_API_KEY"
MODEL_ENV = "EMBED_MODEL"        # overrides embedding.model when set
BASE_URL_ENV = "EMBED_BASE_URL"  # unset: the provider's default endpoint
MAX_EMBEDDING_DIMENSIONS = 16384


@dataclass(frozen=True, kw_only=True)
class EmbeddingSettings(SubscriptReads):
    provider: str
    model: str
    dimensions: int
    options: Mapping[str, Any]  # the selected provider's validated options
    space: str = ""  # the name vectors are stored under: the model plus any vector-affecting options (set by _finish)

    api_key_env = property(lambda self: API_KEY_ENV)
    model_env = property(lambda self: MODEL_ENV)
    base_url_env = property(lambda self: BASE_URL_ENV)


def _space(provider: str, model: str, options: Mapping[str, Any]) -> str:
    from paperglean.embed import registry as providers

    return providers.get(provider).space(model, options)


def _load(raw: dict) -> EmbeddingSettings:
    """Validate the `embedding` block against the registered providers (plugins included)."""
    from paperglean.embed import registry as providers

    name = raw.get("provider")
    provider = providers.get(name)
    if provider is None:
        raise ConfigError(
            f"embedding.provider must be one of {', '.join(providers.names())} (got {name!r}){plugin_hint()}"
        )
    options = mapping(raw.get("options") if raw.get("options") is not None else {}, "embedding.options")
    validated = {}
    for other in options:
        if providers.get(other) is None:
            raise ConfigError(
                f"Unknown embedding provider in embedding.options: {other!r} (registered: "
                f"{', '.join(providers.names())}){plugin_hint()}"
            )
    for other in {*options, provider.name}:
        try:
            validated[other] = providers.get(other).validate_options(options.get(other))
        except ValueError as exc:
            raise ConfigError(f"embedding.options.{other}: {exc}") from None
    model = text(raw.get("model"), "embedding.model")
    dimensions = integer(raw.get("dimensions"), "embedding.dimensions", 1, MAX_EMBEDDING_DIMENSIONS)
    return EmbeddingSettings(
        provider=provider.name, model=model, dimensions=dimensions, options=validated[provider.name],
    )


def _finish(settings: EmbeddingSettings, env: Mapping[str, str]) -> EmbeddingSettings:
    """Apply `EMBED_MODEL` from .env and name the vector space."""
    model = env.get(MODEL_ENV) or settings.model
    return replace(settings, model=model, space=_space(settings.provider, model, settings.options))


register(Section(
    "embedding", _load, keys=("provider", "model", "dimensions", "options"),
    hint=(
        f" (keys and endpoints go in user/shared/.env as {API_KEY_ENV} and {BASE_URL_ENV}; "
        "provider options go under embedding.options.<provider>)"
    ),
    env=(API_KEY_ENV, BASE_URL_ENV, MODEL_ENV), finish=_finish,
))
