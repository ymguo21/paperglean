"""Embedding clients and settings-based construction."""

from paperglean.config import ConfigError, Settings
from paperglean.embed import registry
from paperglean.embed.base import EmbeddingClient
from paperglean.embed.registry import EmbeddingContext, EmbeddingProvider


def embedding_context(settings: Settings) -> tuple[EmbeddingProvider, EmbeddingContext]:
    """The configured provider and what its factory receives."""
    config = settings.embedding
    provider = registry.get(config["provider"])
    if provider is None:
        raise ConfigError(f"Unknown embedding provider {config['provider']!r}")
    options = config.get("options")
    return provider, EmbeddingContext(
        provider=provider.name,
        model=config["model"],
        dimensions=config["dimensions"],
        api_key=settings.env.get(config["api_key_env"]) or None,
        base_url=settings.env.get(config.get("base_url_env", "EMBED_BASE_URL")) or None,
        options=provider.validate_options({}) if options is None else options,
        env=settings.env,
    )


def create_embedding_client(settings: Settings) -> EmbeddingClient:
    """Create the provider configured in settings using its configured credential."""
    provider, ctx = embedding_context(settings)
    if not ctx.api_key and provider.requires_api_key(ctx):
        raise ConfigError(f"Set {settings.embedding['api_key_env']} to use the {provider.name} embedding provider")
    return provider.factory(ctx)
