"""Embedding clients and settings-based construction."""

from paperglean.config import ConfigError, Settings
from paperglean.embed.base import EmbeddingClient
from paperglean.embed.google import GoogleEmbeddingClient
from paperglean.embed.openai import OpenAIEmbeddingClient


def create_embedding_client(settings: Settings) -> EmbeddingClient:
    """Create the provider configured in settings using its configured credential."""
    config = settings.embedding
    key_name = config["api_key_env"]
    api_key = settings.env.get(key_name)
    if not api_key:
        raise ConfigError(f"Set {key_name} to use the embedding provider")
    if config["provider"] == "google":
        return GoogleEmbeddingClient(
            api_key=api_key,
            model=config["model"],
            dimensions=config["dimensions"],
            task_type=config["task_type"],
            base_url=settings.env.get(config.get("base_url_env", "EMBED_BASE_URL")),
        )
    return OpenAIEmbeddingClient(
        api_key=api_key, model=config["model"], dimensions=config["dimensions"],
        base_url=settings.env.get(config.get("base_url_env", "EMBED_BASE_URL")),
    )
