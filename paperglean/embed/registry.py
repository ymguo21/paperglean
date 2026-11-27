"""Registry of embedding providers: the built-in google and openai, and any added by plugins."""

import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from paperglean.embed.base import EmbeddingClient
from paperglean.papers import plugins as _plugins

PROVIDER_NAME = re.compile(r"[a-z][a-z0-9_]*")
BUILTIN_ORDER = ("google", "openai")
KIND = "embedding provider"  # how registrations are named in plugin records and `check`
_EMPTY: Mapping[str, Any] = MappingProxyType({})


@dataclass(frozen=True, kw_only=True)
class EmbeddingContext:
    """What a provider factory receives to build its client.

    `model` and `dimensions` come from `embedding.model` (or `EMBED_MODEL`) and
    `embedding.dimensions`; `api_key` from `EMBED_API_KEY` and `base_url` from `EMBED_BASE_URL`
    (None when unset). `options` is `embedding.options.<provider>` after the provider's
    validator ran, and `env` holds the credentials PaperGlean loaded, including the variables the
    provider declared with `env=`. Never print or log `env`.
    """

    provider: str
    model: str
    dimensions: int
    api_key: str | None = field(default=None, repr=False)
    base_url: str | None = None
    options: Mapping[str, Any] = _EMPTY
    env: Mapping[str, str] = field(default=_EMPTY, repr=False)


Factory = Callable[[EmbeddingContext], EmbeddingClient]
OptionsValidator = Callable[[Mapping[str, Any]], Mapping[str, Any]]


@dataclass(frozen=True)
class EmbeddingProvider:
    """One embedding provider.

    `options` validates `embedding.options.<name>` (raise ValueError to reject it) and returns the
    mapping passed as `ctx.options`, with defaults filled in. `vector_options` names the options
    that change the vectors a model returns (Gemini's `task_type`, for instance): stored vectors
    are labelled with their values when they differ from the defaults, so changing one re-embeds
    the pool instead of mixing vectors. `needs_api_key=False` lets the provider run without
    `EMBED_API_KEY` (its factory then receives `api_key=None`); a function of the
    `EmbeddingContext` decides per configuration, as `openai` does for servers at `EMBED_BASE_URL`.
    `env` names extra environment variables the provider reads from `ctx.env`.
    """

    name: str
    factory: Factory
    options: OptionsValidator | None = None
    needs_api_key: bool | Callable[[EmbeddingContext], bool] = True
    vector_options: tuple[str, ...] = ()
    origin: str = "builtin"
    env: tuple[str, ...] = ()

    def requires_api_key(self, ctx: EmbeddingContext) -> bool:
        return bool(self.needs_api_key(ctx) if callable(self.needs_api_key) else self.needs_api_key)

    def validate_options(self, raw: Mapping[str, Any] | None) -> dict[str, Any]:
        raw = {} if raw is None else raw
        if not isinstance(raw, Mapping):
            raise ValueError("must be a mapping")
        if self.options is None:
            if raw:
                raise ValueError(f"{self.name} accepts no options (got {', '.join(map(str, raw))})")
            return {}
        validated = self.options(dict(raw))
        if not isinstance(validated, Mapping):
            raise ValueError(f"the {self.name} options validator must return a mapping")
        return dict(validated)

    def space(self, model: str, options: Mapping[str, Any]) -> str:
        """The label stored with this provider's vectors; vectors with different labels never mix.

        google and openai keep the bare model name, the label used before providers were
        pluggable, so existing pools stay valid. Plugin providers prefix their name.
        """
        label = model if self.origin == "builtin" and self.name in BUILTIN_ORDER else f"{self.name}:{model}"
        if self.vector_options:
            try:
                defaults = self.validate_options({})
            except ValueError:
                defaults = {}
            changed = [
                f"{name}={_label_value(options.get(name))}" for name in self.vector_options
                if options.get(name) != defaults.get(name)
            ]
            if changed:
                label += f" ({', '.join(changed)})"
        return label

    def describe(self) -> str:
        return _plugins.describe(self.origin)


def _label_value(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


_providers: dict[str, EmbeddingProvider] = {}
_builtins_loaded = False


def _ensure_builtins() -> None:
    global _builtins_loaded
    if not _builtins_loaded:
        _builtins_loaded = True
        from paperglean.embed import google, openai

        register(EmbeddingProvider(
            name="google", factory=google.create, options=google.options, vector_options=("task_type",),
        ))
        register(EmbeddingProvider(
            name="openai", factory=openai.create, options=openai.options, needs_api_key=openai.needs_api_key,
            vector_options=("extra_body",),
        ))


def register(provider: EmbeddingProvider) -> EmbeddingProvider:
    """Add a provider; its name must be new and use lowercase letters, digits and _."""
    _ensure_builtins()
    name = provider.name
    if not isinstance(name, str) or not PROVIDER_NAME.fullmatch(name):
        raise ValueError(
            f"Invalid embedding provider name {name!r}: use lowercase letters, digits and _ (start with a letter)"
        )
    if name in _providers:
        raise ValueError(f"Embedding provider {name!r} is already registered ({_providers[name].describe()})")
    if not callable(provider.factory):
        raise ValueError(f"Embedding provider {name} needs a factory function")
    if provider.options is not None and not callable(provider.options):
        raise ValueError(f"Embedding provider {name} needs a callable options validator")
    if isinstance(provider.vector_options, str) or not all(
        isinstance(option, str) for option in provider.vector_options
    ):
        raise ValueError(f"Embedding provider {name} needs vector_options as a tuple of option names")
    needs_key = provider.needs_api_key if callable(provider.needs_api_key) else bool(provider.needs_api_key)
    env = _plugins.env_names(provider.env, f"Embedding provider {name}")
    provider = EmbeddingProvider(
        name=name, factory=provider.factory, options=provider.options, needs_api_key=needs_key,
        vector_options=tuple(provider.vector_options), origin=provider.origin, env=env,
    )
    _providers[name] = provider
    _plugins.add(KIND, name, origin=provider.origin, env=env, undo=lambda: unregister(name))
    return provider


def unregister(name: str) -> EmbeddingProvider | None:
    _ensure_builtins()
    _plugins.remove(KIND, name)
    return _providers.pop(name, None)


def get(name: str) -> EmbeddingProvider | None:
    _ensure_builtins()
    return _providers.get(name) if isinstance(name, str) else None


def providers() -> list[EmbeddingProvider]:
    """Built-ins first, then plugin providers in registration order."""
    _ensure_builtins()
    builtin = [_providers[name] for name in BUILTIN_ORDER if name in _providers]
    return builtin + [provider for provider in _providers.values() if provider not in builtin]


def names() -> list[str]:
    return [provider.name for provider in providers()]


def embedding_provider(
    name: str, *, options: OptionsValidator | None = None,
    needs_api_key: bool | Callable[[EmbeddingContext], bool] = True,
    vector_options: tuple[str, ...] = (), env: Iterable[str] = (),
) -> Callable[[Factory], Factory]:
    """Register a factory (a function or a class) that turns an `EmbeddingContext` into a client.

    The client's `embed(texts)` returns a float32 array of shape `(len(texts), ctx.dimensions)`
    with unit-length rows. See `EmbeddingProvider` for `options`, `needs_api_key`,
    `vector_options` and `env`.
    """

    def decorate(factory: Factory) -> Factory:
        register(EmbeddingProvider(
            name=name, factory=factory, options=options, needs_api_key=needs_api_key,
            vector_options=vector_options, origin=_plugins.origin_for(factory), env=tuple(env),
        ))
        return factory

    return decorate
