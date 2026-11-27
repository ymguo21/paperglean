"""Registry of LLM backends: the built-in openai_responses, and any added by plugins."""

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from paperglean.llm.base import LLMClient
from paperglean.papers import plugins as _plugins

BACKEND_NAME = re.compile(r"[a-z][a-z0-9_]*")
DEFAULT = "openai_responses"
BUILTIN_ORDER = (DEFAULT,)
KIND = "LLM backend"  # how registrations are named in plugin records and `check`
_EMPTY: Mapping[str, Any] = MappingProxyType({})


@dataclass(frozen=True, kw_only=True)
class LLMContext:
    """What a backend factory receives to build its client.

    `model` comes from `LLM_MODEL`, `api_key` from `LLM_API_KEY` and `base_url` from `LLM_BASE_URL` (None when
    unset). `options` is `llm.options.<backend>` after the backend's validator ran, and `env` holds the credentials
    PaperGlean loaded, including the variables the backend declared with `env=`. Never print or log `api_key` or `env`.
    """

    backend: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    base_url: str | None = None
    options: Mapping[str, Any] = _EMPTY
    env: Mapping[str, str] = field(default=_EMPTY, repr=False)


Factory = Callable[[LLMContext], LLMClient]
OptionsValidator = Callable[[Mapping[str, Any]], Mapping[str, Any]]


@dataclass(frozen=True)
class LLMBackend:
    """One LLM backend.

    `options` validates `llm.options.<name>` (raise ValueError to reject it) and returns the mapping passed as
    `ctx.options`, with defaults filled in. `needs_api_key=False` lets the backend run without `LLM_API_KEY`; a
    function of the `LLMContext` decides per configuration. `env` names extra environment variables the backend
    reads from `ctx.env`.
    """

    name: str
    factory: Factory
    options: OptionsValidator | None = None
    needs_api_key: bool | Callable[[LLMContext], bool] = True
    origin: str = "builtin"
    env: tuple[str, ...] = ()

    def requires_api_key(self, ctx: LLMContext) -> bool:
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

    def describe(self) -> str:
        return _plugins.describe(self.origin)


_backends: dict[str, LLMBackend] = {}
_builtins_loaded = False


def _ensure_builtins() -> None:
    global _builtins_loaded
    if not _builtins_loaded:
        _builtins_loaded = True
        from paperglean.llm import openai_responses

        register(LLMBackend(name=DEFAULT, factory=openai_responses.create))


def register(backend: LLMBackend) -> LLMBackend:
    """Add a backend; its name must be new and use lowercase letters, digits and _."""
    _ensure_builtins()
    name = backend.name
    if not isinstance(name, str) or not BACKEND_NAME.fullmatch(name):
        raise ValueError(f"Invalid LLM backend name {name!r}: use lowercase letters, digits and _ (start with a letter)")
    if name in _backends:
        raise ValueError(f"LLM backend {name!r} is already registered ({_backends[name].describe()})")
    if not callable(backend.factory):
        raise ValueError(f"LLM backend {name} needs a factory function")
    if backend.options is not None and not callable(backend.options):
        raise ValueError(f"LLM backend {name} needs a callable options validator")
    needs_key = backend.needs_api_key if callable(backend.needs_api_key) else bool(backend.needs_api_key)
    env = _plugins.env_names(backend.env, f"LLM backend {name}")
    backend = LLMBackend(name=name, factory=backend.factory, options=backend.options, needs_api_key=needs_key,
                         origin=backend.origin, env=env)
    _backends[name] = backend
    _plugins.add(KIND, name, origin=backend.origin, env=env, undo=lambda: unregister(name))
    return backend


def unregister(name: str) -> LLMBackend | None:
    _ensure_builtins()
    _plugins.remove(KIND, name)
    return _backends.pop(name, None)


def get(name: str) -> LLMBackend | None:
    _ensure_builtins()
    return _backends.get(name) if isinstance(name, str) else None


def backends() -> list[LLMBackend]:
    """Built-ins first, then plugin backends in registration order."""
    _ensure_builtins()
    builtin = [_backends[name] for name in BUILTIN_ORDER if name in _backends]
    return builtin + [backend for backend in _backends.values() if backend not in builtin]


def names() -> list[str]:
    return [backend.name for backend in backends()]


def llm_backend(
    name: str, *, options: OptionsValidator | None = None,
    needs_api_key: bool | Callable[[LLMContext], bool] = True, env: Iterable[str] = (),
) -> Callable[[Factory], Factory]:
    """Register a factory (a function or a class) that turns an `LLMContext` into a client.

    The client's `complete(request)` performs one structured call and returns an `LLMResult`, or raises
    `LLMError` (`transient=True` for outages) or `LLMOutputError` (an unusable reply). See `LLMBackend` for
    `options`, `needs_api_key` and `env`.
    """

    def decorate(factory: Factory) -> Factory:
        register(LLMBackend(name=name, factory=factory, options=options, needs_api_key=needs_api_key,
                            origin=_plugins.origin_for(factory), env=tuple(env)))
        return factory

    return decorate
