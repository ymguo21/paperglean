"""The `fulltext` settings section: each route's full-text fetchers, and how long a new paper's miss is retried.

`fulltext.ml` and `fulltext.ai4bio` list the registered fetchers each route runs, in order
(`Settings.fetch_routes`). `fulltext.retry_days` is how many days after publication a paper on the
`ai4bio` route whose fetchers all found nothing stays "not yet available", to be tried again on a later
day, before the miss counts for good: journal articles reach PubMed Central weeks after PubMed lists them.

The fetchers live in `paperglean.papers.fetchers`, which cannot import this package; plugins must be
loaded first so their fetchers can be named.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from paperglean.settings import ConfigError, Section, integer, register
from paperglean.sources.registry import plugin_hint


@dataclass(frozen=True, kw_only=True)
class FulltextSettings:
    routes: Mapping[str, tuple[str, ...]]  # route -> fetcher names, in order
    retry_days: int  # an ai4bio paper younger than this many days retries a chain that found nothing


def _load(raw: dict) -> FulltextSettings:
    from paperglean.papers.config import ROUTES
    from paperglean.papers.fetchers import validate_order

    routes = {}
    for route in ROUTES:
        try:
            routes[route] = validate_order(raw.get(route))
        except ValueError as exc:
            raise ConfigError(f"fulltext.{route}: {exc}{plugin_hint()}") from None
    return FulltextSettings(
        routes=MappingProxyType(routes),
        retry_days=integer(raw.get("retry_days"), "fulltext.retry_days", 0),
    )


register(Section("fulltext", _load, keys=("ml", "ai4bio", "retry_days")))
