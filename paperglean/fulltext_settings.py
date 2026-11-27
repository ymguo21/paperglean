"""The `fulltext` settings section: which registered full-text fetchers run, in order (`Settings.fetch_order`).

The fetchers live in `paperglean.papers.fetchers`, which cannot import this package; plugins must be
loaded first so their fetchers can be named.
"""

from paperglean.settings import ConfigError, Section, register
from paperglean.sources.registry import plugin_hint


def _load(raw: dict) -> tuple[str, ...]:
    from paperglean.papers.fetchers import validate_order

    try:
        return validate_order(raw.get("order"))
    except ValueError as exc:
        raise ConfigError(f"fulltext.order: {exc}{plugin_hint()}") from None


register(Section("fulltext", _load, attribute="fetch_order", keys=("order",)))
