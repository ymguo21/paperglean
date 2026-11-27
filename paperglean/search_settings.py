"""The `search` settings section: which registered search sources are offered, the default first.

The sources live in `paperglean.papers.search_sources`, which cannot import this package; plugins
must be loaded first so their sources can be named.
"""

from paperglean.settings import ConfigError, Section, register
from paperglean.sources.registry import plugin_hint


def _load(raw: dict) -> tuple[str, ...]:
    from paperglean.papers.search_sources import validate_sources

    try:
        return validate_sources(raw.get("sources"))
    except ValueError as exc:
        raise ConfigError(f"search.sources: {exc}{plugin_hint()}") from None


register(Section("search", _load, attribute="search_sources", keys=("sources",)))
