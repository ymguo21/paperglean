"""The `facets` settings section: how each topic's Interest picks are spread over its facets."""

from dataclasses import dataclass

from paperglean.settings import ConfigError, Section, integer, number, register


@dataclass(frozen=True, kw_only=True)
class FacetSettings:
    max_facets: int  # at most this many facets per topic
    explore_share: float  # share of a topic's picks that go to its facet with the fewest recent cards
    recent_days: int  # a topic's cards from this many days count as already shown
    mass_exponent: float  # in a topic that declares facets, how much a facet's size counts: 0 equal, 1 by size


def _load(raw: dict) -> FacetSettings:
    share = number(raw.get("explore_share"), "facets.explore_share", allow_zero=True)
    if share > 1:
        raise ConfigError("facets.explore_share must be between 0 and 1")
    exponent = number(raw.get("mass_exponent"), "facets.mass_exponent", allow_zero=True)
    if exponent > 1:
        raise ConfigError("facets.mass_exponent must be between 0 and 1")
    return FacetSettings(
        max_facets=integer(raw.get("max_facets"), "facets.max_facets", 1),
        explore_share=share,
        recent_days=integer(raw.get("recent_days"), "facets.recent_days", 1),
        mass_exponent=exponent,
    )


register(Section("facets", _load, keys=("max_facets", "explore_share", "recent_days", "mass_exponent")))
