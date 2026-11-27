"""The `discovery` settings section: how the research map behind Explore is built and sampled."""

from dataclasses import dataclass

from paperglean.settings import ConfigError, Section, integer, number, register


@dataclass(frozen=True, kw_only=True)
class DiscoverySettings:
    papers_per_cluster: int  # average research-map cluster size
    rebuild_days: int  # rebuild the map after this many days (or when the pool grows by 20%)
    adjacent_share: float  # share of Explore picks from clusters near the user's topics


def _load(raw: dict) -> DiscoverySettings:
    share = number(raw.get("adjacent_share"), "discovery.adjacent_share", allow_zero=True)
    if share > 1:
        raise ConfigError("discovery.adjacent_share must be between 0 and 1")
    return DiscoverySettings(
        papers_per_cluster=integer(raw.get("papers_per_cluster"), "discovery.papers_per_cluster", 10),
        rebuild_days=integer(raw.get("rebuild_days"), "discovery.rebuild_days", 1),
        adjacent_share=share,
    )


register(Section("discovery", _load, keys=("papers_per_cluster", "rebuild_days", "adjacent_share")))
