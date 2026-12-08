"""The `discovery` settings section: how the research map behind Explore is built."""

from dataclasses import dataclass

from paperglean.settings import Section, integer, register


@dataclass(frozen=True, kw_only=True)
class DiscoverySettings:
    papers_per_cluster: int  # average research-map cluster size
    rebuild_days: int  # rebuild the map after this many days (or when the pool grows by 20%)


def _load(raw: dict) -> DiscoverySettings:
    return DiscoverySettings(
        papers_per_cluster=integer(raw.get("papers_per_cluster"), "discovery.papers_per_cluster", 10),
        rebuild_days=integer(raw.get("rebuild_days"), "discovery.rebuild_days", 1),
    )


register(Section(
    "discovery", _load, keys=("papers_per_cluster", "rebuild_days"),
    retired_keys={
        **dict.fromkeys(("adjacent_share", "core_share", "tier_shares"), "select.tier_shares"),
        "tier_sizes": "select.tier_sizes",
        "recency_days": "select.window_days",
        "recency_discount": "select.mode and select.quality_weight",
        "passed_over_weight": "interest.weights.weak_negative",
    },
))
