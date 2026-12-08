"""The `discovery` settings section: how the research map behind Explore is built and sampled."""

from dataclasses import dataclass

from paperglean.settings import ConfigError, Section, integer, mapping, number, register

TIERS = ("high", "medium", "low")


@dataclass(frozen=True, kw_only=True)
class DiscoverySettings:
    papers_per_cluster: int  # average research-map cluster size
    rebuild_days: int  # rebuild the map after this many days (or when the pool grows by 20%)
    # Of each Explore queue's clusters ranked by interest, the fractions in the high and medium tiers; the rest
    # are low. `tier_fractions` gives all three.
    tier_sizes: tuple[float, float]
    tier_shares: tuple[float, float, float]  # chance that a pick draws the high, medium and low tier
    recency_discount: float  # a cluster's weight in its tier is this to the power of its recent Explore cards
    recency_days: int  # how many days those cards count, the run date included (plus the run's own earlier picks)
    passed_over_weight: float  # how much of a miss a card read without a rating or deep mark is; 0 = not counted

    @property
    def tier_fractions(self) -> tuple[float, float, float]:
        high, medium = self.tier_sizes
        return high, medium, 1 - high - medium


def _fraction(value, name: str) -> float:
    fraction = number(value, name, allow_zero=True)
    if fraction > 1:
        raise ConfigError(f"{name} must be between 0 and 1")
    return fraction


def tiers(raw: dict, section: str) -> tuple[tuple[float, float], tuple[float, float, float]]:
    """`<section>.tier_sizes` (high and medium; low is the rest) and `<section>.tier_shares`, validated."""
    sizes_raw = mapping(raw.get("tier_sizes"), f"{section}.tier_sizes")
    high, medium = (_fraction(sizes_raw.get(tier), f"{section}.tier_sizes.{tier}") for tier in TIERS[:2])
    if high == 0 or medium == 0 or high + medium >= 1:
        raise ConfigError(
            f"{section}.tier_sizes.high and .medium must be above 0 and add up to less than 1 (the rest are low)"
        )
    shares_raw = mapping(raw.get("tier_shares"), f"{section}.tier_shares")
    shares = tuple(_fraction(shares_raw.get(tier), f"{section}.tier_shares.{tier}") for tier in TIERS)
    if abs(sum(shares) - 1) > 1e-6:
        raise ConfigError(f"{section}.tier_shares must add up to 1, not {sum(shares):g}")
    # A paper's (or cluster's) chance in a tier is the tier's share over the tier's size, and the sizes are fixed
    # fractions, so the chance falls from tier to tier for any count exactly when these ratios do.
    fractions = (high, medium, 1 - high - medium)
    chances = [share / fraction for share, fraction in zip(shares, fractions, strict=True)]
    if not chances[0] > chances[1] > chances[2]:
        raise ConfigError(
            f"{section}.tier_shares must give a member of a higher tier a higher chance: each tier's share divided "
            "by its size (tier_sizes; low is the rest) must fall from high to medium to low, but it is "
            + " / ".join(f"{chance:.3g}" for chance in chances)
        )
    return (high, medium), shares


def _load(raw: dict) -> DiscoverySettings:
    (high, medium), shares = tiers(raw, "discovery")
    discount = number(raw.get("recency_discount"), "discovery.recency_discount", allow_zero=True)
    if discount > 1:
        raise ConfigError("discovery.recency_discount must be between 0 and 1")
    passed_over = number(raw.get("passed_over_weight"), "discovery.passed_over_weight", allow_zero=True)
    if passed_over > 1:
        raise ConfigError("discovery.passed_over_weight must be between 0 and 1")
    return DiscoverySettings(
        papers_per_cluster=integer(raw.get("papers_per_cluster"), "discovery.papers_per_cluster", 10),
        rebuild_days=integer(raw.get("rebuild_days"), "discovery.rebuild_days", 1),
        tier_sizes=(high, medium),
        tier_shares=shares,
        recency_discount=discount,
        recency_days=integer(raw.get("recency_days"), "discovery.recency_days", 0),
        passed_over_weight=passed_over,
    )


_TIER_SHARES = "discovery.tier_shares (high, medium and low tiers of clusters ranked by interest)"

register(Section(
    "discovery", _load,
    keys=(
        "papers_per_cluster", "rebuild_days", "tier_sizes.high", "tier_sizes.medium", "tier_shares.high",
        "tier_shares.medium", "tier_shares.low", "recency_discount", "recency_days", "passed_over_weight",
    ),
    retired_keys={"adjacent_share": _TIER_SHARES, "core_share": _TIER_SHARES},
))
