"""The shared pick settings for the Interest and Explore paths."""

from dataclasses import dataclass

from paperglean.settings import ConfigError, Section, integer, mapping, number, register

TIERS = ("high", "medium", "low")
MODES = ("weighted", "diversity", "quality")


def _fraction(value, name: str) -> float:
    fraction = number(value, name, allow_zero=True)
    if fraction > 1:
        raise ConfigError(f"{name} must be between 0 and 1")
    return fraction


def _tiers(raw: dict) -> tuple[tuple[float, float], tuple[float, float, float]]:
    sizes = mapping(raw.get("tier_sizes"), "select.tier_sizes")
    high, medium = (_fraction(sizes.get(tier), f"select.tier_sizes.{tier}") for tier in TIERS[:2])
    if high == 0 or medium == 0 or high + medium >= 1:
        raise ConfigError(
            "select.tier_sizes.high and .medium must be above 0 and add up to less than 1 (the rest are low)"
        )
    weights = mapping(raw.get("tier_shares"), "select.tier_shares")
    shares = tuple(_fraction(weights.get(tier), f"select.tier_shares.{tier}") for tier in TIERS)
    if abs(sum(shares) - 1) > 1e-6:
        raise ConfigError(f"select.tier_shares must add up to 1, not {sum(shares):g}")
    chances = [share / size for share, size in zip(shares, (high, medium, 1 - high - medium), strict=True)]
    if not chances[0] > chances[1] > chances[2]:
        raise ConfigError(
            "select.tier_shares must give a member of a higher tier a higher chance: each tier's share divided "
            "by its size (tier_sizes; low is the rest) must fall from high to medium to low, but it is "
            + " / ".join(f"{chance:.3g}" for chance in chances)
        )
    return (high, medium), shares


@dataclass(frozen=True, kw_only=True)
class SelectSettings:
    tau_percentile: float
    window_days: int  # 0 counts every Card
    tier_sizes: tuple[float, float]
    tier_shares: tuple[float, float, float]
    min_tier_size: int
    min_interest_auc: float
    mode: str
    quality_weight: float

    @property
    def quality_share(self) -> float:
        return {"diversity": 0.0, "quality": 1.0}.get(self.mode, self.quality_weight)

    @property
    def tier_fractions(self) -> tuple[float, float, float]:
        high, medium = self.tier_sizes
        return high, medium, 1 - high - medium


def _select(raw: dict) -> SelectSettings:
    tau = number(raw.get("tau_percentile"), "select.tau_percentile", allow_zero=True)
    if tau > 100:
        raise ConfigError("select.tau_percentile must be between 0 and 100")
    mode = raw.get("mode")
    if mode not in MODES:
        raise ConfigError(f"select.mode must be one of {', '.join(MODES)}")
    sizes, shares = _tiers(raw)
    return SelectSettings(
        tau_percentile=tau,
        window_days=integer(raw.get("window_days"), "select.window_days", 0),
        tier_sizes=sizes,
        tier_shares=shares,
        min_tier_size=integer(raw.get("min_tier_size"), "select.min_tier_size", 0),
        min_interest_auc=_fraction(raw.get("min_interest_auc"), "select.min_interest_auc"),
        mode=mode,
        quality_weight=_fraction(raw.get("quality_weight"), "select.quality_weight"),
    )


_COVERAGE = "select.tau_percentile, select.window_days and select.tier_shares"

register(Section(
    "select", _select,
    keys=(
        "tau_percentile", "window_days", *(f"tier_sizes.{tier}" for tier in TIERS[:2]),
        *(f"tier_shares.{tier}" for tier in TIERS), "min_tier_size", "min_interest_auc", "mode", "quality_weight",
    ),
    retired_keys={
        **dict.fromkeys(("diversity_step", "quality_range", "interest_range"), _COVERAGE),
        "tau": "select.tau_percentile",
    },
))
