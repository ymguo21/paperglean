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
    reach = mapping(raw.get("tier_reach"), "select.tier_reach")
    high, medium = (_fraction(reach.get(tier), f"select.tier_reach.{tier}") for tier in TIERS[:2])
    if not 0 < high < medium < 1:
        raise ConfigError("select.tier_reach must satisfy 0 < high < medium < 1")
    weights = mapping(raw.get("tier_draws"), "select.tier_draws")
    draws = tuple(_fraction(weights.get(tier), f"select.tier_draws.{tier}") for tier in TIERS)
    if abs(sum(draws) - 1) > 1e-6:
        raise ConfigError(f"select.tier_draws must add up to 1, got {sum(draws):g}")
    return (high, medium), draws


@dataclass(frozen=True, kw_only=True)
class SelectSettings:
    tau_percentile: float
    window_days: int  # 0 counts every Card
    tier_reach: tuple[float, float]
    tier_draws: tuple[float, float, float]
    tier_step: int
    min_interest_auc: float
    mode: str
    quality_weight: float
    explore_min_percentile: float
    # Pre-read quality of each named venue without in-venue signal; any other such venue has 0.5.
    venue_quality: dict[str, float]

    @property
    def quality_share(self) -> float:
        return {"diversity": 0.0, "quality": 1.0}.get(self.mode, self.quality_weight)


def _venue_quality(value) -> dict[str, float]:
    from paperglean.sources import registry

    raw = mapping(value if value is not None else {}, "select.venue_quality")
    for venue in raw:
        if not isinstance(venue, str) or registry.get(venue) is None:
            raise ConfigError(f"Invalid venue id in select.venue_quality: {venue!r}{registry.plugin_hint()}")
    return {venue: _fraction(quality, f"select.venue_quality.{venue}") for venue, quality in raw.items()}


def _select(raw: dict) -> SelectSettings:
    tau = number(raw.get("tau_percentile"), "select.tau_percentile", allow_zero=True)
    if tau > 100:
        raise ConfigError("select.tau_percentile must be between 0 and 100")
    mode = raw.get("mode")
    if mode not in MODES:
        raise ConfigError(f"select.mode must be one of {', '.join(MODES)}")
    reach, draws = _tiers(raw)
    return SelectSettings(
        tau_percentile=tau,
        window_days=integer(raw.get("window_days"), "select.window_days", 0),
        tier_reach=reach,
        tier_draws=draws,
        tier_step=integer(raw.get("tier_step"), "select.tier_step", 0),
        min_interest_auc=_fraction(raw.get("min_interest_auc"), "select.min_interest_auc"),
        mode=mode,
        quality_weight=_fraction(raw.get("quality_weight"), "select.quality_weight"),
        explore_min_percentile=_fraction(raw.get("explore_min_percentile"), "select.explore_min_percentile"),
        venue_quality=_venue_quality(raw.get("venue_quality")),
    )


_COVERAGE = "select.tau_percentile, select.window_days and select.tier_draws"

register(Section(
    "select", _select,
    keys=(
        "tau_percentile", "window_days", *(f"tier_reach.{tier}" for tier in TIERS[:2]),
        *(f"tier_draws.{tier}" for tier in TIERS), "tier_step", "min_interest_auc", "mode", "quality_weight",
        "explore_min_percentile", "venue_quality",
    ),
    retired_keys={
        **dict.fromkeys(("diversity_step", "quality_range", "interest_range"), _COVERAGE),
        "tau": "select.tau_percentile",
        "tier_sizes": "select.tier_reach",
        "tier_shares": "select.tier_draws",
        "min_tier_size": "select.tier_step",
    },
))
