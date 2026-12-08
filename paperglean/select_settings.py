"""The `select` settings section: how the Interest path chooses which unread Member to screen next
(docs/development/pipeline.md#the-interest-loop)."""

from dataclasses import dataclass

from paperglean.discovery_settings import TIERS, tiers
from paperglean.settings import ConfigError, Section, integer, number, register


@dataclass(frozen=True, kw_only=True)
class SelectSettings:
    tau: float  # cap on how well one card covers a Member (centred cosine); above it, nearer cards add nothing
    window_days: int  # a topic's cards of the last this many days count as covering it; 0 counts every card
    # Of a slot's unread Members ranked by Interest, the fractions in the high and medium tiers; the rest are low.
    tier_sizes: tuple[float, float]
    tier_shares: tuple[float, float, float]  # chance that a pick draws the high, medium and low tier
    min_interest_auc: float  # the Interest model's within-topic AUC at which tiers start; below it, no tiers

    @property
    def tier_fractions(self) -> tuple[float, float, float]:
        high, medium = self.tier_sizes
        return high, medium, 1 - high - medium


def _select(raw: dict) -> SelectSettings:
    tau = number(raw.get("tau"), "select.tau")
    if tau > 1:
        raise ConfigError("select.tau must be above 0 and at most 1")
    auc = number(raw.get("min_interest_auc"), "select.min_interest_auc", allow_zero=True)
    if auc > 1:
        raise ConfigError("select.min_interest_auc must be between 0 and 1")
    sizes, shares = tiers(raw, "select")
    return SelectSettings(
        tau=tau,
        window_days=integer(raw.get("window_days"), "select.window_days", 0),
        tier_sizes=sizes,
        tier_shares=shares,
        min_interest_auc=auc,
    )


_COVERAGE = "select.tau, select.window_days and select.tier_shares (the Interest path now picks by coverage)"

register(Section(
    "select", _select,
    keys=(
        "tau", "window_days", *(f"tier_sizes.{tier}" for tier in TIERS[:2]),
        *(f"tier_shares.{tier}" for tier in TIERS), "min_interest_auc",
    ),
    retired_keys=dict.fromkeys(("diversity_step", "quality_range", "interest_range"), _COVERAGE),
))
