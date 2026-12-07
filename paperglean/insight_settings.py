"""The `insights` settings section: what the reader knows per topic, and how screening acts on it."""

from dataclasses import dataclass

from paperglean.settings import ConfigError, Section, boolean, integer, number, register


@dataclass(frozen=True, kw_only=True)
class InsightSettings:
    enabled: bool  # label Interest screenings against the topic's known insights and act on the label
    max_sent: int  # known insights sent with one screening, the candidate's facet first
    variant_limit: int  # cards extending one insight in a new setting, per `window_days`; more are withheld
    window_days: int  # the window for `variant_limit` and for a facet's saturation
    saturation_floor: float  # the lowest weight a facet's saturation leaves it
    rest_days: int  # how long a facet rests after "seen enough of this facet"
    consolidate: bool  # merge duplicate insights and rewrite vague ones, one LLM call per topic on the map's schedule


def _load(raw: dict) -> InsightSettings:
    floor = number(raw.get("saturation_floor"), "insights.saturation_floor")
    if floor > 1:
        raise ConfigError("insights.saturation_floor must be between 0 and 1")
    return InsightSettings(
        enabled=boolean(raw.get("enabled"), "insights.enabled"),
        max_sent=integer(raw.get("max_sent"), "insights.max_sent", 1),
        variant_limit=integer(raw.get("variant_limit"), "insights.variant_limit", 0),
        window_days=integer(raw.get("window_days"), "insights.window_days", 1),
        saturation_floor=floor,
        rest_days=integer(raw.get("rest_days"), "insights.rest_days", 0),
        consolidate=boolean(raw.get("consolidate"), "insights.consolidate"),
    )


register(Section("insights", _load, keys=(
    "enabled", "max_sent", "variant_limit", "window_days", "saturation_floor", "rest_days", "consolidate",
)))
