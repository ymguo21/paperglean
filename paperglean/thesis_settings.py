"""The `theses` settings section: what the reader already knows per topic, and how screening acts on it."""

from dataclasses import dataclass

from paperglean.settings import ConfigError, Section, boolean, integer, number, register


@dataclass(frozen=True, kw_only=True)
class ThesisSettings:
    enabled: bool  # label Interest screenings against the topic's theses and act on the label
    max_sent: int  # theses sent with one screening; a topic with more sends the candidate's facet first
    recent_lines: int  # "what it added" lines sent with each thesis, most recent first
    variant_limit: int  # variants of one thesis published per `window_days`; more are withheld
    window_days: int  # the window for `variant_limit` and for a facet's saturation
    saturation_floor: float  # the lowest weight a facet's saturation leaves it
    rest_days: int  # how long a facet rests after "seen enough of this sub-area"
    upkeep: bool  # file unlabelled cards, merge, split and rewrite theses: one LLM call per topic on the map's schedule


def _load(raw: dict) -> ThesisSettings:
    floor = number(raw.get("saturation_floor"), "theses.saturation_floor")
    if floor > 1:
        raise ConfigError("theses.saturation_floor must be between 0 and 1")
    return ThesisSettings(
        enabled=boolean(raw.get("enabled"), "theses.enabled"),
        max_sent=integer(raw.get("max_sent"), "theses.max_sent", 1),
        recent_lines=integer(raw.get("recent_lines"), "theses.recent_lines", 0),
        variant_limit=integer(raw.get("variant_limit"), "theses.variant_limit", 0),
        window_days=integer(raw.get("window_days"), "theses.window_days", 1),
        saturation_floor=floor,
        rest_days=integer(raw.get("rest_days"), "theses.rest_days", 0),
        upkeep=boolean(raw.get("upkeep"), "theses.upkeep"),
    )


register(Section("theses", _load, keys=(
    "enabled", "max_sent", "recent_lines", "variant_limit", "window_days", "saturation_floor", "rest_days", "upkeep",
)))
