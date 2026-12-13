"""Compose a paper's Quality, a number from 1 to 5, from the sub-scores its screening gave.

The screening rates `originality` and `significance` from 1 to 5, `soundness` and `presentation` on their own
scales, and lists the researcher's preferences the work matches. The model computes no total; this module does:

    base    = weighted mean of originality and significance        (`quality.weights`)
    Quality = base - minor_concerns     when soundness has minor concerns
                   - weak_presentation  when presentation is low (it prevents understanding the contribution)
                   + preference x (1 for a Prefer match, -1 for an Avoid match, 0 for both or none)
    then clipped to 1..5, and capped at 2 when soundness has major concerns.
"""

from dataclasses import dataclass
from typing import Any

from paperglean.quality.settings import DEFAULT_QUALITY, QualitySettings

LOW, HIGH = 1.0, 5.0
MAJOR_CONCERNS_CAP = 2.0
SOUNDNESS = ("no_concerns", "minor_concerns", "major_concerns")
PRESENTATION = ("high", "medium", "low")


@dataclass(frozen=True, kw_only=True)
class Composition:
    """A screening's Quality and the parts it was made of."""

    value: float
    capped: bool  # major soundness concerns lowered the value to the cap
    originality: int
    significance: int
    soundness: str
    presentation: str
    preference: int = 0  # 1 for a Prefer match, -1 for an Avoid match, 0 otherwise

    def subscores(self) -> dict[str, Any]:
        """The sub-scores as a card shows them."""
        return {
            "originality": self.originality, "significance": self.significance, "soundness": self.soundness,
            "presentation": self.presentation, "preference": self.preference,
        }


def _rating(value: Any, name: str) -> int:
    if type(value) is not int or not 1 <= value <= 5:
        raise ValueError(f"quality.{name}.rating must be an integer from 1 to 5")
    return value


def preference_effect(quality: dict[str, Any]) -> int:
    """1 when the work matches a Prefer item only, -1 when it matches an Avoid item only, else 0."""
    matched = quality.get("preferences") or {}
    return int(bool(matched.get("prefer"))) - int(bool(matched.get("avoid")))


def compose(output: dict[str, Any], settings: QualitySettings | None = None) -> Composition:
    """The Quality of one screening output; raises ValueError for sub-scores outside their scales."""
    settings = DEFAULT_QUALITY if settings is None else settings
    quality = output["quality"]
    soundness = quality["soundness"]["rating"]
    if soundness not in SOUNDNESS:
        raise ValueError(f"quality.soundness.rating must be one of {', '.join(SOUNDNESS)}")
    major = soundness == "major_concerns"
    originality = _rating(quality["originality"]["rating"], "originality")
    significance = _rating(quality["significance"]["rating"], "significance")
    presentation = quality["presentation"]["rating"]
    if presentation not in PRESENTATION:
        raise ValueError(f"quality.presentation.rating must be one of {', '.join(PRESENTATION)}")
    preference = preference_effect(quality)
    weights = settings.originality + settings.significance
    value = (settings.originality * originality + settings.significance * significance) / weights
    if soundness == "minor_concerns":
        value -= settings.minor_concerns
    if presentation == "low":
        value -= settings.weak_presentation
    value += settings.preference * preference
    value = min(HIGH, max(LOW, value))
    capped = major and value > MAJOR_CONCERNS_CAP
    return Composition(
        value=round(MAJOR_CONCERNS_CAP if capped else value, 4), capped=capped,
        originality=originality, significance=significance, soundness=soundness, presentation=presentation,
        preference=preference,
    )
