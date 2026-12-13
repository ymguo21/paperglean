"""Calibrate the composed Quality to the reader's own quality scores, separately for each contribution profile.

Each profile rates on its own bar (`ml` against ML venues, `ai4bio` against its field's journals), so each gets its
own fit, from the scores of papers screened under it only. A profile without scores is not corrected.

The reader scores quality in two ways: the Quality rating on a card, and the score recorded at the end of a deep
read, which counts `deep_read_weight` times as much. Each scored paper gives an observation: its composed Quality
`q` and the reader's score `y`. The calibration is a monotone line through the composed value,

    Quality = clip(q + offset + (slope - 1) * (q - 3), 1, 5),

fitted by weighted least squares on the residuals `y - q`, with `prior_weight` pseudo-scores that hold the
offset at 0 and the slope at 1. So:

- with no scores, Quality is the composed value;
- the slope stays between `MIN_SLOPE` and `MAX_SLOPE`, so Quality rises with the composed value;
- a handful of scores moves Quality only a little: n agreeing scores move it by about n / (n + prior_weight) of
  their mean difference;
- an unscored paper is corrected by its composed value, so papers with similar sub-scores get similar corrections.
"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

from paperglean.quality.compose import HIGH, LOW

METHOD = "linear_shrinkage"
CENTER = 3.0
MIN_SLOPE, MAX_SLOPE = 0.5, 2.0


@dataclass(frozen=True, kw_only=True)
class Observation:
    composed: float
    score: float
    weight: float
    source: str  # "card" (a Quality rating) or "deep_read"
    profile: str  # the contribution profile the paper was screened under


@dataclass(frozen=True, kw_only=True)
class Calibration:
    """The fitted correction and what it was fitted on; the default changes nothing."""

    offset: float = 0.0
    slope: float = 1.0
    card_scores: int = 0
    deep_read_scores: int = 0
    weight: float = 0.0  # total weight of the observations
    prior_weight: float = 0.0

    def apply(self, composed: float) -> float:
        """The calibrated Quality of a composed value."""
        value = composed + self.offset + (self.slope - 1) * (composed - CENTER)
        return round(min(HIGH, max(LOW, value)), 4)



NEUTRAL = Calibration()


@dataclass(frozen=True)
class Calibrations:
    """One calibration per contribution profile; a profile without one keeps its composed Quality."""

    profiles: dict[str, Calibration] = field(default_factory=dict)

    def get(self, profile_id: str) -> Calibration:
        return self.profiles.get(profile_id, NEUTRAL)

    def apply(self, profile_id: str, composed: float) -> float:
        """The calibrated Quality of a composed value screened under `profile_id`."""
        return self.get(profile_id).apply(composed)

    def to_json(self) -> dict[str, Any]:
        return {"method": METHOD, "profiles": {key: asdict(value) for key, value in sorted(self.profiles.items())}}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Calibrations":
        """A stored calibration; one in another form was stored by an earlier PaperGlean and is refused."""
        if not isinstance(data, dict) or data.get("method") != METHOD or not isinstance(data.get("profiles"), dict):
            raise ValueError("The stored Quality calibration is not one PaperGlean 1.6.0 or later wrote; rebuild the "
                             "user's data (CHANGELOG 1.6.0)")
        names = Calibration.__dataclass_fields__
        return cls({key: Calibration(**{name: value[name] for name in names if name in value})
                    for key, value in data["profiles"].items()})


NO_CALIBRATION = Calibrations()


def fit_profiles(observations: Iterable[Observation], prior_weight: float) -> Calibrations:
    """Fit each contribution profile on its own observations."""
    groups: dict[str, list[Observation]] = {}
    for item in observations:
        groups.setdefault(item.profile, []).append(item)
    return Calibrations({key: fit(items, prior_weight) for key, items in sorted(groups.items())})


def fit(observations: Iterable[Observation], prior_weight: float) -> Calibration:
    """Fit the offset and slope by weighted ridge regression of `score - composed` on `composed - 3`."""
    observations = list(observations)
    weight = sum(item.weight for item in observations)
    counts = {
        "card_scores": sum(item.source == "card" for item in observations),
        "deep_read_scores": sum(item.source == "deep_read" for item in observations),
    }
    if not observations or weight <= 0:
        return Calibration(prior_weight=prior_weight, **counts)
    s_w = weight + prior_weight
    s_z = sum(item.weight * (item.composed - CENTER) for item in observations)
    s_zz = sum(item.weight * (item.composed - CENTER) ** 2 for item in observations) + prior_weight
    s_r = sum(item.weight * (item.score - item.composed) for item in observations)
    s_zr = sum(item.weight * (item.composed - CENTER) * (item.score - item.composed) for item in observations)
    determinant = s_w * s_zz - s_z * s_z
    offset = (s_zz * s_r - s_z * s_zr) / determinant
    change = (s_w * s_zr - s_z * s_r) / determinant
    bounded = min(MAX_SLOPE - 1, max(MIN_SLOPE - 1, change))
    if bounded != change:
        # Refit the offset with the slope held at its bound.
        offset = (s_r - bounded * s_z) / s_w
    return Calibration(
        offset=round(offset, 6), slope=round(1 + bounded, 6), weight=weight, prior_weight=prior_weight, **counts,
    )
