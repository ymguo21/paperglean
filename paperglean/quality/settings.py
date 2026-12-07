"""The `quality` settings section: how Quality is composed from a screening's sub-scores and calibrated."""

from dataclasses import dataclass

from paperglean.settings import ConfigError, Section, mapping, number, register

QUALITY_KEYS = (
    "weights.originality", "weights.significance", "minor_concerns", "weak_presentation", "preference",
    "calibration.prior_weight", "calibration.deep_read_weight",
)


@dataclass(frozen=True, kw_only=True)
class CalibrationSettings:
    prior_weight: float  # pseudo-scores that hold Quality at the composed value
    deep_read_weight: float  # a deep-read score counts as this many Quality ratings on a card


@dataclass(frozen=True, kw_only=True)
class QualitySettings:
    originality: float  # weight of the originality rating in the base
    significance: float  # weight of the significance rating in the base
    minor_concerns: float  # points subtracted for minor soundness concerns
    weak_presentation: float  # points subtracted when presentation prevents understanding
    preference: float  # points added for a Prefer match and subtracted for an Avoid match
    calibration: CalibrationSettings


DEFAULT_QUALITY = QualitySettings(
    originality=1.0, significance=1.0, minor_concerns=0.5, weak_presentation=0.5, preference=0.5,
    calibration=CalibrationSettings(prior_weight=10.0, deep_read_weight=2.0),
)


def _points(value: object, name: str) -> float:
    points = number(value, name, allow_zero=True)
    if points > 2:
        raise ConfigError(f"{name} must be between 0 and 2")
    return points


def _load(raw: dict) -> QualitySettings:
    weights = mapping(raw.get("weights"), "quality.weights")
    calibration = mapping(raw.get("calibration"), "quality.calibration")
    originality = number(weights.get("originality"), "quality.weights.originality", allow_zero=True)
    significance = number(weights.get("significance"), "quality.weights.significance", allow_zero=True)
    if originality + significance == 0:
        raise ConfigError("quality.weights needs a positive weight for originality or significance")
    return QualitySettings(
        originality=originality,
        significance=significance,
        minor_concerns=_points(raw.get("minor_concerns"), "quality.minor_concerns"),
        weak_presentation=_points(raw.get("weak_presentation"), "quality.weak_presentation"),
        preference=_points(raw.get("preference"), "quality.preference"),
        calibration=CalibrationSettings(
            prior_weight=number(calibration.get("prior_weight"), "quality.calibration.prior_weight"),
            deep_read_weight=number(calibration.get("deep_read_weight"), "quality.calibration.deep_read_weight"),
        ),
    )


register(Section("quality", _load, keys=QUALITY_KEYS))
