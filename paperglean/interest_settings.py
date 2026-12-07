"""The `interest` settings section: what the Interest model learns from the reader's cards."""

from dataclasses import dataclass

from paperglean.settings import Section, boolean, integer, mapping, number, register

WEIGHT_KEYS = ("positive", "weak_negative", "negative")


@dataclass(frozen=True, kw_only=True)
class InterestSettings:
    enabled: bool  # false: every paper gets the same Interest, as with too few examples
    min_examples: int  # engaged and not-engaged cards each needed to train; with fewer, Interest stays neutral
    positive: float  # a card rated 4-5 for Interest, or deep-marked without an Interest rating
    weak_negative: float  # a card marked read with neither an Interest rating nor a deep mark
    negative: float  # a card rated 1-2 for Interest


def _load(raw: dict) -> InterestSettings:
    weights = mapping(raw.get("weights"), "interest.weights")
    return InterestSettings(
        enabled=boolean(raw.get("enabled"), "interest.enabled"),
        min_examples=integer(raw.get("min_examples"), "interest.min_examples", 2),
        **{key: number(weights.get(key), f"interest.weights.{key}") for key in WEIGHT_KEYS},
    )


register(Section(
    "interest", _load, keys=("enabled", "min_examples", "weights", *(f"weights.{key}" for key in WEIGHT_KEYS)),
))
