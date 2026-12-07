"""How Select turns the three attributes' raw values into one score; pure functions.

Each raw value becomes a factor (settings `select`), and `combine` multiplies the factors. To try another
combination rule, replace `combine`; to change how one attribute weighs, change its factor function. The attribute
modules never see either.
"""

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Factors:
    """One paper's three factors, each in (0, 1]."""

    diversity: float
    quality: float
    interest: float


def diversity_factor(n: int, step: float) -> float:
    """`step ^ n`: each card the reader already had with the paper's label multiplies the score by `step`."""
    return step ** n


def quality_factor(quality: float, low: float, high: float) -> float:
    """Quality 1 to 5 mapped linearly onto [low, high] (values outside 1 to 5 are clipped)."""
    quality = min(5.0, max(1.0, quality))
    return low + (high - low) * (quality - 1) / 4


def interest_bounds(values: Iterable[float]) -> tuple[float, float]:
    """The lowest and highest Interest among the topic's Reserve, for `interest_factor`."""
    values = list(values)
    return (min(values), max(values)) if values else (0.0, 0.0)


def interest_factor(probability: float, bounds: tuple[float, float], low: float, high: float) -> float:
    """The probability min-max scaled over the topic's Reserve (`bounds`), then mapped linearly onto [low, high].

    When every paper has the same probability (a neutral Interest), every paper gets `high`, so Interest changes
    nothing.
    """
    lowest, highest = bounds
    if highest <= lowest:
        return high
    share = (min(highest, max(lowest, probability)) - lowest) / (highest - lowest)
    return low + (high - low) * share


def combine(factors: Factors) -> float:
    """The combination rule: the product of the three factors."""
    return factors.diversity * factors.quality * factors.interest
