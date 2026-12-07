"""How Select turns the three attributes' raw values into one score; pure functions.

Each raw value becomes a factor (settings `select`), and `combine` multiplies the factors. To try another
combination rule, replace `combine`; to change how one attribute weighs, change its factor function. The attribute
modules never see either.
"""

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


def interest_factor(probability: float, low: float, high: float) -> float:
    """The probability as the Interest module returns it, mapped linearly onto [low, high] (clipped to 0 to 1).

    Nothing is rescaled over the Reserve: a model that is barely sure of anything moves the score barely at all, and
    its effect grows as it grows confident. A neutral Interest (0.5 for every paper) puts every paper in the middle.
    """
    return low + (high - low) * min(1.0, max(0.0, probability))


def combine(factors: Factors) -> float:
    """The combination rule: the product of the three factors."""
    return factors.diversity * factors.quality * factors.interest
