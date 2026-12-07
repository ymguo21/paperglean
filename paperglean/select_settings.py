"""The `select` and `read` settings sections: how Select weighs the three attributes, and how much the read stage
screens per run (docs/development/attributes.md)."""

from dataclasses import dataclass
from typing import Any

from paperglean.settings import ConfigError, Section, integer, number, register


@dataclass(frozen=True, kw_only=True)
class SelectSettings:
    diversity_step: float  # each card already shown with a paper's Diversity label multiplies its score by this
    quality_range: tuple[float, float]  # Quality 1 to 5 maps linearly onto this range
    interest_range: tuple[float, float]  # Interest, min-max scaled over the topic's Reserve, maps onto this range


@dataclass(frozen=True, kw_only=True)
class ReadSettings:
    max_per_run: int  # unread Members screened per run, over all topics


def _range(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ConfigError(f"{name} must be a list of two numbers [low, high]")
    low, high = (number(item, name) for item in value)
    if low > high or high > 1:
        raise ConfigError(f"{name} must satisfy 0 < low <= high <= 1")
    return low, high


def _select(raw: dict) -> SelectSettings:
    step = number(raw.get("diversity_step"), "select.diversity_step")
    if step > 1:
        raise ConfigError("select.diversity_step must be between 0 and 1")
    return SelectSettings(
        diversity_step=step,
        quality_range=_range(raw.get("quality_range"), "select.quality_range"),
        interest_range=_range(raw.get("interest_range"), "select.interest_range"),
    )


def _read(raw: dict) -> ReadSettings:
    return ReadSettings(max_per_run=integer(raw.get("max_per_run"), "read.max_per_run", 0))


register(Section("select", _select, keys=("diversity_step", "quality_range", "interest_range")))
register(Section("read", _read, keys=("max_per_run",)))
