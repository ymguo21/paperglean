"""The `gate` settings section: weights of the per-topic interest classifier.

A topic's `gate` block in profile.yaml overrides these defaults for that topic (`gate_settings`
with `defaults`).
"""

from dataclasses import dataclass
from typing import Any

from paperglean.settings import ConfigError, Section, integer, known_keys, mapping, number, register

GATE_KEYS = ("C", "n_background", "w_seed", "w_pos", "w_neg")


@dataclass(frozen=True, kw_only=True)
class GateSettings:
    C: float
    n_background: int
    w_seed: float
    w_pos: dict[int, float]
    w_neg: dict[int, float]


def _weights(raw: Any, name: str, scores: set[int], defaults: dict[int, float] | None) -> dict[int, float]:
    weights = {} if defaults is None else defaults.copy()
    for key, value in mapping(raw, name).items():
        if type(key) is not int or key not in scores:
            raise ConfigError(f"{name} only accepts scores {sorted(scores)}")
        weights[key] = number(value, f"{name}.{key}")
    if weights.keys() != scores:
        raise ConfigError(f"{name} must define weights for scores {sorted(scores)}")
    return weights


def gate_settings(value: Any, name: str, defaults: GateSettings | None = None) -> GateSettings:
    """Validate a gate block named `name`; keys it leaves out come from `defaults` when given."""
    raw = mapping(value, name)
    known_keys(raw, name, set(GATE_KEYS))
    return GateSettings(
        C=number(raw.get("C", defaults.C if defaults else None), f"{name}.C"),
        n_background=integer(
            raw.get("n_background", defaults.n_background if defaults else None), f"{name}.n_background", 0,
        ),
        w_seed=number(raw.get("w_seed", defaults.w_seed if defaults else None), f"{name}.w_seed"),
        w_pos=_weights(raw.get("w_pos", {}), f"{name}.w_pos", {4, 5}, defaults.w_pos if defaults else None),
        w_neg=_weights(raw.get("w_neg", {}), f"{name}.w_neg", {1, 2}, defaults.w_neg if defaults else None),
    )


register(Section("gate", lambda value: gate_settings(value, "gate"), keys=GATE_KEYS))
