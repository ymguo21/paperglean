"""The `gate` settings section: the weights of each topic's Membership Model (`paperglean/membership.py`).

A topic's `gate` block in profile.yaml overrides these defaults for that topic (`gate_settings` with `defaults`).
Reader feedback no longer trains the Membership Model, so the feedback weights the ranking gate had are gone.
"""

from dataclasses import dataclass
from typing import Any

from paperglean.settings import ConfigError, Section, integer, known_keys, mapping, number, register

GATE_KEYS = ("C", "n_background", "w_seed")
# Keys the ranking gate had; reader feedback now trains the Interest attribute instead.
RETIRED_GATE_KEYS = ("w_pos", "w_neg", "w_deep", "w_mismatch")
_RETIRED_HINT = (
    " (w_pos, w_neg, w_deep and w_mismatch were removed: reader feedback no longer trains a topic's Membership "
    "Model, it trains the Interest attribute)"
)


@dataclass(frozen=True, kw_only=True)
class GateSettings:
    C: float  # inverse regularisation of the logistic regression
    n_background: int  # background papers drawn from the pool as negatives
    w_seed: float  # weight of each Seed; the background together weighs as much as the Seeds


def gate_settings(value: Any, name: str, defaults: GateSettings | None = None) -> GateSettings:
    """Validate a gate block named `name`; keys it leaves out come from `defaults` when given."""
    raw = mapping(value, name)
    if set(raw) & set(RETIRED_GATE_KEYS):
        retired = ", ".join(sorted(set(raw) & set(RETIRED_GATE_KEYS)))
        raise ConfigError(f"{name} contains removed parameters: {retired}{_RETIRED_HINT}")
    known_keys(raw, name, set(GATE_KEYS))
    return GateSettings(
        C=number(raw.get("C", defaults.C if defaults else None), f"{name}.C"),
        n_background=integer(
            raw.get("n_background", defaults.n_background if defaults else None), f"{name}.n_background", 0,
        ),
        w_seed=number(raw.get("w_seed", defaults.w_seed if defaults else None), f"{name}.w_seed"),
    )


# The removed keys pass the section's own check so that `gate_settings` names them with the reason.
register(Section(
    "gate", lambda value: gate_settings(value, "gate"), keys=GATE_KEYS + RETIRED_GATE_KEYS, optional=RETIRED_GATE_KEYS,
))
