"""Settings sections for screening: the `screening` rubric choice and the `try_factor` budget.

Rubrics and contribution profiles come from `paperglean.screen.rubrics`, so plugins must be loaded first.
"""

from dataclasses import dataclass

from paperglean.settings import ConfigError, Section, integer, register, strings
from paperglean.settings.legacy import SubscriptReads
from paperglean.sources.registry import plugin_hint


@dataclass(frozen=True, kw_only=True)
class ScreeningSettings(SubscriptReads):
    rubric: str
    profiles: tuple[str, ...] = ()  # extra contribution profiles, in prompt order


def _load(raw: dict) -> ScreeningSettings:
    """Validate the `screening` block against the registered rubrics and contribution profiles."""
    from paperglean.screen import rubrics

    name = raw.get("rubric")
    if rubrics.get(name) is None:
        raise ConfigError(f"screening.rubric must be one of {', '.join(rubrics.names())} (got {name!r}){plugin_hint()}")
    profiles = strings(raw.get("profiles") if raw.get("profiles") is not None else [], "screening.profiles")
    try:
        rubrics.select(name, profiles)
    except ValueError as exc:
        raise ConfigError(f"screening.profiles: {exc}{plugin_hint()}") from None
    return ScreeningSettings(rubric=name, profiles=profiles)


# How many candidates per card slot screening may try before giving up on the slot (LLM cost control).
register(Section("try_factor", lambda value: integer(value, "try_factor", 1)))
register(Section("screening", _load, keys=("rubric", "profiles")))
