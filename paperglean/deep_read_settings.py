"""The `deep_read` settings section: the skills a deep-read conversation is told to use."""

import re
from dataclasses import dataclass

from paperglean.settings import ConfigError, Section, register, text

# A skill name as agents list it: `name`, or `plugin:name` for a plugin's skill.
_SKILL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(:[A-Za-z0-9][A-Za-z0-9._-]*)?")


@dataclass(frozen=True, kw_only=True)
class DeepReadSettings:
    explain_skill: str
    archive_skill: str


def _skill(value: object, name: str) -> str:
    skill = text(value, name).strip()
    if not _SKILL.fullmatch(skill):
        raise ConfigError(f"{name} must be a skill name such as paperglean-explainer or plugin:skill")
    return skill


def _load(raw: dict) -> DeepReadSettings:
    return DeepReadSettings(
        explain_skill=_skill(raw.get("explain_skill"), "deep_read.explain_skill"),
        archive_skill=_skill(raw.get("archive_skill"), "deep_read.archive_skill"),
    )


register(Section("deep_read", _load, keys=("explain_skill", "archive_skill")))
