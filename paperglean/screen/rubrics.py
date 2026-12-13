"""Screening rubrics: the instructions, output schema and contribution profiles a paper is screened and scored with.

A rubric is a prompt template plus an output JSON schema. A contribution profile is one field's contribution
types and scoring guidance (`ml` is the ML rubric's own). Plugins add profiles to an existing rubric with
`register_profile`, or a whole rubric with `register_rubric`; users select them under `screening` in settings.
"""

import copy
import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from jsonschema import Draft202012Validator, SchemaError

from paperglean.papers import plugins as _plugins
from paperglean.paths import RESOURCES

NAME = re.compile(r"[a-z][a-z0-9_]*")
DEFAULT = "ml"
RUBRIC_KIND = "rubric"
PROFILE_KIND = "contribution profile"

# Placeholders a template may use. The profile ones are filled from the selected contribution profiles.
PROFILE_CHOICES = "profile choices"
PROFILE_SOUNDNESS = "profile soundness checks"
PROFILE_CARD_RULES = "profile card rules"
CONTRIBUTION_TYPES = "contribution types"
PROFILE_PLACEHOLDERS = (PROFILE_CHOICES, PROFILE_SOUNDNESS, PROFILE_CARD_RULES, CONTRIBUTION_TYPES)
PROFILE_PLACEHOLDERS_REQUIRED = (PROFILE_CHOICES, CONTRIBUTION_TYPES)
USER_PLACEHOLDERS = (
    "output_language",
    "topics: id, name, description for each active topic",
    "negative_constraints",
    "quality_preferences.prefer, one bullet per line",
    "quality_preferences.avoid, one bullet per line",
)
PLACEHOLDER = re.compile(r"\{([^{}]+)\}")
_FILL = re.compile(r"^\{([^{}]+)\}\n|\{([^{}]+)\}", re.MULTILINE)

# The card text, in the order the model writes it: four parts, then the gist distilled from them.
SUMMARY_FIELDS = (
    ("summary", "background"), ("summary", "idea"), ("summary", "result"), ("summary", "evidence"), ("summary", "gist"),
)
# A rubric written before the card text had `evidence` may leave it out; registration requires the other four.
OPTIONAL_SUMMARY_FIELDS = (("summary", "evidence"),)
# A rubric written before the card text was renamed may keep `problem` and `contribution` (LEGACY_SUMMARY_FIELDS);
# its output is read under the new names (`card_text`).
LEGACY_SUMMARY_FIELDS = (("summary", "problem"), ("summary", "idea"), ("summary", "contribution"), ("summary", "gist"))
LEGACY_SUMMARY_NAMES = {"background": "problem", "result": "contribution"}
# Output fields PaperGlean itself reads (decisions, cards, deep reads, quality review); every rubric's schema keeps
# them required. Each path is a chain of object properties.
CORE_FIELDS = (
    ("profile",), ("classification",),
    *(path for path in SUMMARY_FIELDS if path not in OPTIONAL_SUMMARY_FIELDS),
    ("topic", "reason"), ("topic", "topic_id"), ("topic", "suggested_topic"),
    ("negative_hits",),
    ("quality", "reason"), ("quality", "soundness", "rating"),
)
# The sub-scores Quality is composed from (paperglean/quality/compose.py). A rubric written before them may keep the
# model's total `quality.score` instead (LEGACY_QUALITY_FIELDS); its score is then the paper's Quality.
QUALITY_FIELDS = (
    ("quality", "originality", "rating"), ("quality", "significance", "rating"), ("quality", "presentation", "rating"),
    ("quality", "preferences", "prefer"), ("quality", "preferences", "avoid"),
)
QUALITY_SCALES = (("quality", "originality", "rating"), ("quality", "significance", "rating"))
LEGACY_QUALITY_FIELDS = (("quality", "score"),)


@dataclass(frozen=True)
class ContributionType:
    """One kind of main contribution (`Theory`, `Method`, ...): a one-line definition and rating guidance bullets."""

    name: str
    definition: str
    guidance: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class ContributionProfile:
    """A field's contribution types and calibration, offered to the model as a value of the `profile` output field.

    `choice` tells the model when to pick this profile; `calibration` opens the profile's guidance (where the ratings sit
    for this field, at least what a rating of 4 means); `types` are the classifications it allows; `soundness` adds visible-issue checks for this profile.
    `card` are the profile's own card rules (its reader and what each part of the card text says); a profile without
    them follows the card rules of the first offered profile that has them.
    `id` is stored with every screening, so it is permanent.
    """

    id: str
    choice: str
    calibration: str
    types: tuple[ContributionType, ...]
    soundness: tuple[str, ...] = ()
    rubric: str = DEFAULT
    origin: str = "builtin"
    card: tuple[str, ...] = ()

    def type_names(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.types)


Validate = Callable[[dict[str, Any], Any, Any], None]


@dataclass(frozen=True, kw_only=True)
class Rubric:
    """Everything that defines how a paper is screened and scored.

    `template` is the instruction text. Besides the researcher's placeholders (`{output_language}`, ...), it holds
    `{profile choices}` and `{contribution types}`, and optionally `{profile soundness checks}`, each on a line of
    its own. `schema` is the output JSON schema; PaperGlean fills the `profile` and `classification` enums from the
    selected profiles, and it must keep `CORE_FIELDS` and either the sub-scores of `QUALITY_FIELDS` (the model rates
    `originality` and `significance` from 1 to 5; PaperGlean composes Quality from them) or, in a rubric written
    before them, the model's total `quality.score` (`LEGACY_QUALITY_FIELDS`). A rubric written before the card text was
    renamed may keep `summary.problem` and `summary.contribution` in place of `summary.background` and
    `summary.result` (`LEGACY_SUMMARY_FIELDS`). `profiles` are the rubric's own contribution profiles, always
    offered. `validate(output, paper, profile)` adds checks after PaperGlean's own (raise ValueError to reject the
    output; it may repair `output` in place).
    """

    name: str
    template: str
    schema: Mapping[str, Any]
    profiles: tuple[ContributionProfile, ...]
    validate: Validate | None = None
    origin: str = "builtin"


@dataclass(frozen=True)
class ActiveRubric:
    """A rubric with the contribution profiles selected in settings, ready to render."""

    rubric: Rubric
    profiles: tuple[ContributionProfile, ...]

    @property
    def types(self) -> dict[str, tuple[str, ...]]:
        """Allowed classifications per profile id."""
        return {item.id: item.type_names() for item in self.profiles}

    def schema(self) -> dict[str, Any]:
        schema = copy.deepcopy(dict(self.rubric.schema))
        properties = schema["properties"]
        properties["profile"]["enum"] = [item.id for item in self.profiles]
        properties["classification"]["enum"] = list(dict.fromkeys(
            name for item in self.profiles for name in item.type_names()
        ))
        return schema

    def profile_text(self) -> dict[str, str]:
        sections = []
        for item in self.profiles:
            lines = [f"## {item.id}", item.calibration]
            for kind in item.types:
                lines.append(f"- **{kind.name}:** {kind.definition}")
                lines.extend(f"  - {line}" for line in kind.guidance)
            sections.append("\n".join(lines))
        lead = next((item for item in self.profiles if item.card), None)
        card_rules = []
        for item in self.profiles:
            if item.card:
                card_rules.append("\n".join((f"Card rules for `{item.id}`:", *(f"- {line}" for line in item.card))))
            elif lead is not None:
                card_rules.append(f"Card rules for `{item.id}`: those for `{lead.id}`.")
        return {
            PROFILE_CHOICES: "\n".join(f"- `{item.id}`: {item.choice}" for item in self.profiles),
            PROFILE_SOUNDNESS: "\n".join(
                f"  - (`{item.id}`) {check}" for item in self.profiles for check in item.soundness
            ),
            PROFILE_CARD_RULES: "\n\n".join(card_rules),
            CONTRIBUTION_TYPES: "\n\n".join(sections),
        }

    def render(self, replacements: Mapping[str, str]) -> str:
        """Fill the template in one pass. A placeholder alone on its line that renders empty removes the line."""
        values = {**replacements, **self.profile_text()}

        def fill(match: re.Match) -> str:
            if match[1] is not None:
                return f"{values[match[1]]}\n" if values[match[1]] else ""
            return values[match[2]]

        return _FILL.sub(fill, self.rubric.template)


_rubrics: dict[str, Rubric] = {}
_profiles: dict[str, ContributionProfile] = {}  # profiles added to a rubric by plugins
_builtins_loaded = False


def _ml_rubric() -> Rubric:
    from paperglean.screen.ai4bio import AI4BIO_PROFILE
    from paperglean.screen.ml import ML_PROFILE

    return Rubric(
        name=DEFAULT,
        template=(RESOURCES / "screen.md").read_text(encoding="utf-8"),
        schema=json.loads((RESOURCES / "screen.schema.json").read_text(encoding="utf-8")),
        profiles=(ML_PROFILE, AI4BIO_PROFILE),
    )


def _ensure_builtins() -> None:
    global _builtins_loaded
    if not _builtins_loaded:
        _builtins_loaded = True
        register_rubric(_ml_rubric())


def _text(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string")
    if "\n" in value.strip():
        raise ValueError(f"{what} must be one line")
    return value.strip()


def _texts(value: Any, what: str) -> tuple[str, ...]:
    if isinstance(value, str):
        value = (value,)
    if not isinstance(value, Iterable):
        raise ValueError(f"{what} must be a list of strings")
    return tuple(_text(item, what) for item in value)


def _check_profile(profile: ContributionProfile) -> ContributionProfile:
    if not isinstance(profile, ContributionProfile):
        raise ValueError(f"Expected a ContributionProfile, got {type(profile).__name__}")
    if not isinstance(profile.id, str) or not NAME.fullmatch(profile.id):
        raise ValueError(f"Invalid contribution profile id {profile.id!r}: use lowercase letters, digits and _")
    where = f"Contribution profile {profile.id}"
    if not isinstance(profile.rubric, str) or not NAME.fullmatch(profile.rubric):
        raise ValueError(f"{where} names an invalid rubric {profile.rubric!r}")
    types = tuple(profile.types) if isinstance(profile.types, Iterable) else ()
    if not types or not all(isinstance(item, ContributionType) for item in types):
        raise ValueError(f"{where} needs at least one ContributionType")
    types = tuple(
        ContributionType(_text(item.name, f"{where}: a type name"), _text(item.definition, f"{where}: {item.name}"),
                         _texts(item.guidance, f"{where}: {item.name} guidance"))
        for item in types
    )
    names = [item.name for item in types]
    if len(set(names)) != len(names):
        raise ValueError(f"{where} lists a contribution type twice")
    return ContributionProfile(
        id=profile.id, choice=_text(profile.choice, f"{where}: choice"),
        calibration=_text(profile.calibration, f"{where}: calibration"), types=types,
        soundness=_texts(profile.soundness, f"{where}: soundness"), card=_texts(profile.card, f"{where}: card"),
        rubric=profile.rubric, origin=profile.origin,
    )


def _resolve(schema: Mapping[str, Any], value: Any) -> Any:
    """Follow local `$ref`s such as `#/$defs/dimension`."""
    seen = set()
    while isinstance(value, Mapping) and isinstance(ref := value.get("$ref"), str) and ref.startswith("#/"):
        if ref in seen:
            return None
        seen.add(ref)
        value = schema
        for part in ref[2:].split("/"):
            value = value.get(part) if isinstance(value, Mapping) else None
    return value


def _property(schema: Mapping[str, Any], node: Any, name: str) -> Mapping[str, Any] | None:
    if not isinstance(node, Mapping) or name not in node.get("required", ()):
        return None
    value = _resolve(schema, node.get("properties", {}).get(name))
    return value if isinstance(value, Mapping) else None


def _requires(schema: Mapping[str, Any], path: tuple[str, ...]) -> bool:
    node = schema
    for part in path:
        node = _property(schema, node, part)
        if node is None:
            return False
    return True


def _integer_scale(schema: Mapping[str, Any], path: tuple[str, ...]) -> bool:
    """Whether the property at `path` only allows integers from 1 to 5."""
    node = schema
    for part in path:
        node = _property(schema, node, part)
    enum = node.get("enum") if node is not None else None
    if enum is not None:
        return bool(enum) and all(type(value) is int and 1 <= value <= 5 for value in enum)
    return (node is not None and node.get("type") == "integer"
            and node.get("minimum", 0) >= 1 and node.get("maximum", 6) <= 5)


def _check_schema(name: str, schema: Any) -> dict[str, Any]:
    if not isinstance(schema, Mapping):
        raise ValueError(f"Rubric {name} needs a JSON schema mapping")
    schema = json.loads(json.dumps(schema))
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"Rubric {name} has an invalid schema: {exc.message}") from None
    legacy_summary = all(_requires(schema, path) for path in LEGACY_SUMMARY_FIELDS)
    for path in CORE_FIELDS:
        if legacy_summary and path in SUMMARY_FIELDS:
            continue
        if not _requires(schema, path):
            raise ValueError(f"Rubric {name} schema must require {'.'.join(path)}")
    if not all(_requires(schema, path) for path in LEGACY_QUALITY_FIELDS):
        for path in QUALITY_FIELDS:
            if not _requires(schema, path):
                raise ValueError(f"Rubric {name} schema must require {'.'.join(path)}")
        for path in QUALITY_SCALES:
            if not _integer_scale(schema, path):
                raise ValueError(f"Rubric {name} schema: {'.'.join(path)} must be an integer scale from 1 to 5")
    for part in ("profile", "classification"):
        if "enum" not in schema["properties"][part]:
            raise ValueError(f"Rubric {name} schema needs an enum on {part} for PaperGlean to fill")
    return schema


def register_rubric(rubric: Rubric) -> Rubric:
    """Add a rubric and its own profiles; names and profile ids must be new."""
    _ensure_builtins()
    if not isinstance(rubric, Rubric):
        raise ValueError(f"Expected a Rubric, got {type(rubric).__name__}")
    name = rubric.name
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError(f"Invalid rubric name {name!r}: use lowercase letters, digits and _ (start with a letter)")
    if name in _rubrics:
        raise ValueError(f"Rubric {name!r} is already registered ({_plugins.describe(_rubrics[name].origin)})")
    if not isinstance(rubric.template, str):
        raise ValueError(f"Rubric {name} needs its template as a string")
    used = set(PLACEHOLDER.findall(rubric.template))
    if unknown := used - {*USER_PLACEHOLDERS, *PROFILE_PLACEHOLDERS}:
        raise ValueError(f"Rubric {name} template uses unknown placeholders: {', '.join(sorted(unknown))}")
    if missing := [item for item in PROFILE_PLACEHOLDERS_REQUIRED if item not in used]:
        raise ValueError(f"Rubric {name} template needs {', '.join('{' + item + '}' for item in missing)}")
    if rubric.validate is not None and not callable(rubric.validate):
        raise ValueError(f"Rubric {name} needs a callable validate")
    schema = _check_schema(name, rubric.schema)
    own = tuple(_check_profile(item) for item in rubric.profiles)
    if not own:
        raise ValueError(f"Rubric {name} needs at least one contribution profile")
    for item in own:
        if item.rubric != name:
            raise ValueError(f"Rubric {name} includes profile {item.id}, which names rubric {item.rubric}")
        _check_new_profile(item.id)
    if len({item.id for item in own}) != len(own):
        raise ValueError(f"Rubric {name} lists a profile twice")
    rubric = Rubric(name=name, template=rubric.template, schema=schema, origin=rubric.origin, validate=rubric.validate,
                    profiles=tuple(replace(item, origin=rubric.origin) for item in own))
    _rubrics[name] = rubric
    _plugins.add(RUBRIC_KIND, name, origin=rubric.origin, undo=lambda: unregister_rubric(name))
    return rubric


def _check_new_profile(profile_id: str) -> None:
    for rubric in _rubrics.values():
        if any(item.id == profile_id for item in rubric.profiles):
            raise ValueError(f"Contribution profile {profile_id!r} is already part of rubric {rubric.name} "
                             f"({_plugins.describe(rubric.origin)})")
    if profile_id in _profiles:
        raise ValueError(f"Contribution profile {profile_id!r} is already registered "
                         f"({_plugins.describe(_profiles[profile_id].origin)})")


def register_profile(profile: ContributionProfile) -> ContributionProfile:
    """Add a contribution profile to the rubric it names; users enable it with `screening.profiles`."""
    _ensure_builtins()
    profile = _check_profile(profile)
    _check_new_profile(profile.id)
    _profiles[profile.id] = profile
    _plugins.add(PROFILE_KIND, profile.id, origin=profile.origin, undo=lambda: unregister_profile(profile.id))
    return profile


def unregister_rubric(name: str) -> Rubric | None:
    _ensure_builtins()
    _plugins.remove(RUBRIC_KIND, name)
    return _rubrics.pop(name, None)


def unregister_profile(profile_id: str) -> ContributionProfile | None:
    _ensure_builtins()
    _plugins.remove(PROFILE_KIND, profile_id)
    return _profiles.pop(profile_id, None)


def get(name: Any) -> Rubric | None:
    _ensure_builtins()
    return _rubrics.get(name) if isinstance(name, str) else None


def rubrics() -> list[Rubric]:
    """The built-in rubric first, then plugin rubrics in registration order."""
    _ensure_builtins()
    return sorted(_rubrics.values(), key=lambda rubric: rubric.name != DEFAULT)


def names() -> list[str]:
    return [rubric.name for rubric in rubrics()]


def added_profiles(rubric: str) -> list[ContributionProfile]:
    """Profiles that plugins registered for `rubric`, in registration order."""
    _ensure_builtins()
    return [item for item in _profiles.values() if item.rubric == rubric]


def select(rubric: str, extra: Iterable[str] = ()) -> ActiveRubric:
    """The rubric with its own profiles followed by the `extra` profiles, in the order given."""
    found = get(rubric)
    if found is None:
        raise ValueError(f"unknown rubric {rubric!r} (registered: {', '.join(names())})")
    available = {item.id: item for item in added_profiles(found.name)}
    chosen = list(found.profiles)
    for profile_id in extra:
        if any(item.id == profile_id for item in chosen):
            raise ValueError(f"profile {profile_id!r} is listed twice or is already part of rubric {found.name}")
        if profile_id not in available:
            known = ", ".join(available) or "none"
            raise ValueError(f"unknown profile {profile_id!r} for rubric {found.name} (registered: {known})")
        chosen.append(available[profile_id])
    return ActiveRubric(found, tuple(chosen))


def describe(item: Rubric | ContributionProfile) -> str:
    return _plugins.describe(item.origin)


def card_text(summary: Mapping[str, Any]) -> dict[str, str]:
    """A screening's card text under the current names, `gist`, `background`, `idea` and `result`.

    A rubric written before the rename outputs `problem` and `contribution`; they are read as `background` and
    `result`.
    """
    return {
        name: summary.get(name, summary.get(LEGACY_SUMMARY_NAMES.get(name, name), ""))
        for name in ("gist", "background", "idea", "result")
    }


__all__ = [
    "CORE_FIELDS", "LEGACY_QUALITY_FIELDS", "LEGACY_SUMMARY_FIELDS", "QUALITY_FIELDS", "SUMMARY_FIELDS", "ActiveRubric",
    "ContributionProfile", "ContributionType", "Rubric", "added_profiles", "card_text", "get", "names", "register_profile", "register_rubric", "rubrics", "select", "unregister_profile", "unregister_rubric",
]
