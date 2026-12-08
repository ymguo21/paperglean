"""The settings sections that `paperglean.config.load_settings` composes.

A section is one top-level key of `settings.yaml`. The area of the code that uses it declares the
section next to its code: the keys it accepts, a loader that validates the merged YAML value and
returns the typed value the rest of the code reads, and the `.env` variables it needs. Loading
calls every registered section in turn; it knows no section's keys itself.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Literal

from paperglean.settings.validate import ConfigError, known_keys, mapping


@dataclass(frozen=True)
class Section:
    """One top-level key of `settings.yaml` and how to turn its value into what the code reads.

    `key` is the YAML key. `load` receives the merged value (the bundled default deep-merged with the
    user's override; `missing` when the key is absent) and returns the typed value, raising
    `ConfigError` for an invalid one. The value is stored as `Settings.<attribute>` (default: `key`).

    `keys` lists the keys a mapping section accepts, with dotted names for nested mappings
    (`reasoning.effort`); a mapping whose keys are ids, such as `embedding.options`, is listed by
    its own name only and validated by `load`. With `keys` set, loading first checks that the value is
    a mapping and then handles keys outside `keys`: `unknown="reject"` raises "<name> contains
    unknown parameters: ..." and `unknown="warn"` ignores them and records a warning that
    `paperglean check` prints; `hint` is appended to either message for the section's own keys.
    `retired_keys` maps top-level keys the section once accepted and no longer reads to their replacement:
    a user file that still sets one keeps loading, and the warning says it no longer has an effect.
    Leave `keys` as None for a scalar, a list or a mapping keyed by ids, and validate it in `load`.

    Every key in `keys` needs a default in `paperglean/resources/settings.yaml` unless it is listed in
    `optional`; a test enforces this. `env` names the `.env` variables the section reads, and
    `finish`, when set, receives the loaded value and the credentials read from `.env` (empty when
    credentials are not loaded) and returns the final value.
    """

    key: str
    load: Callable[[Any], Any]
    _: KW_ONLY
    attribute: str | None = None
    keys: tuple[str, ...] | None = None
    unknown: Literal["reject", "warn"] = "reject"
    hint: str = ""
    optional: tuple[str, ...] = ()
    retired_keys: Mapping[str, str] = field(default_factory=dict)
    missing: Any = None
    env: tuple[str, ...] = ()
    finish: Callable[[Any, Mapping[str, str]], Any] | None = None

    @property
    def name(self) -> str:
        """The `Settings` attribute this section fills."""
        return self.attribute or self.key

    def levels(self) -> dict[tuple[str, ...], set[str]]:
        """The accepted keys of each declared mapping, by path below the section key; empty without `keys`."""
        if self.keys is None:
            return {}
        levels: dict[tuple[str, ...], set[str]] = {(): set()}
        for dotted in self.keys:
            parts = tuple(dotted.split("."))
            for depth, part in enumerate(parts):
                levels.setdefault(parts[:depth], set()).add(part)
        return levels


_SECTIONS: dict[str, Section] = {}
_RETIRED: dict[str, str] = {}


def register(section: Section) -> Section:
    """Add a section; its key and attribute must be new."""
    if section.key in _SECTIONS or section.key in _RETIRED:
        raise ValueError(f"Settings section {section.key!r} is already registered")
    if any(other.name == section.name for other in _SECTIONS.values()):
        raise ValueError(f"Settings attribute {section.name!r} is already filled by another section")
    _SECTIONS[section.key] = section
    return section


def retire(key: str, message: str) -> None:
    """Reject a removed top-level key in a user's settings.yaml with `message` (`{file}` names that file)."""
    if key in _SECTIONS or key in _RETIRED:
        raise ValueError(f"Settings key {key!r} is already registered")
    _RETIRED[key] = message


def sections() -> tuple[Section, ...]:
    """The registered sections, in registration order."""
    return tuple(_SECTIONS.values())


def retired() -> dict[str, str]:
    """Removed top-level keys and the message that explains each."""
    return dict(_RETIRED)


def _unknown_keys(section: Section, value: dict, warnings: list[str]) -> None:
    for path, known in section.levels().items():
        raw: Any = value
        for part in path:
            raw = raw.get(part) if isinstance(raw, dict) else None
        if not isinstance(raw, dict):
            continue  # the loader reports a value of the wrong type
        name = ".".join((section.key, *path))
        hint = "" if path else section.hint
        retired = section.retired_keys if not path else {}
        for key in sorted(raw.keys() & retired.keys(), key=str):
            warnings.append(f"{name}.{key} no longer has an effect and is ignored; use {retired[key]} instead")
        known = known | retired.keys()
        if section.unknown == "reject":
            known_keys(raw, name, known, hint=hint)
            continue
        for key in sorted(raw.keys() - known, key=str):
            warnings.append(
                f"{name}.{key} is not a setting and is ignored (known keys in {name}: {', '.join(sorted(known))}){hint}"
            )


def load(raw: dict, order: Sequence[Section] | None = None) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Load every registered section from the merged settings; return the values by attribute and the warnings.

    Sections load in `order` (default: registration order), so the first invalid one reports.
    """
    warnings: list[str] = []
    values: dict[str, Any] = {}
    for section in order if order is not None else _SECTIONS.values():
        value = raw.get(section.key, section.missing)
        if section.keys is not None:
            _unknown_keys(section, mapping(value, section.key), warnings)
        values[section.name] = section.load(value)
    top = [
        f"{key} is not a setting and is ignored (known top-level keys: {', '.join(sorted(_SECTIONS))})"
        for key in sorted(raw.keys() - _SECTIONS.keys(), key=str)
    ]
    return values, (*top, *warnings)


def env_names() -> tuple[str, ...]:
    """The `.env` variables the registered sections read."""
    return tuple(dict.fromkeys(name for section in _SECTIONS.values() for name in section.env))


def finish(values: dict[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    """Apply each section's `finish` step to the loaded values."""
    for section in _SECTIONS.values():
        if section.finish is not None:
            values[section.name] = section.finish(values[section.name], env)
    return values


__all__ = ["ConfigError", "Section", "env_names", "finish", "load", "register", "retire", "retired", "sections"]
