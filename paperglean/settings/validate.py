"""Validators shared by settings sections and the profile.

Each validator checks one value read from YAML and returns it in the type the code uses, or raises
`ConfigError` with a message that names the setting (`name`) the way the user writes it, such as
`gate.C` or `t_icl.seeds`. Messages are quoted by agents and playbooks, so keep them stable.
"""

from datetime import date
from importlib.resources.abc import Traversable
from math import isfinite
from typing import Any

import yaml


class ConfigError(ValueError):
    """A configuration file is missing, malformed, or invalid."""


def read_yaml(path: Traversable) -> tuple[bytes, dict[str, Any]]:
    """Read a YAML file that must hold a mapping; return its bytes and the parsed mapping."""
    try:
        content = path.read_bytes()
        data = yaml.safe_load(content.decode("utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"Could not read {path}: {exc}") from exc
    return content, mapping(data, str(path))


def merge(defaults: dict, overrides: dict) -> dict:
    """Merge `overrides` into `defaults`, recursing into mappings present in both."""
    merged = defaults.copy()
    for key, value in overrides.items():
        previous = merged.get(key)
        if isinstance(previous, dict) and isinstance(value, dict):
            value = merge(previous, value)
        merged[key] = value
    return merged


def mapping(value: Any, name: str) -> dict:
    """A YAML mapping."""
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be a mapping")
    return value


def text(value: Any, name: str) -> str:
    """A string that is not empty or blank, returned unchanged."""
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} must be a nonempty string")
    return value


def strings(value: Any, name: str) -> tuple[str, ...]:
    """A list of nonempty strings, returned as a tuple."""
    if not isinstance(value, list):
        raise ConfigError(f"{name} must be a list of strings")
    return tuple(text(item, name) for item in value)


def integer(value: Any, name: str, minimum: int, maximum: int | None = None) -> int:
    """An integer (not a bool or float) from `minimum` to `maximum` inclusive; no upper bound when `maximum` is None."""
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        bounds = f"{minimum}–{maximum}" if maximum is not None else f"at least {minimum}"
        raise ConfigError(f"{name} must be an integer ({bounds})")
    return value


def number(value: Any, name: str, *, allow_zero: bool = False) -> float:
    """A finite positive number (nonnegative with `allow_zero`), returned as a float."""
    if (
        type(value) not in (int, float)
        or value < 0
        or (value == 0 and not allow_zero)
        or not isfinite(value)
    ):
        kind = "nonnegative" if allow_zero else "positive"
        raise ConfigError(f"{name} must be a finite {kind} number")
    return float(value)


def boolean(value: Any, name: str) -> bool:
    """`true` or `false`; other truthy values are rejected."""
    if type(value) is not bool:
        raise ConfigError(f"{name} must be true or false")
    return value


def iso_date(value: Any, name: str) -> date:
    """A date, written unquoted in YAML or as a YYYY-MM-DD string."""
    if type(value) is date:
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    raise ConfigError(f"{name} must be a date in YYYY-MM-DD format")


def known_keys(raw: dict, name: str, known: set[str] | frozenset[str], *, hint: str = "") -> None:
    """Reject keys of the mapping `raw` (the setting `name`) outside `known`; `hint` is appended to the message."""
    unknown = raw.keys() - known
    if unknown:
        raise ConfigError(f"{name} contains unknown parameters: {', '.join(sorted(map(str, unknown)))}{hint}")
