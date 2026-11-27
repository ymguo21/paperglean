"""Settings sections and the validators they share.

`paperglean.config.load_settings` merges `paperglean/resources/settings.yaml` with the user's
`settings.yaml` and loads every registered `Section`. See docs/development/settings.md for how to
add a setting.
"""

from paperglean.settings.registry import Section, register, retire, sections
from paperglean.settings.validate import (
    ConfigError,
    boolean,
    integer,
    iso_date,
    known_keys,
    mapping,
    merge,
    number,
    read_yaml,
    strings,
    text,
)

__all__ = [
    "ConfigError", "Section", "boolean", "integer", "iso_date", "known_keys", "mapping", "merge", "number",
    "read_yaml", "register", "retire", "sections", "strings", "text",
]
