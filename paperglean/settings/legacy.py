"""Temporary dictionary-style reads of typed settings sections."""

from typing import Any


class SubscriptReads:
    """Let `section["field"]`, `section.get("field")` and `"field" in section` read a typed section's
    fields and properties.

    This exists only until the remaining call sites that still subscript `settings.embedding`,
    `settings.llm` and `settings.screening` are converted to attribute reads; then delete it.
    """

    def __getitem__(self, key: str) -> Any:
        if not isinstance(key, str) or key.startswith("_"):
            raise KeyError(key)
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(key) from None

    def __contains__(self, key: object) -> bool:
        # As with the dictionaries these sections replace, an unset optional value (None) is absent.
        return isinstance(key, str) and self.get(key) is not None

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default
