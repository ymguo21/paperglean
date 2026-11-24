"""Parse Retry-After headers shared by paper sources and embedding providers."""

from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from math import isfinite


def retry_after(value: str | None, *, now: float | None = None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            current = datetime.now(UTC) if now is None else datetime.fromtimestamp(now, UTC)
            seconds = (parsedate_to_datetime(value).astimezone(UTC) - current).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(0.0, seconds) if isfinite(seconds) else None
