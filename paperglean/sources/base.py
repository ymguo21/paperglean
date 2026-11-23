"""Protocol implemented by each PaperGlean source adapter."""

from collections.abc import Iterator
from datetime import date
from typing import Protocol

from paperglean.models import SourceRecord


class SourceAdapter(Protocol):
    """Collect normalized records for a source or a configured venue-year."""

    def fetch(
        self, *, since: date | None = None, limit: int | None = None
    ) -> Iterator[SourceRecord]:
        """Yield records since an inclusive date, respecting the sample limit."""
        ...
