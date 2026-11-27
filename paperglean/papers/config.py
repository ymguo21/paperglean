"""Settings the paper tools read: PDF download limits and provider keys."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

ENV_KEYS = ("OPENREVIEW_USERNAME", "OPENREVIEW_PASSWORD", "S2_API_KEY", "NCBI_API_KEY")


@dataclass(frozen=True, kw_only=True)
class PDFSettings:
    timeout_seconds: float
    max_bytes: int


DEFAULT_PDF = PDFSettings(timeout_seconds=30, max_bytes=50 * 1024 * 1024)


@dataclass(frozen=True)
class PaperSettings:
    """What every paper operation needs; a host's richer settings object may provide the same two fields."""

    pdf: PDFSettings = DEFAULT_PDF
    env: Mapping[str, str] = field(default_factory=dict)


def load_env(path: Path | None) -> dict[str, str]:
    """Read provider keys from the environment, falling back to a .env file."""
    dotenv = dotenv_values(path, interpolate=False) if path and path.is_file() else {}
    return {key: value for key in ENV_KEYS if (value := os.getenv(key, dotenv.get(key)))}
