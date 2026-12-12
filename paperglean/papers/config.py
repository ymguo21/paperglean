"""Settings the paper tools read: PDF download limits, the full-text fetch order, search sources and provider keys."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

from .plugins import declared_env

ENV_KEYS = ("OPENREVIEW_USERNAME", "OPENREVIEW_PASSWORD", "S2_API_KEY", "OPENALEX_API_KEY")
DEFAULT_FETCH_ORDER = ("arxiv_html", "arxiv_pdf", "venue_pdf", "openreview_pdf", "openalex_pdf", "s2_pdf")
DEFAULT_SEARCH_SOURCES = ("s2", "arxiv", "openreview", "openalex", "pubmed")


@dataclass(frozen=True, kw_only=True)
class PDFSettings:
    timeout_seconds: float
    max_bytes: int


DEFAULT_PDF = PDFSettings(timeout_seconds=30, max_bytes=50 * 1024 * 1024)


@dataclass(frozen=True)
class PaperSettings:
    """What every paper operation needs; a host's richer settings object may provide the same fields.

    `fetch_order` names the registered full-text fetchers to try, in order (see `fetchers`), and
    `search_sources` the registered search sources offered, the default first (see `search_sources`).
    """

    pdf: PDFSettings = DEFAULT_PDF
    env: Mapping[str, str] = field(default_factory=dict)
    fetch_order: tuple[str, ...] = DEFAULT_FETCH_ORDER
    search_sources: tuple[str, ...] = DEFAULT_SEARCH_SOURCES


def load_env(path: Path | None, *names: str) -> dict[str, str]:
    """Read `names`, the paper tools' keys and the variables plugins declare, from the environment or a .env file.

    A variable set in the process environment wins over the same name in the file. Load plugins
    first, so their declared variables are included.
    """
    dotenv = dotenv_values(path, interpolate=False) if path and path.is_file() else {}
    keys = dict.fromkeys((*names, *ENV_KEYS, *declared_env()))
    return {key: value for key in keys if (value := os.getenv(key, dotenv.get(key)))}
