"""Settings the paper tools read: PDF download limits, the full-text routes, search sources and provider keys."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from dotenv import dotenv_values

from .plugins import declared_env

ENV_KEYS = ("OPENREVIEW_USERNAME", "OPENREVIEW_PASSWORD", "S2_API_KEY", "OPENALEX_API_KEY")
# A route is the ordered list of full-text fetchers for papers from one kind of source; every fetch names one.
ROUTES = ("ml", "ai4bio")
ROUTE_PAPERS = {  # which papers belong to each route, as help texts say it
    "ml": "arXiv and OpenReview papers and ML conferences and journals",
    "ai4bio": "journal articles with a DOI, PubMed or PMC records, and bioRxiv",
}
# The default orders, which `fulltext` in paperglean/resources/settings.yaml repeats. `ml` reads arXiv first; `ai4bio`
# reads the published version first (PMC, the publisher's PDF) and preprints after it, because a journal article's
# published text is what was reviewed and its preprint may differ.
DEFAULT_FETCH_ROUTES = MappingProxyType({
    "ml": ("arxiv_html", "arxiv_pdf", "venue_pdf", "openreview_pdf", "openalex_pdf", "s2_pdf"),
    "ai4bio": ("pmc", "venue_pdf", "biorxiv", "arxiv_html", "arxiv_pdf", "openalex_pdf", "s2_pdf"),
})


def check_route(route: object) -> str:
    """The route, or a ValueError that names both routes and the papers each one is for."""
    if route in ROUTES:
        return route
    choices = "; ".join(f"{name} for {papers}" for name, papers in ROUTE_PAPERS.items())
    raise ValueError(f"Unknown full-text route {route!r}: use {choices}")


def other_route(route: str) -> str:
    return next(name for name in ROUTES if name != route)
DEFAULT_SEARCH_SOURCES = ("s2", "arxiv", "openreview", "openalex", "pubmed")


@dataclass(frozen=True, kw_only=True)
class PDFSettings:
    timeout_seconds: float
    max_bytes: int


DEFAULT_PDF = PDFSettings(timeout_seconds=30, max_bytes=50 * 1024 * 1024)


@dataclass(frozen=True)
class PaperSettings:
    """What every paper operation needs; a host's richer settings object may provide the same fields.

    `fetch_routes` names, for each route (`ml`, `ai4bio`), the registered full-text fetchers to try, in
    order (see `fetchers`), and `search_sources` the registered search sources offered, the default first
    (see `search_sources`).
    """

    pdf: PDFSettings = DEFAULT_PDF
    env: Mapping[str, str] = field(default_factory=dict)
    fetch_routes: Mapping[str, tuple[str, ...]] = DEFAULT_FETCH_ROUTES
    search_sources: tuple[str, ...] = DEFAULT_SEARCH_SOURCES


def load_env(path: Path | None, *names: str) -> dict[str, str]:
    """Read `names`, the paper tools' keys and the variables plugins declare, from the environment or a .env file.

    A variable set in the process environment wins over the same name in the file. Load plugins
    first, so their declared variables are included.
    """
    dotenv = dotenv_values(path, interpolate=False) if path and path.is_file() else {}
    keys = dict.fromkeys((*names, *ENV_KEYS, *declared_env()))
    return {key: value for key in keys if (value := os.getenv(key, dotenv.get(key)))}
