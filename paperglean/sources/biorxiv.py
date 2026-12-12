"""bioRxiv's new preprints, from its public API (`api.biorxiv.org/details`).

The API lists every version posted in a date interval, 30 per page, optionally for one category. The
feed keeps first versions only, so a preprint is collected once, on the day it was first posted. A
record whose preprint has been published carries the journal DOI as its `doi` and the bioRxiv DOI as
its `preprint_doi`; a later journal record with that DOI is the same paper.
"""

from collections.abc import Iterator, Mapping, Sequence
from datetime import date
from typing import Any

import httpx

from paperglean.models import Bucket, SourceRecord

API = "https://api.biorxiv.org/details/biorxiv"
NAME = "bioRxiv"
CATEGORIES = (
    "animal behavior and cognition", "biochemistry", "bioengineering", "bioinformatics", "biophysics",
    "cancer biology", "cell biology", "clinical trials", "developmental biology", "ecology", "epidemiology",
    "evolutionary biology", "genetics", "genomics", "immunology", "microbiology", "molecular biology", "neuroscience",
    "paleontology", "pathology", "pharmacology and toxicology", "physiology", "plant biology",
    "scientific communication and education", "synthetic biology", "systems biology", "zoology",
)
DEFAULT_CATEGORIES = (
    "bioinformatics", "genomics", "genetics", "systems biology", "biophysics", "synthetic biology",
)


def validate_options(raw: Mapping[str, Any]) -> dict[str, Any]:
    """`sources.biorxiv`: `categories`, the bioRxiv subject categories to collect."""
    unknown = sorted(map(str, raw.keys() - {"categories"}))
    if unknown:
        raise ValueError(f"unknown options {', '.join(unknown)} (allowed: categories)")
    categories = raw.get("categories", list(DEFAULT_CATEGORIES))
    if (
        not isinstance(categories, list | tuple) or not categories
        or not all(isinstance(name, str) for name in categories)
    ):
        raise ValueError("categories must be a nonempty list of bioRxiv categories")
    names = [" ".join(name.replace("_", " ").split()).casefold() for name in categories]
    if wrong := [name for name in names if name not in CATEGORIES]:
        raise ValueError(f"unknown bioRxiv categories {', '.join(wrong)} (choose from {', '.join(CATEGORIES)})")
    if len(set(names)) != len(names):
        raise ValueError("categories lists a category more than once")
    return {"categories": tuple(names)}


def _authors(value: str | None) -> tuple[str, ...]:
    """bioRxiv's "Last, F. M.; Other, A." as ("F. M. Last", "A. Other")."""
    names = []
    for author in (value or "").split(";"):
        last, _, first = author.strip().partition(",")
        if name := " ".join(f"{first.strip()} {last.strip()}".split()):
            names.append(name)
    return tuple(names)


def _published(value: str | None) -> str | None:
    value = (value or "").strip()
    return value if value.startswith("10.") else None


def record(item: Mapping[str, Any]) -> SourceRecord | None:
    """A first-version bioRxiv record, or None for a later version or an incomplete one."""
    if str(item.get("version", "")).strip() != "1":
        return None
    doi, title = (item.get("doi") or "").strip(), " ".join((item.get("title") or "").split())
    try:
        posted = date.fromisoformat(item.get("date") or "")
    except ValueError:
        return None
    if not doi or not title:
        return None
    published = _published(item.get("published"))
    return SourceRecord(
        source="biorxiv", source_id=doi, bucket=Bucket.FEED, title=title,
        abstract=" ".join((item.get("abstract") or "").split()), authors=_authors(item.get("authors")),
        paper_date=posted, url=f"https://www.biorxiv.org/content/{doi}v1", doi=published or doi, preprint_doi=doi,
        venue=NAME, article_type=item.get("type") or None,
        raw={
            "biorxiv_doi": doi, "version": "1", "category": item.get("category"),
            **({"published_doi": published} if published else {}),
        },
    )


def fetch(
    client: httpx.Client, categories: Sequence[str], since: date, until: date, stats: dict | None = None,
) -> Iterator[SourceRecord]:
    """First versions posted from `since` to `until` in these categories, category by category."""
    stats = {} if stats is None else stats
    seen = set()
    for category in categories:
        cursor = 0
        while True:
            response = client.get(f"{API}/{since.isoformat()}/{until.isoformat()}/{cursor}",
                                  params={"category": category.replace(" ", "_")})
            response.raise_for_status()
            data = response.json()
            items = data.get("collection") or []
            message = (data.get("messages") or [{}])[0]
            for item in items:
                found = record(item)
                if found is None:
                    stats["skipped_later_version"] = stats.get("skipped_later_version", 0) + 1
                elif found.source_id not in seen:
                    seen.add(found.source_id)
                    yield found
            cursor += len(items)
            try:
                total = int(message.get("total", 0))
            except (TypeError, ValueError):
                total = 0
            if not items or cursor >= total:
                break
