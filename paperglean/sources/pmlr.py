"""Conference proceedings from the PMLR volume catalog (COLT and declared PMLR venues)."""

import re
from collections.abc import Iterator
from datetime import date
from urllib.parse import urljoin

import httpx
import yaml
from bs4 import BeautifulSoup

from paperglean.models import Bucket, DecisionType, SourceRecord
from paperglean.papers.rate import source_client

CATALOG_URL = "https://proceedings.mlr.press/"


def _client() -> httpx.Client:
    return source_client(follow_redirects=True, timeout=30)


def volume_pattern(match: str) -> re.Pattern[str]:
    """Match a catalog entry naming the venue (any alternative in `match`) followed by its year."""
    return re.compile(rf"\b(?:{match})\s+([0-9]{{4}})\b", re.I)


def volumes(client: httpx.Client, match: str) -> dict[int, str]:
    """Map each year to the newest catalog volume whose title matches."""
    pattern = volume_pattern(match)
    catalog = client.get(CATALOG_URL)
    catalog.raise_for_status()
    found = {}
    for entry in BeautifulSoup(catalog.text, "html.parser").select("li:has(a[href])"):
        if entry.a and (year := pattern.search(entry.get_text(" ", strip=True))):
            found.setdefault(int(year[1]), entry.a["href"])
    return found


def editions(name: str, match: str) -> list[int]:
    """Years with a PMLR volume for the venue, newest first."""
    with _client() as client:
        found = volumes(client, match)
    if not found:
        raise ValueError(f"PMLR lists no {name} volumes")
    return sorted(found, reverse=True)


class PmlrAdapter:
    def __init__(
        self, name: str, match: str, year: int, *, source: str,
        decision: DecisionType = DecisionType.UNTIERED,
    ):
        self.name = name
        self.match = match
        self.year = year
        self.source = source
        self.decision = decision

    def fetch(
        self, *, since: date | None = None, limit: int | None = None
    ) -> Iterator[SourceRecord]:
        if limit == 0:
            return
        with _client() as client:
            volume = volumes(client, self.match).get(self.year)
            if volume is None:
                raise ValueError(f"PMLR has no published {self.name} {self.year} volume")
            url = urljoin(CATALOG_URL, f"{volume.rstrip('/')}/assets/bib/citeproc.yaml")
            listing = client.get(url)
            listing.raise_for_status()
        entries = yaml.safe_load(listing.text)
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"No {self.name} papers found in {url}")
        count = 0
        for entry in entries:
            if not entry.get("abstract"):
                continue
            paper_date = date(*entry["issued"]["date-parts"])
            if since is not None and paper_date < since:
                continue
            yield SourceRecord(
                source=self.source,
                source_id=entry["id"],
                bucket=Bucket.CONFERENCE,
                title=entry["title"],
                abstract=entry["abstract"],
                authors=tuple(" ".join(filter(None, (author.get("given"), author.get("family"))))
                              for author in entry.get("author", ())),
                paper_date=paper_date,
                url=entry["URL"],
                pdf_url=entry.get("PDF"),
                doi=entry.get("DOI"),
                venue=self.name,
                venue_year=self.year,
                decision_type=self.decision,
                raw={"volume": entry["volume"], "publication_date": paper_date.isoformat()},
            )
            count += 1
            if limit is not None and count >= limit:
                break
