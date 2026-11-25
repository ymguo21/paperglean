"""COLT proceedings from the PMLR volume catalog."""

import re
from collections.abc import Iterator
from datetime import date
from urllib.parse import urljoin

import httpx
import yaml
from bs4 import BeautifulSoup

from paperglean.models import Bucket, DecisionType, SourceRecord
from paperglean.papers.rate import source_client
from paperglean.venues import VENUES

CATALOG_URL = "https://proceedings.mlr.press/"
_VOLUME = re.compile(r"\b(?:COLT|Conference on Learning Theory)\s+([0-9]{4})\b", re.I)


def _client() -> httpx.Client:
    return source_client(follow_redirects=True, timeout=30)


def _volumes(client: httpx.Client) -> dict[int, str]:
    catalog = client.get(CATALOG_URL)
    catalog.raise_for_status()
    volumes = {}
    for entry in BeautifulSoup(catalog.text, "html.parser").select("li:has(a[href])"):
        if entry.a and (match := _VOLUME.search(entry.get_text(" ", strip=True))):
            volumes.setdefault(int(match[1]), entry.a["href"])
    return volumes


def latest_colt_year() -> int:
    with _client() as client:
        volumes = _volumes(client)
    if not volumes:
        raise ValueError("PMLR lists no COLT volumes")
    return max(volumes)


class ColtAdapter:
    def __init__(self, year: int):
        self.year = year

    def fetch(
        self, *, since: date | None = None, limit: int | None = None
    ) -> Iterator[SourceRecord]:
        if limit == 0:
            return
        with _client() as client:
            volume = _volumes(client).get(self.year)
            if volume is None:
                raise ValueError(f"PMLR has no published COLT {self.year} volume")
            url = urljoin(CATALOG_URL, f"{volume.rstrip('/')}/assets/bib/citeproc.yaml")
            listing = client.get(url)
            listing.raise_for_status()
        entries = yaml.safe_load(listing.text)
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"No COLT papers found in {url}")
        count = 0
        for entry in entries:
            if not entry.get("abstract"):
                continue
            paper_date = date(*entry["issued"]["date-parts"])
            if since is not None and paper_date < since:
                continue
            yield SourceRecord(
                source="colt",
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
                venue=VENUES["colt"].name,
                venue_year=self.year,
                decision_type=DecisionType.UNTIERED,
                raw={"volume": entry["volume"], "publication_date": paper_date.isoformat()},
            )
            count += 1
            if limit is not None and count >= limit:
                break
