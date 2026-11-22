"""COLT proceedings from the PMLR volume catalog."""

import re
from collections.abc import Iterator
from datetime import date
from urllib.parse import urljoin

import httpx
import yaml
from bs4 import BeautifulSoup

from paperflow.models import Bucket, DecisionType, SourceRecord
from paperflow.sources.arxiv_rate import arxiv_request_hooks

CATALOG_URL = "https://proceedings.mlr.press/"


class ColtAdapter:
    def __init__(self, year: int, *, request_interval_seconds: float = 3):
        self.year = year
        self.request_interval = request_interval_seconds

    def fetch(
        self, *, since: date | None = None, limit: int | None = None
    ) -> Iterator[SourceRecord]:
        if limit == 0:
            return
        with httpx.Client(
            headers={"User-Agent": "paperflow/0.1"}, follow_redirects=True, timeout=30,
            event_hooks=arxiv_request_hooks(self.request_interval),
        ) as client:
            catalog = client.get(CATALOG_URL)
            catalog.raise_for_status()
            page = BeautifulSoup(catalog.text, "html.parser")
            venue_pattern = re.compile(rf"\b(?:COLT|Conference on Learning Theory)\s+{self.year}\b", re.I)
            volume = next(
                (entry.a["href"] for entry in page.select("li:has(a[href])")
                 if entry.a and venue_pattern.search(entry.get_text(" ", strip=True))),
                None,
            )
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
                venue="COLT",
                venue_year=self.year,
                decision_type=DecisionType.UNTIERED,
                raw={"volume": entry["volume"], "publication_date": paper_date.isoformat()},
            )
            count += 1
            if limit is not None and count >= limit:
                break
