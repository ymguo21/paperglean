"""Journal articles listed in PubMed by title abbreviation, through NCBI E-utilities."""

from collections.abc import Iterator, Mapping, Sequence
from datetime import date
from typing import Any

import httpx

from paperglean.models import Bucket, SourceRecord
from paperglean.papers import pubmed

OPTIONS = ("dropped_types", "query")


def validate_options(raw: Mapping[str, Any], *, query: str | None = None) -> dict[str, Any]:
    """`sources.<id>` for a PubMed journal.

    `dropped_types` lists the publication types that are not research articles (default
    `pubmed.DROPPED_TYPES`). `query` is a PubMed search expression ANDed to the journal and date query,
    so only matching records are listed (default: the venue's own, `query` in `pubmed_journal`); an
    empty string lists every record.
    """
    unknown = sorted(map(str, raw.keys() - set(OPTIONS)))
    if unknown:
        raise ValueError(f"unknown options {', '.join(unknown)} (allowed: {', '.join(OPTIONS)})")
    types = raw.get("dropped_types", list(pubmed.DROPPED_TYPES))
    if not isinstance(types, list) or not all(isinstance(kind, str) and kind.strip() for kind in types):
        raise ValueError("dropped_types must be a list of PubMed publication types")
    expression = raw.get("query", query)
    if expression is not None and not isinstance(expression, str):
        raise ValueError("query must be a PubMed search expression (a string)")
    return {
        "dropped_types": tuple(kind.strip() for kind in types),
        "query": " ".join(expression.split()) or None if expression else None,
    }


class PubmedAdapter:
    """Articles of one journal that PubMed entered from `since` to `until`, newest first.

    `query`, a PubMed search expression, narrows the listing to matching records.
    A record is dated by the day PubMed entered it, so a journal resumes where its last ingest stopped
    even when PubMed lists an article days after its publication; the publication date stays in `raw`.
    Records whose publication types include one of `dropped_types` are skipped and counted under
    `skipped_article_type`, records without an abstract under `skipped_no_abstract`.
    """

    def __init__(
        self, name: str, abbreviation: str, *, source: str, until: date, client: httpx.Client,
        dropped_types: Sequence[str] = pubmed.DROPPED_TYPES, key: str | None = None, pdf_url: str | None = None,
        query: str | None = None, stats: dict | None = None,
    ):
        self.name = name
        self.abbreviation = abbreviation
        self.source = source
        self.until = until
        self.client = client
        self.dropped_types = tuple(dropped_types)
        self.key = key
        self.pdf_url = pdf_url
        self.query = query
        self.stats = {} if stats is None else stats

    def _count(self, name: str) -> None:
        self.stats[name] = self.stats.get(name, 0) + 1

    def _record(self, found: pubmed.Article) -> SourceRecord | None:
        if pubmed.dropped(found, self.dropped_types):
            self._count("skipped_article_type")
            return None
        if not found.abstract:
            self._count("skipped_no_abstract")
            return None
        listed = found.entered or found.published
        if listed is None:
            return None
        pdf_url = None
        if self.pdf_url and found.doi:
            pdf_url = self.pdf_url.format(doi=found.doi, doi_suffix=found.doi.split("/", 1)[-1])
        return pubmed.source_record(
            found, source=self.source, bucket=Bucket.JOURNAL, paper_date=listed, venue=self.name, venue_year=None,
            pdf_url=pdf_url, article_type=", ".join(found.publication_types) or None,
            raw={
                "pmid": found.pmid, "entered": listed.isoformat(), "publication_types": list(found.publication_types),
                **({"published": found.published.isoformat()} if found.published else {}),
                **({"preprint_pmid": found.preprint_pmid} if found.preprint_pmid else {}),
            },
        )

    def fetch(self, *, since: date | None = None, limit: int | None = None) -> Iterator[SourceRecord]:
        if limit == 0:
            return
        if since is None:
            raise ValueError(f"{self.name}: a PubMed listing needs a start date")
        count = 0
        for found in pubmed.journal_articles(
            self.client, self.abbreviation, since, self.until, self.key, self.query,
        ):
            record = self._record(found)
            if record is None:
                continue
            yield record
            count += 1
            if limit is not None and count >= limit:
                return
