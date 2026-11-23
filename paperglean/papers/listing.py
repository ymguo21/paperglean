"""Filter, rank and format records consistently across paper commands."""

from datetime import date

from paperglean.models import SourceRecord
from paperglean.papers import s2
from paperglean.papers.errors import SourceError


def year(record: SourceRecord) -> int | None:
    return record.venue_year or (record.paper_date.year if record.paper_date else None)


def listed(
    records: list[SourceRecord], *, since: int | None, sort: str, limit: int, api_key: str | None,
) -> tuple[list[SourceRecord], list[str]]:
    notices = []
    if since is not None:
        records = [record for record in records if (year(record) or 0) >= since]
    try:
        records = s2.enrich(records, api_key)
    except SourceError as exc:
        if sort == "citations":
            notices.append(f"Citation counts unavailable ({exc}). Using relevance order.")
            sort = "relevance"
    if sort == "date":
        records = sorted(
            records, key=lambda record: record.paper_date or date(year(record) or 1, 1, 1), reverse=True,
        )
    elif sort == "citations":
        records = sorted(records, key=lambda record: (
            record.citation_count if record.citation_count is not None else -1
        ), reverse=True)
    return records[:limit], notices


def record_dict(record: SourceRecord) -> dict:
    return {
        "title": record.title, "authors": list(record.authors), "year": year(record),
        "date": record.paper_date.isoformat() if record.paper_date else None,
        "venue": record.venue, "decision": record.decision_raw, "rating_mean": record.rating_mean,
        "citation_count": record.citation_count, "abstract": record.abstract, "url": record.url,
        "pdf_url": record.pdf_url,
        "ids": {
            "arxiv": record.arxiv_id, "doi": record.doi, "openreview": record.openreview_id,
            "s2": record.s2_id, "pmid": record.pmid,
        },
    }


def print_results(records: list[SourceRecord], notices: list[str]) -> None:
    for notice in notices:
        print(f"Notice: {notice}")
    for index, record in enumerate(records, start=1):
        data = record_dict(record)
        parts = [str(value) for value in (data["year"], data["venue"]) if value]
        if record.citation_count is not None:
            parts.append(f"{record.citation_count:,} citations")
        parts.extend(f"{kind}:{value}" for kind, value in data["ids"].items() if value)
        print(f"{index}. {record.title}")
        if parts:
            print(f"   {' · '.join(parts)}")
        if record.abstract:
            print(f"   {record.abstract}")


def print_record(data: dict, notices: list[str]) -> None:
    for notice in notices:
        print(f"Notice: {notice}")
    print(data["title"])
    for key, label in (
        ("authors", "Authors"), ("venue", "Venue"), ("year", "Year"), ("date", "Date"),
        ("decision", "Decision"), ("rating_mean", "Mean rating"), ("citation_count", "Citations"),
        ("url", "URL"), ("pdf_url", "PDF"),
    ):
        value = data[key]
        if value is not None and value != "" and value != []:
            text = ", ".join(value) if key == "authors" else f"{value:,}" if key == "citation_count" else value
            print(f"{label}: {text}")
    ids = " · ".join(f"{kind}:{value}" for kind, value in data["ids"].items() if value)
    if ids:
        print(ids)
    if data["abstract"]:
        print(f"\n{data['abstract']}")
