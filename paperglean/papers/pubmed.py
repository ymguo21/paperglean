"""Search and read PubMed records through NCBI E-utilities."""

import re
from datetime import date, datetime
from xml.etree import ElementTree

import httpx

from .errors import source_errors
from .models import Bucket, SourceRecord
from .rate import api_get, source_client
from .titles import normalize_title

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_YEAR = re.compile(r"\b[0-9]{4}\b")


def _params(api_key: str | None) -> dict:
    return {"tool": "paperglean", **({"api_key": api_key} if api_key else {})}


def _client(api_key: str | None) -> httpx.Client:
    return source_client(timeout=20, follow_redirects=True, ncbi_api_key=api_key)


def _results(client: httpx.Client, api_key: str | None, **params) -> list[str]:
    response = api_get(
        client,
        f"{EUTILS}/esearch.fcgi", params={"db": "pubmed", "retmode": "json", **params, **_params(api_key)},
    )
    return response.json()["esearchresult"]["idlist"]


def _articles(client: httpx.Client, api_key: str | None, ids: list[str]) -> list[ElementTree.Element]:
    if not ids:
        return []
    response = api_get(
        client,
        f"{EUTILS}/efetch.fcgi",
        params={"db": "pubmed", "id": ",".join(ids), "retmode": "xml", **_params(api_key)},
    )
    return ElementTree.fromstring(response.content).findall("PubmedArticle")


def _publication(article: ElementTree.Element, *, seed: bool) -> tuple[date | None, int | None]:
    stamp = article.find("ArticleDate")
    if stamp is not None:
        published = date(int(stamp.findtext("Year")), int(stamp.findtext("Month")), int(stamp.findtext("Day")))
        return published, None
    stamp = article.find("Journal/JournalIssue/PubDate")
    if stamp is None:
        return None, None
    year = stamp.findtext("Year")
    if seed:
        return (date(int(year), 1, 1), None) if year else (None, None)
    if not year:
        match = _YEAR.search(stamp.findtext("MedlineDate") or "")
        return None, int(match[0]) if match else None
    if (month := stamp.findtext("Month")) and (day := stamp.findtext("Day")):
        try:
            month_number = int(month) if month.isdecimal() else datetime.strptime(month[:3], "%b").month
            return date(int(year), month_number, int(day)), None
        except ValueError:
            pass
    return None, int(year)


def _record(item: ElementTree.Element, *, seed: bool = False) -> SourceRecord | None:
    article = item.find("MedlineCitation/Article")
    pmid = item.findtext("MedlineCitation/PMID")
    if article is None or not pmid or (headline := article.find("ArticleTitle")) is None:
        return None
    ids = {node.get("IdType"): node.text for node in item.findall("PubmedData/ArticleIdList/ArticleId")}
    doi = ids.get("doi")
    published, year = _publication(article, seed=seed)
    if seed and published is None:
        return None
    return SourceRecord(
        source="pubmed", source_id=pmid, pmid=pmid, bucket=Bucket.JOURNAL,
        title="".join(headline.itertext()),
        abstract=" ".join("".join(part.itertext()) for part in article.findall("Abstract/AbstractText")),
        authors=tuple(
            name for author in article.findall("AuthorList/Author")
            if (name := author.findtext("CollectiveName") or " ".join(filter(None, (
                author.findtext("ForeName"), author.findtext("LastName"),
            ))))
        ),
        paper_date=published, venue_year=year, doi=doi, venue=article.findtext("Journal/Title"),
        url=f"https://doi.org/{doi}" if doi else f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
    )


def _search(keywords: str, api_key: str | None, *, since: int | None = None, seed: bool = False):
    params = {"term": keywords, "retmax": 8 if seed else 100}
    if not seed:
        params["sort"] = "relevance"
    if since is not None:
        params.update(mindate=f"{since:04}/01/01", maxdate="9999/12/31", datetype="pdat")
    with source_errors("PubMed"), _client(api_key) as client:
        ids = _results(client, api_key, **params)
        records = {
            record.pmid: record for item in _articles(client, api_key, ids)
            if (record := _record(item, seed=seed))
        }
    return [records[identifier] for identifier in ids if identifier in records]


def search(keywords: str, since: int | None, api_key: str | None) -> list[SourceRecord]:
    return _search(keywords, api_key, since=since)


def lookup_title(title: str, api_key: str | None) -> SourceRecord | None:
    query = title.replace('"', " ")
    expected = normalize_title(title)
    return next((
        record for record in _search(f'"{query}"[Title]', api_key, seed=True)
        if normalize_title(record.title) == expected and record.abstract
    ), None)


def lookup_doi(doi: str, api_key: str | None) -> SourceRecord | None:
    return next((
        record for record in _search(f"{doi}[AID]", api_key)
        if record.doi and record.doi.casefold() == doi.casefold()
    ), None)


def lookup(pmid: str, api_key: str | None) -> SourceRecord | None:
    with source_errors("PubMed"), _client(api_key) as client:
        for item in _articles(client, api_key, [pmid]):
            if (record := _record(item)) and record.pmid == pmid:
                return record
    return None

