"""Search and read PubMed records and locate PMC open-access downloads."""

import re
from datetime import date, datetime
from urllib.parse import urlsplit, urlunsplit
from xml.etree import ElementTree

import httpx

from paperglean.models import Bucket, SourceRecord
from paperglean.papers.errors import SourceError, source_errors
from paperglean.papers.rate import USER_AGENT, ncbi_request_hooks
from paperglean.store.db import normalize_title

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
ID_CONVERTER = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
OA_SERVICE = "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi"
OA_BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com"
_YEAR = re.compile(r"\b[0-9]{4}\b")
_PMC_ID = re.compile(r"PMC[0-9]+")
_S3_NAMESPACE = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def _params(api_key: str | None) -> dict:
    return {"tool": "paperglean", **({"api_key": api_key} if api_key else {})}


def _client(api_key: str | None) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": USER_AGENT}, timeout=20, follow_redirects=True,
        event_hooks=ncbi_request_hooks(api_key),
    )


def _results(client: httpx.Client, api_key: str | None, **params) -> list[str]:
    response = client.get(
        f"{EUTILS}/esearch.fcgi", params={"db": "pubmed", "retmode": "json", **params, **_params(api_key)},
    )
    response.raise_for_status()
    return response.json()["esearchresult"]["idlist"]


def _articles(client: httpx.Client, api_key: str | None, ids: list[str]) -> list[ElementTree.Element]:
    if not ids:
        return []
    response = client.get(
        f"{EUTILS}/efetch.fcgi",
        params={"db": "pubmed", "id": ",".join(ids), "retmode": "xml", **_params(api_key)},
    )
    response.raise_for_status()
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
        raw={"pmcid": ids.get("pmc")},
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


def pmcid(record: SourceRecord, api_key: str | None) -> str | None:
    identifier = str(record.raw.get("pmcid") or "").upper()
    if identifier.isdecimal():
        identifier = f"PMC{identifier}"
    if identifier and _PMC_ID.fullmatch(identifier):
        return identifier
    value = record.pmid or record.doi
    if not value:
        return None
    with source_errors("PMC ID converter"), _client(api_key) as client:
        response = client.get(ID_CONVERTER, params={
            "ids": value, "idtype": "pmid" if record.pmid else "doi", "format": "json", **_params(api_key),
        })
        response.raise_for_status()
        for item in response.json().get("records", []):
            if (identifier := item.get("pmcid")) and _PMC_ID.fullmatch(identifier):
                return identifier
    return None


def oa_links(identifier: str, api_key: str | None) -> dict[str, str]:
    with source_errors("PMC OA"), _client(api_key) as client:
        response = client.get(OA_SERVICE, params={"id": identifier, **_params(api_key)})
        response.raise_for_status()
        root = ElementTree.fromstring(response.content)
        if (error := root.find("error")) is not None:
            code = error.get("code")
            raise SourceError("PMC OA", f"no package for {identifier}" if code == "idIsNotOpenAccess"
                              else "service did not return a package")
        links = {}
        for link in root.findall(".//record/link"):
            kind, url = link.get("format"), link.get("href", "")
            parsed = urlsplit(url)
            if kind in {"pdf", "tgz"} and parsed.hostname == "ftp.ncbi.nlm.nih.gov":
                links.setdefault(kind, urlunsplit(("https", parsed.netloc, parsed.path, "", "")))
        return links


def oa_bucket_pdf(identifier: str, api_key: str | None) -> str | None:
    with source_errors("PMC OA bucket"), _client(api_key) as client:
        response = client.get(OA_BUCKET, params={
            "list-type": 2, "prefix": f"{identifier}.", "delimiter": "/",
        })
        response.raise_for_status()
        listing = ElementTree.fromstring(response.content)
        versions = []
        for entry in listing.findall(f"{_S3_NAMESPACE}CommonPrefixes/{_S3_NAMESPACE}Prefix"):
            if match := re.fullmatch(rf"{identifier}\.([0-9]+)/", entry.text or ""):
                versions.append(int(match[1]))
        if not versions:
            return None
        version = f"{identifier}.{max(versions)}"
        response = client.get(f"{OA_BUCKET}/{version}/{version}.json")
        response.raise_for_status()
        data = response.json()
        prefix = "s3://pmc-oa-opendata/"
        pdf_url = data.get("pdf_url")
        if data.get("is_pmc_openaccess") and pdf_url and pdf_url.startswith(prefix):
            return f"{OA_BUCKET}/{pdf_url.removeprefix(prefix).partition('?')[0]}"
    return None
