"""PubMed through NCBI E-utilities: keyword search, and the articles of one journal by entry date.

`esearch` finds PMIDs and `efetch` returns their records as XML. An article's own identifiers are read
from `PubmedData/ArticleIdList` only: `ArticleId` elements inside the reference list belong to the cited
papers. NCBI allows 3 requests a second without an API key (`NCBI_API_KEY`, optional), so the `ncbi`
service in `rate.SERVICES` paces both E-utilities and the PMC ID converter at that rate.
"""

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from xml.etree import ElementTree

import httpx

from .errors import SourceError, source_errors
from .models import Bucket, SourceRecord
from .rate import api_get, source_client

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
KEY = "NCBI_API_KEY"
TOOL = "paperglean"
# Publication types that are not research articles. A journal drops records carrying any of them unless its
# `sources.<id>.dropped_types` option says otherwise. This list is a proposal the owner may still change.
DROPPED_TYPES = (
    "Review", "Systematic Review", "News", "Comment", "Editorial", "Published Erratum", "Letter",
    "Retraction of Publication",
)
SEARCH_CAP = 9_999  # esearch returns at most this many ids for one query, so listings page by date windows
WINDOW_DAYS = 31
FETCH_BATCH = 200
_YEAR = re.compile(r"\b[0-9]{4}\b")
_DOI = re.compile(r"\bdoi:\s*(10\.[0-9]{4,9}/\S+?)\.?(?:\s|$)", re.I)
_ARXIV_DOI = re.compile(r"10\.48550/arxiv\.(.+)", re.I)
_PREPRINT = re.compile(r"^(biorxiv|medrxiv|arxiv|research square|ssrn|preprints)\b", re.I)


@dataclass(frozen=True)
class Article:
    """One PubMed record, with only the article's own identifiers.

    `entered` is the date PubMed listed the record (its Entrez date) and `published` the electronic
    publication date, else the issue date when it has a day. `preprint_doi`, `preprint_arxiv` and
    `preprint_pmid` come from a `CommentsCorrections RefType="UpdateOf"` entry naming a preprint server.
    """

    pmid: str
    title: str
    abstract: str
    authors: tuple[str, ...]
    journal: str | None
    publication_types: tuple[str, ...]
    doi: str | None = None
    pmcid: str | None = None
    published: date | None = None
    issue_year: int | None = None
    entered: date | None = None
    preprint_doi: str | None = None
    preprint_arxiv: str | None = None
    preprint_pmid: str | None = None


def params(key: str | None, **values) -> dict:
    """E-utilities parameters for PubMed, with the tool name and the API key when there is one."""
    return {"db": "pubmed", "tool": TOOL, **({"api_key": key} if key else {}), **values}


def _date(node: ElementTree.Element | None) -> date | None:
    if node is None:
        return None
    try:
        year, month, day = (node.findtext(part) for part in ("Year", "Month", "Day"))
        number = int(month) if month and month.isdecimal() else datetime.strptime((month or "")[:3], "%b").month
        return date(int(year), number, int(day))
    except (TypeError, ValueError):
        return None


def _publication(article: ElementTree.Element) -> tuple[date | None, int | None]:
    """The electronic publication date, else the issue date, else only the issue year."""
    if (published := _date(article.find("ArticleDate"))) is not None:
        return published, published.year
    stamp = article.find("Journal/JournalIssue/PubDate")
    if stamp is None:
        return None, None
    if (published := _date(stamp)) is not None:
        return published, published.year
    year = stamp.findtext("Year")
    if not year:
        match = _YEAR.search(stamp.findtext("MedlineDate") or "")
        return None, int(match[0]) if match else None
    return None, int(year)


def _text(node: ElementTree.Element | None) -> str:
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


def _preprint(citation: ElementTree.Element) -> tuple[str | None, str | None, str | None]:
    """The preprint DOI, arXiv ID and PMID an `UpdateOf` entry names, when it names a preprint server."""
    source = citation.findtext("RefSource") or ""
    if not _PREPRINT.match(source.strip()):
        return None, None, None
    match = _DOI.search(source + " ")
    doi = match[1].rstrip(".") if match else None
    arxiv = _ARXIV_DOI.fullmatch(doi)[1] if doi and _ARXIV_DOI.fullmatch(doi) else None
    return (None if arxiv else doi), arxiv, (citation.findtext("PMID") or None)


def article(item: ElementTree.Element) -> Article | None:
    """One `PubmedArticle` as an `Article`, or None without a PMID or title."""
    citation = item.find("MedlineCitation")
    record = citation.find("Article") if citation is not None else None
    pmid = citation.findtext("PMID") if citation is not None else None
    title = _text(record.find("ArticleTitle")).removesuffix(".") if record is not None else ""
    if record is None or not pmid or not title:
        return None
    ids = {node.get("IdType"): (node.text or "").strip() for node in item.findall("PubmedData/ArticleIdList/ArticleId")}
    published, year = _publication(record)
    entered = next(
        (_date(stamp) for stamp in item.findall("PubmedData/History/PubMedPubDate") if stamp.get("PubStatus") == "entrez"),
        None,
    )
    preprint = next(
        (found for entry in citation.findall("CommentsCorrectionsList/CommentsCorrections")
         if entry.get("RefType") == "UpdateOf" and any(found := _preprint(entry))),
        (None, None, None),
    )
    return Article(
        pmid=pmid.strip(), title=title,
        abstract=" ".join(_text(part) for part in record.findall("Abstract/AbstractText")).strip(),
        authors=tuple(
            name for author in record.findall("AuthorList/Author")
            if (name := author.findtext("CollectiveName") or " ".join(filter(None, (
                author.findtext("ForeName"), author.findtext("LastName"),
            ))))
        ),
        journal=record.findtext("Journal/Title"),
        publication_types=tuple(
            kind.text.strip() for kind in record.findall("PublicationTypeList/PublicationType") if kind.text
        ),
        doi=ids.get("doi") or None, pmcid=ids.get("pmc") or None, published=published, issue_year=year,
        entered=entered, preprint_doi=preprint[0], preprint_arxiv=preprint[1], preprint_pmid=preprint[2],
    )


def articles(content: bytes) -> list[Article]:
    """The articles of an `efetch` reply, in its order."""
    try:
        root = ElementTree.fromstring(content)
    except ElementTree.ParseError:
        raise SourceError("PubMed", "invalid response") from None
    return [found for item in root.findall("PubmedArticle") if (found := article(item))]


def fetch_articles(client: httpx.Client, ids: list[str], key: str | None) -> list[Article]:
    """The records of these PMIDs, fetched in batches."""
    found = []
    for start in range(0, len(ids), FETCH_BATCH):
        batch = ids[start:start + FETCH_BATCH]
        with source_errors("PubMed"):
            response = api_get(client, f"{EUTILS}/efetch.fcgi", params=params(key, id=",".join(batch), retmode="xml"))
        found.extend(articles(response.content))
    return found


def _search(client: httpx.Client, key: str | None, **values) -> dict:
    with source_errors("PubMed"):
        response = api_get(client, f"{EUTILS}/esearch.fcgi", params=params(key, retmode="json", **values))
    try:
        result = response.json()["esearchresult"]
        return {"count": int(result["count"]), "ids": [str(identifier) for identifier in result["idlist"]]}
    except (KeyError, TypeError, ValueError):
        raise SourceError("PubMed", "invalid response") from None


def search(keywords: str, since: int | None, key: str | None, max_results: int = 100) -> list[Article]:
    """The most relevant articles for plain keywords, in PubMed's order."""
    values = {"term": keywords, "retmax": max_results, "sort": "relevance"}
    if since is not None:
        values.update(mindate=f"{since:04}/01/01", maxdate="9999/12/31", datetype="pdat")
    with source_client(timeout=30) as client:
        ids = _search(client, key, **values)["ids"]
        if not ids:
            return []
        records = {found.pmid: found for found in fetch_articles(client, ids, key)}
    return [records[identifier] for identifier in ids if identifier in records]


def _stamp(day: date) -> str:
    return f"{day:%Y/%m/%d}"


def entry_windows(
    client: httpx.Client, term: str, since: date, until: date, key: str | None,
) -> Iterator[list[str]]:
    """PMIDs matching `term` that PubMed entered from `since` to `until`, newest window first.

    Each window spans at most WINDOW_DAYS; a window holding more than esearch can return is halved
    until each half fits.
    """
    pending = []
    end = until
    while end >= since:
        start = max(since, end - timedelta(days=WINDOW_DAYS - 1))
        pending.append((start, end))
        end = start - timedelta(days=1)
    while pending:
        start, end = pending.pop(0)
        found = _search(client, key, term=term, datetype="edat", mindate=_stamp(start), maxdate=_stamp(end),
                        retmax=SEARCH_CAP)
        if found["count"] > SEARCH_CAP and end > start:
            middle = start + (end - start) // 2
            pending[:0] = [(middle + timedelta(days=1), end), (start, middle)]
            continue
        if found["count"] > SEARCH_CAP:
            raise SourceError("PubMed", f"more than {SEARCH_CAP} records entered on {start}")
        yield sorted(found["ids"], key=int, reverse=True)


def journal_term(abbreviation: str, query: str | None = None) -> str:
    """The esearch term for a journal's records, narrowed by a PubMed expression when one is given."""
    term = f'"{abbreviation}"[ta]'
    return f"{term} AND ({query})" if query else term


def journal_articles(
    client: httpx.Client, abbreviation: str, since: date, until: date, key: str | None, query: str | None = None,
) -> Iterator[Article]:
    """The articles of the journal with this PubMed title abbreviation entered from `since` to `until`, newest first.

    `query`, a PubMed search expression, is ANDed to the journal and date query.
    """
    term = journal_term(abbreviation, query)
    for ids in entry_windows(client, term, since, until, key):
        for start in range(0, len(ids), FETCH_BATCH):
            batch = ids[start:start + FETCH_BATCH]
            records = {found.pmid: found for found in fetch_articles(client, batch, key)}
            yield from (records[identifier] for identifier in batch if identifier in records)


def dropped(found: Article, types: Iterable[str]) -> bool:
    """Whether the article carries any of these publication types."""
    wanted = {kind.casefold() for kind in types}
    return any(kind.casefold() in wanted for kind in found.publication_types)


def source_record(found: Article, *, source: str, bucket: str = "journal", **fields) -> SourceRecord:
    """A `SourceRecord` from an article: dated by its publication, linked by DOI when it has one."""
    values = {
        "source": source, "source_id": found.pmid, "bucket": Bucket(bucket), "title": found.title,
        "abstract": found.abstract, "authors": found.authors, "paper_date": found.published,
        "venue_year": None if found.published else found.issue_year,
        "url": f"https://doi.org/{found.doi}" if found.doi else f"https://pubmed.ncbi.nlm.nih.gov/{found.pmid}/",
        "doi": found.doi, "arxiv_id": found.preprint_arxiv, "pmid": found.pmid, "pmcid": found.pmcid,
        "preprint_doi": found.preprint_doi, "venue": found.journal, "raw": {"pmid": found.pmid},
    }
    return SourceRecord(**{**values, **fields})


def lookup(pmid: str, key: str | None) -> SourceRecord | None:
    """The PubMed record of one PMID, for `paper show pmid:...`."""
    with source_client(timeout=30) as client:
        found = fetch_articles(client, [pmid], key)
    return source_record(found[0], source="pubmed") if found else None
