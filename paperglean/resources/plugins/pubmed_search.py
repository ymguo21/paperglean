"""Optional PaperGlean search source plugin: PubMed (biomedicine) through NCBI E-utilities.

PubMed is not built in. To search it, copy this file into `<PAPERGLEAN_HOME>/shared/plugins/` (by
default `user/shared/plugins/`) and list `pubmed` in `search.sources` in your `settings.yaml`:

    search:
      sources: [s2, arxiv, openreview, openalex, pubmed]

    paperglean paper search pubmed "malaria vaccine" --since 2024

For paper-server, copy it into the server's `plugins/` directory, change the import below to
`from paper_server.search_sources import SearchContext, SourceError, SourceRecord, search_source`
and add `pubmed` to `PAPER_SEARCH_SOURCES` in `.env`.

An NCBI API key is optional. To use one, add it to `user/shared/.env` yourself (never paste it into
a chat); requests then carry it and NCBI allows more of them:

    NCBI_API_KEY=...

Results carry their DOI, so `paperglean paper show` and `paper fetch` work on them through `doi:`;
a PubMed record without a DOI links to its PubMed page only.
"""

import re
from datetime import date, datetime
from xml.etree import ElementTree

from paperglean.plugin import SearchContext, SourceError, SourceRecord, search_source

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
KEY = "NCBI_API_KEY"
_YEAR = re.compile(r"\b[0-9]{4}\b")


def _params(ctx: SearchContext) -> dict:
    return {"db": "pubmed", "tool": "paperglean", **({"api_key": key} if (key := ctx.env.get(KEY)) else {})}


def _publication(article: ElementTree.Element) -> tuple[date | None, int | None]:
    """The electronic publication date, else the issue date, else only the issue year."""
    stamp = article.find("ArticleDate")
    if stamp is not None:
        return date(int(stamp.findtext("Year")), int(stamp.findtext("Month")), int(stamp.findtext("Day"))), None
    stamp = article.find("Journal/JournalIssue/PubDate")
    if stamp is None:
        return None, None
    year = stamp.findtext("Year")
    if not year:
        match = _YEAR.search(stamp.findtext("MedlineDate") or "")
        return None, int(match[0]) if match else None
    if (month := stamp.findtext("Month")) and (day := stamp.findtext("Day")):
        try:
            number = int(month) if month.isdecimal() else datetime.strptime(month[:3], "%b").month
            return date(int(year), number, int(day)), None
        except ValueError:
            pass
    return None, int(year)


def _record(ctx: SearchContext, item: ElementTree.Element) -> SourceRecord | None:
    article = item.find("MedlineCitation/Article")
    pmid = item.findtext("MedlineCitation/PMID")
    if article is None or not pmid or (headline := article.find("ArticleTitle")) is None:
        return None
    ids = {node.get("IdType"): node.text for node in item.findall("PubmedData/ArticleIdList/ArticleId")}
    doi = ids.get("doi")
    published, year = _publication(article)
    return ctx.record(
        title="".join(headline.itertext()),
        url=f"https://doi.org/{doi}" if doi else f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        source_id=pmid, doi=doi, venue=article.findtext("Journal/Title"), paper_date=published, venue_year=year,
        abstract=" ".join("".join(part.itertext()) for part in article.findall("Abstract/AbstractText")),
        authors=[
            name for author in article.findall("AuthorList/Author")
            if (name := author.findtext("CollectiveName") or " ".join(filter(None, (
                author.findtext("ForeName"), author.findtext("LastName"),
            ))))
        ],
        raw={"pmid": pmid},
    )


@search_source("pubmed", description="PubMed (biomedicine)", hosts={"eutils.ncbi.nlm.nih.gov": 0.5}, env=(KEY,))
def pubmed(ctx: SearchContext) -> list[SourceRecord]:
    params = {**_params(ctx), "term": ctx.keywords, "retmax": ctx.max_results, "sort": "relevance",
              "retmode": "json"}
    if ctx.since is not None:
        params.update(mindate=f"{ctx.since:04}/01/01", maxdate="9999/12/31", datetype="pdat")
    try:
        found = ctx.client.get(f"{EUTILS}/esearch.fcgi", params=params).raise_for_status().json()
        ids = found["esearchresult"]["idlist"]
        if not ids:
            return []
        response = ctx.client.get(f"{EUTILS}/efetch.fcgi", params={
            **_params(ctx), "id": ",".join(ids), "retmode": "xml",
        }).raise_for_status()
        records = {
            record.source_id: record for item in ElementTree.fromstring(response.content).findall("PubmedArticle")
            if (record := _record(ctx, item))
        }
    except (KeyError, TypeError, ValueError, ElementTree.ParseError):
        raise SourceError("PubMed", "invalid response") from None
    return [records[identifier] for identifier in ids if identifier in records]
