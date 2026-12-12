"""PubMed as a built-in search source, and `pmid:` and `pmcid:` refs, offline."""

import json
from datetime import date
from pathlib import Path

import pytest
import respx

from paperglean.cli import main
from paperglean.papers import pmc, s2
from paperglean.papers.errors import SourceError
from paperglean.paths import shared_paths
from paperglean.testing import run_search

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
NATMETH = (Path(__file__).parent / "fixtures" / "sources" / "pubmed-natmeth.xml").read_bytes()
PUBMED_XML = b"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>123</PMID>
  <Article><ArticleTitle>PubMed <i>paper</i>.</ArticleTitle>
  <Abstract><AbstractText>The complete first section.</AbstractText>
  <AbstractText>Full second section.</AbstractText></Abstract>
  <ArticleDate><Year>2024</Year><Month>03</Month><Day>05</Day></ArticleDate>
  <Journal><Title>Testing Journal</Title></Journal>
  <AuthorList><Author><ForeName>Example</ForeName><LastName>Author</LastName></Author></AuthorList>
  </Article></MedlineCitation><PubmedData><ArticleIdList>
  <ArticleId IdType="doi">10.1234/pmid</ArticleId><ArticleId IdType="pmc">PMC77</ArticleId>
  </ArticleIdList></PubmedData></PubmedArticle>
  <PubmedArticle><MedlineCitation><PMID>456</PMID>
  <Article><ArticleTitle>Issue-dated paper</ArticleTitle>
  <Journal><Title>Other Journal</Title><JournalIssue><PubDate><Year>2023</Year><Month>Jun</Month></PubDate>
  </JournalIssue></Journal>
  <AuthorList><Author><CollectiveName>A Consortium</CollectiveName></Author></AuthorList>
  </Article></MedlineCitation><PubmedData><ArticleIdList/></PubmedData></PubmedArticle></PubmedArticleSet>"""
SEARCH = {"esearchresult": {"count": "3", "idlist": ["456", "123", "789"]}}


def test_pubmed_searches_with_its_optional_key_and_keeps_the_search_order():
    with respx.mock:
        search = respx.get(f"{EUTILS}/esearch.fcgi").respond(json=SEARCH)
        fetch = respx.get(f"{EUTILS}/efetch.fcgi").respond(content=PUBMED_XML)
        run = run_search("pubmed", "signal (test)", since=2024, env={"NCBI_API_KEY": "offline-key"})
        assert dict(search.calls.last.request.url.params) == {
            "db": "pubmed", "tool": "paperglean", "api_key": "offline-key", "term": "signal (test)", "retmax": "100",
            "sort": "relevance", "retmode": "json", "mindate": "2024/01/01", "maxdate": "9999/12/31", "datetype": "pdat",
        }
        assert fetch.calls.last.request.url.params["id"] == "456,123,789"
        anonymous = run_search("pubmed", "signal")
        assert "api_key" not in search.calls.last.request.url.params
        assert "email" not in search.calls.last.request.url.params
    issue, article = run.records
    assert (article.title, article.doi, article.pmid, article.pmcid, article.source, article.source_id) == (
        "PubMed paper", "10.1234/pmid", "123", "PMC77", "pubmed", "123")
    assert article.abstract == "The complete first section. Full second section."
    assert (article.paper_date, article.venue, article.authors, article.url) == (
        date(2024, 3, 5), "Testing Journal", ("Example Author",), "https://doi.org/10.1234/pmid")
    assert (issue.paper_date, issue.venue_year, issue.doi, issue.authors, issue.url) == (
        None, 2023, None, ("A Consortium",), "https://pubmed.ncbi.nlm.nih.gov/456/")
    assert len(anonymous.records) == 2
    with respx.mock:
        respx.get(f"{EUTILS}/esearch.fcgi").respond(429)
        with pytest.raises(SourceError, match="^PubMed: HTTP 429$"):
            run_search("pubmed", "x")
        respx.get(f"{EUTILS}/esearch.fcgi").respond(json={"unexpected": True})
        with pytest.raises(SourceError, match="^PubMed: invalid response$"):
            run_search("pubmed", "x")


def test_pubmed_is_offered_by_default_and_its_ids_are_refs(capsys):
    shared_paths().env_file.write_text("NCBI_API_KEY=offline-key\n")
    with respx.mock:
        respx.get(f"{EUTILS}/esearch.fcgi").respond(json=SEARCH)
        respx.get(f"{EUTILS}/efetch.fcgi").respond(content=PUBMED_XML)
        respx.post(f"{s2.GRAPH}/paper/batch").respond(json=[{"paperId": "abc", "citationCount": 4}, None])
        assert main(["paper", "search", "pubmed", "signal", "--json"]) == 0
        records = json.loads(capsys.readouterr().out)["results"]
    assert records[1]["ids"] | {"s2": None} == {
        "arxiv": None, "doi": "10.1234/pmid", "openreview": None, "s2": None, "openalex": None,
        "pmid": "123", "pmcid": "PMC77",
    }
    with respx.mock:
        efetch = respx.get(f"{EUTILS}/efetch.fcgi").respond(content=NATMETH)
        converter = respx.get(pmc.IDCONV).respond(json={"records": [
            {"doi": "10.1038/s41592-026-03065-2", "pmcid": "PMC13167472", "pmid": 42032066},
        ]})
        respx.post(f"{s2.GRAPH}/paper/batch").respond(json=[None])
        assert main(["paper", "show", "pmcid:PMC13167472", "--json"]) == 0
        shown = json.loads(capsys.readouterr().out)
    assert converter.calls.last.request.url.params["ids"] == "PMC13167472"
    assert efetch.calls.last.request.url.params["id"] == "42032066"
    assert efetch.calls.last.request.url.params["api_key"] == "offline-key"
    assert shown["ids"]["pmid"] == "42032066" and shown["ids"]["pmcid"] == "PMC13167472"
    assert shown["title"].startswith("PinkyCaMP")
