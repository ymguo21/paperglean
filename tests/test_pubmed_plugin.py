"""The optional PubMed search source plugin, run offline."""

import json
import shutil
from datetime import date

import pytest
import respx

from paperglean.cli import main
from paperglean.papers import plugins, rate, s2
from paperglean.papers.errors import SourceError
from paperglean.paths import RESOURCES, shared_paths, user_paths
from paperglean.testing import MockHTTP, plugin_scope, run_search

PLUGIN = RESOURCES / "plugins" / "pubmed_search.py"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PUBMED_XML = b"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>123</PMID>
  <Article><ArticleTitle>PubMed <i>paper</i></ArticleTitle>
  <Abstract><AbstractText>The complete first section.</AbstractText>
  <AbstractText>Full second section.</AbstractText></Abstract>
  <ArticleDate><Year>2024</Year><Month>03</Month><Day>05</Day></ArticleDate>
  <Journal><Title>Testing Journal</Title></Journal>
  <AuthorList><Author><ForeName>Example</ForeName><LastName>Author</LastName></Author></AuthorList>
  </Article></MedlineCitation><PubmedData><ArticleIdList>
  <ArticleId IdType="doi">10.1234/pmid</ArticleId>
  </ArticleIdList></PubmedData></PubmedArticle>
  <PubmedArticle><MedlineCitation><PMID>456</PMID>
  <Article><ArticleTitle>Issue-dated paper</ArticleTitle>
  <Journal><Title>Other Journal</Title><JournalIssue><PubDate><Year>2023</Year><Month>Jun</Month></PubDate>
  </JournalIssue></Journal>
  <AuthorList><Author><CollectiveName>A Consortium</CollectiveName></Author></AuthorList>
  </Article></MedlineCitation><PubmedData><ArticleIdList/></PubmedData></PubmedArticle></PubmedArticleSet>"""
SEARCH = {"esearchresult": {"idlist": ["456", "123", "789"]}}


def test_pubmed_plugin_searches_with_its_optional_key_and_keeps_the_search_order():
    with plugin_scope() as scope:
        scope.load(PLUGIN)
        assert plugins.registration("search source", "pubmed").env == ("NCBI_API_KEY",)
        assert rate.SERVICES["search_pubmed"] == ({"eutils.ncbi.nlm.nih.gov"}, 0.5)
        http = MockHTTP({f"{EUTILS}/esearch.fcgi": SEARCH, f"{EUTILS}/efetch.fcgi": PUBMED_XML})
        run = run_search("pubmed", "signal (test)", http=http, since=2024, env={"NCBI_API_KEY": "fake-key"})
        anonymous = run_search("pubmed", "signal", http={f"{EUTILS}/esearch.fcgi": SEARCH,
                                                          f"{EUTILS}/efetch.fcgi": PUBMED_XML})
        empty = run_search("pubmed", "nothing", http={f"{EUTILS}/esearch.fcgi": {"esearchresult": {"idlist": []}}})
        with pytest.raises(SourceError, match="^pubmed: HTTP 429$"):
            run_search("pubmed", "x", http={f"{EUTILS}/esearch.fcgi": 429})
        with pytest.raises(SourceError, match="^PubMed: invalid response$"):
            run_search("pubmed", "x", http={f"{EUTILS}/esearch.fcgi": {"unexpected": True}})
    issue, article = run.records
    assert (article.title, article.doi, article.source, article.source_id, article.raw) == (
        "PubMed paper", "10.1234/pmid", "pubmed", "123", {"pmid": "123"})
    assert article.abstract == "The complete first section. Full second section."
    assert (article.paper_date, article.venue, article.authors, article.url) == (
        date(2024, 3, 5), "Testing Journal", ("Example Author",), "https://doi.org/10.1234/pmid")
    assert (issue.paper_date, issue.venue_year, issue.doi, issue.authors, issue.url) == (
        None, 2023, None, ("A Consortium",), "https://pubmed.ncbi.nlm.nih.gov/456/")
    search, fetch = run.requests
    assert dict(search.url.params) == {
        "db": "pubmed", "tool": "paperglean", "api_key": "fake-key", "term": "signal (test)", "retmax": "100",
        "sort": "relevance", "retmode": "json", "mindate": "2024/01/01", "maxdate": "9999/12/31", "datetype": "pdat",
    }
    assert fetch.url.params["id"] == "456,123,789" and fetch.url.params["api_key"] == "fake-key"
    assert all("email" not in request.url.params for request in run.requests)
    assert all("api_key" not in request.url.params for request in anonymous.requests)
    assert "mindate" not in anonymous.requests[0].url.params
    assert empty.records == [] and len(empty.requests) == 1


def test_pubmed_plugin_works_once_copied_and_listed_in_search_sources(capsys):
    directory = shared_paths().plugins
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy(PLUGIN, directory / "pubmed_search.py")
    assert main(["paper", "search", "pubmed", "signal"]) == 1
    assert "Search source pubmed is not enabled; add it to search.sources" in capsys.readouterr().err
    user_paths().user_settings.write_text("search:\n  sources: [s2, pubmed]\n")
    shared_paths().env_file.write_text("NCBI_API_KEY=fake-key\n")
    with respx.mock:
        respx.get(f"{EUTILS}/esearch.fcgi").respond(json=SEARCH)
        respx.get(f"{EUTILS}/efetch.fcgi").respond(content=PUBMED_XML)
        batch = respx.post(f"{s2.GRAPH}/paper/batch").respond(json=[{"paperId": "abc", "citationCount": 4}])
        assert main(["paper", "search", "pubmed", "signal", "--since", "2024", "--json"]) == 0
        record, = json.loads(capsys.readouterr().out)["results"]
    assert (record["title"], record["ids"]["doi"], record["citation_count"]) == ("PubMed paper", "10.1234/pmid", 4)
    assert json.loads(batch.calls.last.request.content) == {"ids": ["DOI:10.1234/pmid"]}
