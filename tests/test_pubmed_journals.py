"""Biology journals listed through PubMed (`pubmed_journal`), run offline on recorded E-utilities replies."""

from datetime import date
from pathlib import Path

import httpx
import pytest

from paperglean.papers import pubmed
from paperglean.plugin import pubmed_journal, register
from paperglean.sources import registry
from paperglean.sources.builtin import NATCOMM_QUERY
from paperglean.testing import plugin_scope, run_venue


FIXTURES = Path(__file__).parent / "fixtures"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
XML = (FIXTURES / "sources" / "pubmed-natmeth.xml").read_bytes()
# Nature Methods, April 2026: a research article with a PMC ID that updates a bioRxiv preprint, a review, an
# article whose reference list (not the article) carries a PMC ID, and an article without an abstract.
IDS = ["42032066", "42014877", "42050111", "42045468"]


def _search(ids=IDS, count=None):
    return {"esearchresult": {"count": str(len(ids) if count is None else count), "idlist": ids}}


def test_a_pubmed_journal_lists_research_articles_with_their_own_identifiers():
    run = run_venue("natmeth", since=date(2026, 4, 1), today=date(2026, 4, 30), http={
        f"{EUTILS}/esearch.fcgi": _search(), f"{EUTILS}/efetch.fcgi": XML,
    })
    assert [record.pmid for record in run.records] == ["42050111", "42032066"]  # newest PMID first
    assert run.stats == {"skipped_no_abstract": 1, "skipped_article_type": 1}
    newer, updated = run.records
    assert newer.pmcid is None  # PMC18018 belongs to a cited paper
    assert (updated.title, updated.doi, updated.pmcid, updated.preprint_doi, updated.venue) == (
        "PinkyCaMP: an mScarlet-based calcium sensor with enhanced brightness, photostability and multiplexing "
        "capabilities", "10.1038/s41592-026-03065-2", "PMC13167472", "10.1101/2024.12.16.628673",
        "Nature Methods",
    )
    assert (updated.paper_date, updated.source, updated.source_id, updated.url, updated.pdf_url) == (
        date(2026, 4, 24), "natmeth", "42032066", "https://doi.org/10.1038/s41592-026-03065-2",
        "https://www.nature.com/articles/s41592-026-03065-2.pdf",
    )
    assert updated.raw["published"] == "2026-04-24" and updated.raw["publication_types"] == ["Journal Article"]
    assert updated.abstract.startswith("Genetically encoded calcium (Ca2+) indicators")
    search = run.requests[0]
    assert dict(search.url.params) == {
        "db": "pubmed", "tool": "paperglean", "retmode": "json", "term": '"Nat Methods"[ta]', "datetype": "edat",
        "mindate": "2026/04/01", "maxdate": "2026/04/30", "retmax": "9999",
    }
    assert run.requests[1].url.params["id"] == "42050111,42045468,42032066,42014877"


def test_dropped_types_and_the_api_key_come_from_options_and_env():
    run = run_venue("natmeth", since=date(2026, 4, 1), today=date(2026, 4, 30), options={"dropped_types": []},
                    env={"NCBI_API_KEY": "offline-key"}, http={
                        f"{EUTILS}/esearch.fcgi": _search(), f"{EUTILS}/efetch.fcgi": XML,
                    })
    assert [record.pmid for record in run.records] == ["42050111", "42032066", "42014877"]
    assert all(request.url.params["api_key"] == "offline-key" for request in run.requests)
    for options, message in (
        ({"dropped_types": "Review"}, "dropped_types must be a list"),
        ({"query": 3}, "query must be a PubMed search expression"),
        ({"journal": "x"}, "unknown options journal"),
    ):
        with pytest.raises(ValueError, match=message):
            registry.get("natmeth").validate_options(options)


def test_nature_communications_lists_only_records_matching_its_query():
    natcomm = registry.get("natcomm")
    assert natcomm.validate_options(None)["query"] == NATCOMM_QUERY
    assert registry.get("natmeth").validate_options(None)["query"] is None
    http = {f"{EUTILS}/esearch.fcgi": _search(), f"{EUTILS}/efetch.fcgi": XML}
    run = run_venue("natcomm", since=date(2026, 4, 1), today=date(2026, 4, 30), http=http)
    assert run.requests[0].url.params["term"] == f'"Nat Commun"[ta] AND ({NATCOMM_QUERY})'
    assert {record.venue for record in run.records} == {"Nature Communications"}
    custom = run_venue("natcomm", since=date(2026, 4, 1), today=date(2026, 4, 30), http=http,
                       options={"query": 'protein[tiab]  OR  "single cell"[tiab]'})
    assert custom.requests[0].url.params["term"] == '"Nat Commun"[ta] AND (protein[tiab] OR "single cell"[tiab])'
    everything = run_venue("natcomm", since=date(2026, 4, 1), today=date(2026, 4, 30), http=http,
                           options={"query": ""})
    assert everything.requests[0].url.params["term"] == '"Nat Commun"[ta]'


def test_windows_cover_the_range_newest_first_and_split_when_over_the_cap():
    asked = []

    def search(request: httpx.Request):
        window = (request.url.params["mindate"], request.url.params["maxdate"])
        asked.append(window)
        return httpx.Response(200, json=_search([], count=12_000 if window == ("2026/01/01", "2026/01/31") else 0))

    run_venue("natmeth", since=date(2026, 1, 1), today=date(2026, 3, 3), http={f"{EUTILS}/esearch.fcgi": search})
    assert asked == [
        ("2026/02/01", "2026/03/03"), ("2026/01/01", "2026/01/31"),
        ("2026/01/17", "2026/01/31"), ("2026/01/01", "2026/01/16"),
    ]


def test_pubmed_journal_factory_validates_and_registers_like_other_families():
    for kwargs, message in (
        ({"abbreviation": ""}, "abbreviation must be"),
        ({"abbreviation": 'Nat "Methods'}, "abbreviation must be"),
        ({"abbreviation": "Mol Syst Biol", "pdf_url": "http://x.example/{doi}"}, "https URL"),
        ({"abbreviation": "Mol Syst Biol", "pdf_url": "https://x.example/{pii}"}, "may only use"),
        ({"abbreviation": "Mol Syst Biol", "query": " "}, "nonempty PubMed search expression"),
    ):
        with pytest.raises(ValueError, match=message):
            pubmed_journal("msb", "Molecular Systems Biology", **kwargs)
    with plugin_scope():
        spec = register(pubmed_journal("msb", "Molecular Systems Biology", "Mol Syst Biol",
                                       pdf_url="https://msb.example/pdf/{doi}"))
        assert spec.env == ("NCBI_API_KEY",) and dict(spec.hosts) == {"msb.example": 1.0}
        run = run_venue("msb", since=date(2026, 4, 1), today=date(2026, 4, 30), http={
            f"{EUTILS}/esearch.fcgi": _search(), f"{EUTILS}/efetch.fcgi": XML,
        })
        assert run.records[0].pdf_url == "https://msb.example/pdf/10.1038/s41592-026-03078-x"


def test_preprint_links_name_a_preprint_server_only():
    def article(source: str) -> pubmed.Article:
        xml = f"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>1</PMID>
          <Article><ArticleTitle>A title.</ArticleTitle></Article>
          <CommentsCorrectionsList><CommentsCorrections RefType="UpdateOf"><RefSource>{source}</RefSource>
          <PMID>9</PMID></CommentsCorrections></CommentsCorrectionsList></MedlineCitation>
          <PubmedData/></PubmedArticle></PubmedArticleSet>""".encode()
        return pubmed.articles(xml)[0]

    biorxiv = article("bioRxiv. 2025 Jan 11:2024.12.16.628673. doi: 10.1101/2024.12.16.628673.")
    assert (biorxiv.title, biorxiv.preprint_doi, biorxiv.preprint_arxiv, biorxiv.preprint_pmid) == (
        "A title", "10.1101/2024.12.16.628673", None, "9")
    arxiv = article("ArXiv. 2024 Mar 1:arXiv:2403.00001v1. doi: 10.48550/arXiv.2403.00001.")
    assert (arxiv.preprint_doi, arxiv.preprint_arxiv) == (None, "2403.00001")
    journal = article("Nat Methods. 2024 Jan;21(1):1-2. doi: 10.1038/s41592-023-00001-1.")
    assert (journal.preprint_doi, journal.preprint_pmid) == (None, None)
