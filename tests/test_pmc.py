"""PubMed Central full text: JATS conversion, the `pmc` fetcher, routes, and the not-yet-available rule."""

import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import httpx
import pytest
import respx

from paperglean.config import load_settings
from paperglean.extract.sections import extract_paper, not_yet_available
from paperglean.models import Bucket, ExtractionMethod, SourceRecord, Status
from paperglean.papers import pmc
from paperglean.papers.config import PaperSettings
from paperglean.papers.download import ExtractionError
from paperglean.papers.fulltext import fetch, http_client
from paperglean.papers.jats import jats_markdown
from paperglean.papers.sections import outline
from paperglean.sources import registry
from paperglean.sources.registry import VenueSpec
from paperglean.store.db import Database
from paperglean.testing import MockHTTP, run_fetcher
from fixtures.extract.make_pdf import make_pdf

JATS = Path(__file__).parent / "fixtures" / "jats"
NATURE = (JATS / "nature-style.xml").read_bytes()
NOTICE = (JATS / "availability-notice.xml").read_bytes()
LISTING = b"""<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
<Contents><Key>PMC100001.1/PMC100001.1.xml</Key></Contents><Contents><Key>PMC100001.2/fig1.jpg</Key></Contents>
<Contents><Key>PMC100001.2/PMC100001.2.pdf</Key></Contents><Contents><Key>PMC100001.2/PMC100001.2.xml</Key></Contents>
<Contents><Key>PMC1000010.1/PMC1000010.1.xml</Key></Contents></ListBucketResult>"""
EMPTY_LISTING = b"""<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><KeyCount>0</KeyCount></ListBucketResult>"""
S3 = pmc.OPEN_DATA


def _record(**changes) -> SourceRecord:
    base = SourceRecord(source="natmeth", source_id="1", bucket=Bucket.JOURNAL, title="A synthetic sequence model",
                        abstract="", authors=(), paper_date=date(2026, 4, 1), url="https://doi.org/10.1038/x",
                        doi="10.1038/s00000-026-00001-x")
    return replace(base, **changes)


def test_jats_becomes_markdown_the_outline_reads():
    converted = jats_markdown(NATURE)
    assert converted.title == "A synthetic sequence model for *test* genomes" and not converted.preprint
    text = converted.markdown
    assert "## Abstract\n\nWe describe a model" in text and "Not the abstract" not in text
    assert "## 1 Introduction\n\nSequence models learn from DNA[1,2]. Earlier work used 10^6 parameters and H_2O" in text
    assert r"$\mathcal{L}=\sum_i \ell_i$" in text and "$$y = f(x)$$" in text
    assert "Fig. 1: Model overview. **a**, The architecture." in text
    assert "| Ours | 0.91 |" in text and "- No attention: 0.87." in text
    assert "1. Author, A. A first model. J. Test 1, 1 (2020)." in text
    sections = outline(text, title="A synthetic sequence model for test genomes").sections
    assert [(section.id, section.kind) for section in sections] == [
        ("front", "front"), ("1", "main"), ("2", "main"), ("2.1", "main"), ("2.2", "main"), ("3", "main"),
        ("4", "main"), ("4.1", "main"), ("data-availability", "back"), ("acknowledgements", "back"),
        ("references", "references"),
    ]


def test_an_availability_notice_or_a_missing_body_is_not_full_text():
    with pytest.raises(ExtractionError, match="no full text"):
        jats_markdown(NOTICE)
    with pytest.raises(ExtractionError, match="no full text"):
        jats_markdown(b"<article><front/></article>")
    with pytest.raises(ExtractionError, match="could not parse"):
        jats_markdown(b"<article>")
    preprint = NATURE.replace(b'article-type="research-article"', b'article-type="preprint"')
    assert jats_markdown(preprint).preprint


def test_pmc_reads_the_newest_open_copy_and_its_pdf_only_for_figures():
    pdf = make_pdf()
    responses = {
        pmc.IDCONV: {"records": [{"doi": "10.1038/s00000-026-00001-x", "pmcid": "PMC100001", "pmid": 1}]},
        f"{S3}/": LISTING,
        f"{S3}/PMC100001.2/PMC100001.2.xml": NATURE,
        f"{S3}/PMC100001.2/PMC100001.2.pdf": httpx.Response(200, content=pdf, headers={"content-type": "application/pdf"}),
    }
    run = run_fetcher("pmc", _record(), http=MockHTTP(responses), route="ai4bio")
    assert run.result.markdown.startswith("# A synthetic sequence model") and run.result.pdf == pdf
    assert (run.result.version, run.result.jats) == ("published", True)
    converter, listing = run.requests[:2]
    assert converter.url.params["ids"] == "10.1038/s00000-026-00001-x" and converter.url.params["tool"] == "paperglean"
    assert listing.url.params["prefix"] == "PMC100001."
    text_only = run_fetcher("pmc", _record(pmcid="PMC100001"), http=MockHTTP(responses), route="ai4bio", figures=False)
    assert text_only.result.pdf == b"" and [request.url.path for request in text_only.requests] == [
        "/", "/PMC100001.2/PMC100001.2.xml"]  # a known PMC ID needs no conversion


def test_pmc_falls_back_to_efetch_and_says_why_it_has_nothing():
    efetch = MockHTTP({
        f"{S3}/": EMPTY_LISTING,
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi": NOTICE,
    })
    with pytest.raises(ExtractionError, match="no full text"):
        run_fetcher("pmc", _record(pmcid="pmc13742462"), http=efetch, env={"NCBI_API_KEY": "k"})
    fetched = efetch.requests[-1].url.params
    assert (fetched["db"], fetched["id"], fetched["api_key"]) == ("pmc", "13742462", "k")
    missing = MockHTTP({pmc.IDCONV: {"records": [{"doi": "10.1/x", "status": "error",
                                                  "errmsg": "Identifier not found in PMC"}]}})
    with pytest.raises(ExtractionError, match="^not in PMC$"):
        run_fetcher("pmc", _record(doi="10.1/x"), http=missing)
    nothing = MockHTTP({})
    with pytest.raises(ExtractionError, match="no PMC ID, DOI or PMID"):
        run_fetcher("pmc", _record(doi=None), http=nothing)
    assert nothing.requests == []
    outage = MockHTTP({pmc.IDCONV: 503})
    with pytest.raises(ExtractionError) as failure:
        run_fetcher("pmc", _record(), http=outage)
    assert type(failure.value).__name__ == "TransientPDFError"


def test_fetch_records_the_route_and_the_text_version_and_names_the_other_route(tmp_path):
    settings = PaperSettings(fetch_routes={"ml": ("venue_pdf",), "ai4bio": ("pmc",)})
    with respx.mock:
        respx.get(pmc.IDCONV).respond(json={"records": [{"pmcid": "PMC100001"}]})
        respx.get(f"{S3}/").respond(content=LISTING)
        respx.get(f"{S3}/PMC100001.2/PMC100001.2.xml").respond(content=NATURE)
        respx.get(f"{S3}/PMC100001.2/PMC100001.2.pdf").respond(404)
        fetch(_record(), {"title": "A synthetic sequence model"}, settings, tmp_path, route="ai4bio")
        meta = json.loads((tmp_path / "meta.json").read_text())
        assert (meta["route"], meta["text_source"], meta["text_version"], meta["figure_source"]) == (
            "ai4bio", "pmc", "published", None)
        with pytest.raises(ExtractionError) as failure:
            fetch(_record(), {}, settings, tmp_path / "ml", route="ml")
    assert str(failure.value) == (
        "No full text found on the ml route. venue_pdf: no venue PDF URL. The ai4bio route is for journal articles "
        "with a DOI, PubMed or PMC records, and bioRxiv; try --route ai4bio if the paper is one of those.")
    with pytest.raises(ValueError, match="Unknown full-text route 'bio': use ml for arXiv"):
        fetch(_record(), {}, settings, tmp_path, route="bio")


def test_every_venue_names_a_route():
    assert {spec.id: spec.route for spec in registry.venues()} == {
        "arxiv": "ml", "biorxiv": "ai4bio", "iclr": "ml", "icml": "ml", "neurips": "ml", "colt": "ml", "jmlr": "ml",
        "natmi": "ai4bio", "natmeth": "ai4bio", "natbiotech": "ai4bio", "natgenet": "ai4bio", "genomebiol": "ai4bio",
        "cellsyst": "ai4bio", "natcomm": "ai4bio",
    }
    with pytest.raises(ValueError, match="needs route='ml' or route='ai4bio'"):
        registry.register(VenueSpec(id="noroute", name="No Route", bucket=Bucket.JOURNAL, fetch=lambda ctx: iter(())))
    assert registry.route_for(Bucket.JOURNAL, "Genome Biology") == "ai4bio"
    assert registry.route_for(Bucket.FEED, None) == "ml"
    assert registry.route_for(Bucket.JOURNAL, "A venue no plugin registers") == "ml"


def test_not_yet_available_holds_only_for_recent_ai4bio_papers():
    today = date(2026, 12, 12)
    assert not_yet_available("ai4bio", today - timedelta(days=55), today, 56)
    assert not not_yet_available("ai4bio", today - timedelta(days=56), today, 56)
    assert not not_yet_available("ml", today - timedelta(days=1), today, 56)
    assert not not_yet_available("ai4bio", today, None, 56)


@pytest.mark.parametrize(("age", "venue", "status"), [
    (10, "Nature Methods", Status.EMBEDDED), (60, "Nature Methods", Status.EXTRACT_FAILED),
    (10, "JMLR", Status.EXTRACT_FAILED),
])
def test_screening_waits_for_a_recent_journal_article_to_reach_pmc(age, venue, status):
    today = date(2026, 12, 12)
    settings = load_settings()
    settings = replace(settings, fulltext=replace(settings.fulltext, routes={"ml": ("pmc",), "ai4bio": ("pmc",)}))
    with respx.mock, Database(":memory:") as db, http_client(settings) as client:
        respx.get(pmc.IDCONV).respond(json={"records": [{"doi": "10.1/x", "status": "error"}]})
        paper_id = db.upsert_paper(_record(doi="10.1/x", venue=venue, paper_date=today - timedelta(days=age)))
        db.set_status(paper_id, Status.EMBEDDED)
        assert extract_paper(db, client, settings, paper_id, today=today) is None
        assert db.get_paper(paper_id).status == status


def test_screening_reads_pmc_text_as_an_xml_extraction():
    settings = load_settings()
    with respx.mock, Database(":memory:") as db, http_client(settings) as client:
        respx.get(f"{S3}/").respond(content=LISTING)
        respx.get(f"{S3}/PMC100001.2/PMC100001.2.xml").respond(content=NATURE)
        paper_id = db.upsert_paper(_record(pmcid="PMC100001", venue="Nature Methods",
                                           title="A synthetic sequence model for test genomes",
                                           abstract="We describe a model that reads synthetic genomes."))
        db.set_status(paper_id, Status.EMBEDDED)
        extraction = extract_paper(db, client, settings, paper_id, today=date(2026, 12, 12))
    assert extraction.method == ExtractionMethod.XML
    assert extraction.intro.startswith("Sequence models learn from DNA")
    assert extraction.conclusion.startswith("The model generalizes")
    assert extraction.outline[:3] == ("1 Introduction", "2 Results", "2.1 The model predicts enhancers")
