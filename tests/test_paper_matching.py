"""Matching records of the same paper across sources (`upsert_paper_match`)."""

from dataclasses import replace
from datetime import date

import pytest

from paperglean.models import Bucket, SourceRecord, Status
from paperglean.sources.ingest import collect
from paperglean.store.db import Database

TODAY = date(2026, 12, 12)


def _record(title, bucket=Bucket.JOURNAL, **fields) -> SourceRecord:
    defaults = {
        "source": "test", "source_id": title, "abstract": "An abstract.", "authors": (), "paper_date": TODAY,
        "url": "https://example.org/paper", "venue": "Nature Methods" if bucket == Bucket.JOURNAL else None,
    }
    return SourceRecord(title=title, bucket=bucket, **{**defaults, **fields})


def _preprint(title="A preprint title", **fields) -> SourceRecord:
    return _record(title, Bucket.FEED, source="biorxiv", venue="bioRxiv", **fields)


@pytest.fixture
def db():
    with Database(":memory:") as database:
        yield database


def test_titles_still_match(db):
    first = db.upsert_paper_match(_record("Same Title"))
    second = db.upsert_paper_match(_record("same title!", doi="10.1/x"))
    assert first.added and not second.added and second.paper_id == first.paper_id and not second.conflicts
    assert db.get_paper(first.paper_id).doi == "10.1/x"


@pytest.mark.parametrize(("stored", "incoming"), [
    ({"doi": "10.1038/ABC"}, {"doi": "10.1038/abc"}),
    ({"arxiv_id": "2401.00001v2"}, {"arxiv_id": "2401.00001"}),
    ({"openreview_id": "Ab0_c"}, {"openreview_id": "Ab0_c"}),
    ({"pmid": "42032066"}, {"pmid": "42032066"}),
])
def test_an_equal_identifier_matches_whatever_the_title(db, stored, incoming):
    first = db.upsert_paper_match(_record("The title a preprint server gave", Bucket.FEED, venue=None, **stored))
    second = db.upsert_paper_match(_record("The title the journal printed", **incoming))
    assert second.paper_id == first.paper_id and not second.added
    paper = db.get_paper(first.paper_id)
    # the journal record outranks the feed paper: its title, venue and bucket win, and its title now matches too
    assert (paper.title, paper.bucket, paper.venue) == ("The title the journal printed", Bucket.JOURNAL, "Nature Methods")
    assert db.find_paper_by_title("The title the journal printed").id == first.paper_id


def test_a_journal_record_naming_its_preprint_takes_over_the_biorxiv_paper(db):
    preprint = db.upsert_paper_match(_preprint(
        doi="10.1101/2024.12.16.628673", preprint_doi="10.1101/2024.12.16.628673",
    ))
    journal = db.upsert_paper_match(_record(
        "PinkyCaMP: an mScarlet-based calcium sensor", doi="10.1038/s41592-026-03065-2", pmid="42032066",
        pmcid="PMC13167472", preprint_doi="10.1101/2024.12.16.628673",
    ))
    assert journal.paper_id == preprint.paper_id
    paper = db.get_paper(preprint.paper_id)
    assert (paper.bucket, paper.venue, paper.doi, paper.preprint_doi, paper.pmid, paper.pmcid) == (
        Bucket.JOURNAL, "Nature Methods", "10.1038/s41592-026-03065-2", "10.1101/2024.12.16.628673", "42032066",
        "PMC13167472",
    )


def test_a_biorxiv_record_with_its_published_doi_joins_the_journal_paper_either_way(db):
    journal = db.upsert_paper_match(_record("Journal title", doi="10.1038/s41592-026-00001-1"))
    later = db.upsert_paper_match(_preprint(
        "Preprint title", doi="10.1038/s41592-026-00001-1", preprint_doi="10.1101/2025.01.01.000001",
    ))
    assert later.paper_id == journal.paper_id
    paper = db.get_paper(journal.paper_id)
    assert (paper.title, paper.bucket, paper.preprint_doi) == ("Journal title", Bucket.JOURNAL, "10.1101/2025.01.01.000001")

    first = db.upsert_paper_match(_preprint(
        "Another preprint", doi="10.1093/x/2", preprint_doi="10.1101/2025.01.02.000002",
    ))
    published = db.upsert_paper_match(_record("Another journal title", doi="10.1093/X/2"))
    assert published.paper_id == first.paper_id
    # a DOI seed naming the preprint finds the same paper
    seed = db.upsert_paper_match(_record("Seed title", doi="10.1101/2025.01.02.000002"), seed_only=True)
    assert seed.paper_id == first.paper_id and not seed.conflicts


def test_rules_that_disagree_attach_to_the_first_rule_and_leave_the_other_paper_alone(db):
    by_doi = db.upsert_paper_match(_record("Paper with the DOI", doi="10.1/doi"))
    by_title = db.upsert_paper_match(_record("Paper with the title", pmid="77"))
    result = db.upsert_paper_match(_record("Paper with the title", doi="10.1/DOI", pmid="77", pmcid="PMC9"))
    assert result.paper_id == by_doi.paper_id and result.conflicts == (by_title.paper_id,)
    doi_paper, title_paper = db.get_paper(by_doi.paper_id), db.get_paper(by_title.paper_id)
    # the DOI paper keeps its title, and takes no identifier the other paper holds
    assert (doi_paper.title, doi_paper.pmid, doi_paper.pmcid) == ("Paper with the DOI", None, "PMC9")
    assert (title_paper.title, title_paper.doi, title_paper.pmid) == ("Paper with the title", None, "77")
    assert db.count_papers() == 2


def test_collect_counts_added_papers_and_conflicts(db):
    db.upsert_paper(_record("Paper with the DOI", doi="10.1/doi"))
    db.upsert_paper(_record("Paper with the title"))
    stats = {}
    pending = collect(db, [
        _record("Paper with the title", doi="10.1/doi"), _record("A new paper"), _record("A NEW PAPER."),
    ], stats)
    assert (stats["fetched"], stats["added"], stats["match_conflicts"]) == (2, 1, 1)
    assert stats["match_conflict_titles"] == [{
        "record": "Paper with the title", "attached_to": "Paper with the DOI", "left_alone": ["Paper with the title"],
    }]
    assert len(pending) == 2  # the paper the record joined and the new one; the paper left alone is not touched


def test_an_identifier_match_brings_an_aged_out_feed_paper_back(db):
    feed = db.upsert_paper_match(_record("Feed title", Bucket.FEED, venue=None, arxiv_id="2401.00002"))
    db.set_status(feed.paper_id, Status.EMBEDDED)
    db.set_status(feed.paper_id, Status.AGED_OUT)
    db.upsert_paper_match(replace(_record("Conference title", Bucket.CONFERENCE, venue="ICLR", venue_year=2026),
                                  arxiv_id="2401.00002v3"))
    assert db.get_paper(feed.paper_id).status == Status.EMBEDDED


def test_a_new_title_brings_its_key_also_when_rules_disagree(db):
    first = db.upsert_paper_match(_preprint("First preprint title", doi="10.1/a"))
    second = db.upsert_paper_match(_preprint("Second preprint title", pmid="111"))
    journal = db.upsert_paper_match(_record("Published journal title", doi="10.1/a", pmid="111"))
    assert journal.paper_id == first.paper_id and journal.conflicts == (second.paper_id,)
    assert db.get_paper(first.paper_id).title == "Published journal title"
    assert db.find_paper_by_title("Published journal title").id == first.paper_id
    assert db.find_paper_by_title("First preprint title") is None
    later = db.upsert_paper_match(_record("Published journal title"))
    assert later.paper_id == first.paper_id and not later.added and db.count_papers() == 2


def test_a_seed_replaced_by_a_listing_of_the_same_rank_takes_its_title_and_key(db):
    seed = db.upsert_paper_match(_record("Seed title", doi="10.1/s"), seed_only=True)
    listed = db.upsert_paper_match(_record("Listed title", doi="10.1/S"))
    assert listed.paper_id == seed.paper_id
    assert db.get_paper(seed.paper_id).title == "Listed title"
    assert db.find_paper_by_title("Listed title").id == seed.paper_id
