"""The bioRxiv feed, run offline on a recorded page of its API."""

import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from paperglean.config import ConfigError, load_settings
from paperglean.models import Bucket
from paperglean.paths import user_paths
from paperglean.sources import registry
from paperglean.testing import run_feed

PAGE = json.loads((Path(__file__).parent / "fixtures" / "sources" / "biorxiv-page.json").read_text())
API = "https://api.biorxiv.org/details/biorxiv"


def test_biorxiv_keeps_first_versions_and_the_published_doi():
    requests = []

    def listing(request: httpx.Request):
        requests.append(request)
        cursor = int(request.url.path.rsplit("/", 1)[-1])
        if cursor == 0:
            return httpx.Response(200, json=PAGE)
        # the second page repeats a preprint seen already
        return httpx.Response(200, json={"messages": [{"total": "4"}], "collection": PAGE["collection"][:1]})

    run = run_feed("biorxiv", since=date(2025, 1, 1), today=date(2026, 12, 12), options={"categories": ["genomics"]},
                   http=listing)
    published, fresh = run.records
    assert run.stats == {"skipped_later_version": 1}
    assert [request.url.path for request in requests] == [
        "/details/biorxiv/2025-01-01/2026-12-12/0", "/details/biorxiv/2025-01-01/2026-12-12/3",
    ]
    assert requests[0].url.params["category"] == "genomics"
    assert (published.doi, published.preprint_doi, published.source_id) == (
        "10.1093/ismeco/ycag054", "10.1101/2025.01.09.631809", "10.1101/2025.01.09.631809")
    assert published.raw == {"biorxiv_doi": "10.1101/2025.01.09.631809", "version": "1", "category": "genomics",
                             "published_doi": "10.1093/ismeco/ycag054"}
    assert (published.bucket, published.venue, published.paper_date, published.url) == (
        Bucket.FEED, "bioRxiv", date(2025, 1, 10), "https://www.biorxiv.org/content/10.1101/2025.01.09.631809v1")
    assert published.authors[:2] == ("M. E. E. Franco", "E. Singer")
    assert (fresh.doi, fresh.preprint_doi) == ("10.64898/2026.12.08.772281", "10.64898/2026.12.08.772281")


def test_biorxiv_asks_each_default_category_and_validates_options():
    asked = []

    def listing(request: httpx.Request):
        asked.append(request.url.params["category"])
        return httpx.Response(200, json={"messages": [{"total": "0"}], "collection": []})

    run_feed("biorxiv", today=date(2026, 12, 12), http=listing)
    assert asked == ["bioinformatics", "genomics", "genetics", "systems_biology", "biophysics", "synthetic_biology"]
    spec = registry.get("biorxiv")
    assert spec.bucket == Bucket.FEED and dict(spec.hosts) == {"api.biorxiv.org": 1.0}
    assert spec.validate_options({"categories": ["Systems_Biology", "neuroscience"]}) == {
        "categories": ("systems biology", "neuroscience")}
    for options, message in (
        ({"categories": []}, "nonempty list"), ({"categories": ["astronomy"]}, "unknown bioRxiv categories astronomy"),
        ({"categories": ["genomics", "Genomics"]}, "more than once"), ({"subjects": ["genomics"]}, "unknown options"),
    ):
        with pytest.raises(ValueError, match=message):
            spec.validate_options(options)


def test_biorxiv_is_off_until_a_reader_lists_it():
    assert load_settings().feeds == ("arxiv",)
    user_paths().user_settings.write_text("feeds: [arxiv, biorxiv]\nsources:\n  biorxiv: {categories: [genomics]}\n")
    settings = load_settings()
    assert settings.feeds == ("arxiv", "biorxiv")
    assert settings.sources["biorxiv"] == {"categories": ("genomics",)}
    user_paths().user_settings.write_text("sources:\n  biorxiv: {categories: [geology]}\n")
    with pytest.raises(ConfigError, match="sources.biorxiv: unknown bioRxiv categories geology"):
        load_settings()
