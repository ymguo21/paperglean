"""Daily feeds: arXiv and plugin feeds registered, configured, collected, selected and tried."""

import json
import textwrap
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import respx
import yaml

from paperglean import cli
from paperglean.check import _report_feeds
from paperglean.config import ConfigError, load_settings
from paperglean.daily import run_daily
from paperglean.models import Bucket, SourceRecord, Status
from paperglean.papers.errors import SourceError
from paperglean.paths import RESOURCES, shared_paths, user_paths
from paperglean.plugin import Record, VenueSpec, feed, register
from paperglean.profile import InterestQuota, load_profile
from paperglean.review import status_report
from paperglean.select import quota_queues
from paperglean.sources import registry
from paperglean.sources.ingest import collect_feed, first_feed_day, ingest, ingest_list
from paperglean.store.db import Database
from paperglean.summary import _last_run
from paperglean.testing import plugin_scope, run_feed
from paperglean.venues import venue_id

ROOT = Path(__file__).resolve().parents[1]
DAY = date(2026, 11, 21)  # a Saturday: a feed's first collection starts on Thursday
TODAY = date(2026, 11, 27)


class Embeddings:
    """Every paper at [1, 0] (the topic's Seeds and Members) except "Background ..." papers, at [-1, 0]."""

    def embed(self, texts):
        return np.array([[-1.0, 0.0] if text.startswith("Background") else [1.0, 0.0] for text in texts])


def _paper(title: str, day: date = DAY, **fields) -> SourceRecord:
    return SourceRecord(title=title, abstract="Abstract", authors=(), paper_date=day, url=f"https://x.test/{title}",
                        bucket=Bucket.FEED, source="arxiv", source_id=title, **fields)


class ArxivStub:
    """Stands in for the arXiv API: records what each daily run asks for."""

    requests: ClassVar[list] = []
    records: ClassVar[list] = []
    error: Exception | None = None

    def __init__(self, categories, *, until):
        self.categories, self.until = tuple(categories), until

    def fetch(self, *, since, limit=None):
        ArxivStub.requests.append((self.categories, since, self.until))
        yield from ArxivStub.records
        if ArxivStub.error is not None:
            raise ArxivStub.error


@pytest.fixture
def arxiv(monkeypatch):
    monkeypatch.setattr("paperglean.papers.arxiv.ArxivAdapter", ArxivStub)
    ArxivStub.requests, ArxivStub.records, ArxivStub.error = [], [], None
    return ArxivStub


def _register_preprints(fetch_log: list, *, fail: bool = False, records=()):
    @feed("preprints", name="Preprints", route="ml", hosts={"preprints.example": 1.0})
    def fetch(ctx):
        fetch_log.append((ctx.since, ctx.today))
        yield from records
        if fail:
            raise KeyError("items")


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))
    loaded = load_profile(ROOT / "tests/fixtures/profile_with_seeds.yaml", settings.gate)
    topic = replace(loaded.active_topics[0], interest=InterestQuota(counts={"arxiv": 2, "preprints": 1}))
    profile = replace(loaded, topics=(topic,), paths={"interest": True, "explore": False}, quotas={"explore": {}})
    monkeypatch.setattr("paperglean.daily.resolve_seed", lambda ref, **_: _paper(ref.partition(":")[2].strip()))
    monkeypatch.setattr("paperglean.daily.extract_paper", lambda *_, **__: None)
    return settings, profile


# Registration


def test_arxiv_is_a_builtin_feed_and_feeds_share_its_stored_bucket():
    spec = registry.get("arxiv")
    assert (spec.bucket, spec.kind, spec.origin, spec.name) == (Bucket.FEED, "feed", "builtin", "arXiv")
    assert Bucket.FEED is Bucket.ARXIV and str(Bucket.FEED) == "arxiv"
    assert [spec.id for spec in registry.feeds()] == ["arxiv", "biorxiv"]
    assert registry.id_for("arxiv", None) == "arxiv"


def test_a_plugin_feed_registers_like_any_venue_and_is_undone_by_plugin_scope():
    with plugin_scope():
        _register_preprints([])
        spec = registry.get("preprints")
        assert (spec.bucket, spec.kind, spec.origin) == (Bucket.FEED, "feed", __file__)
        assert [spec.id for spec in registry.feeds()] == ["arxiv", "biorxiv", "preprints"]
        assert registry.id_for(Bucket.FEED, "Preprints") == "preprints"
        with pytest.raises(ValueError, match="already used by arxiv"):
            register(VenueSpec(id="other", name="arXiv", bucket=Bucket.FEED, fetch=lambda ctx: iter(()), route="ml"))
    assert registry.get("preprints") is None


def test_example_feed_runs_offline_with_options_paging_and_counters(source_clock):
    api = "https://preprints.example.org/api/new"
    pages = {
        None: {"items": [
            {"id": "p1", "title": "Fresh preprint", "abstract": "New.", "authors": ["A. Author"], "posted": "2026-11-26",
             "url": "https://preprints.example.org/p1", "pdf": "https://preprints.example.org/p1.pdf"},
            {"id": "p2", "title": "No abstract", "abstract": "", "posted": "2026-11-26", "url": "https://x/p2"},
        ], "next": "c2"},
        "c2": {"items": [
            {"id": "p3", "title": "Old preprint", "abstract": "Old.", "posted": "2026-10-01", "url": "https://x/p3"},
            {"id": "p4", "title": "Tomorrow", "abstract": "Early.", "posted": "2026-11-28", "url": "https://x/p4"},
        ]},
    }

    def listing(request):
        return pages[request.url.params.get("cursor")]

    with plugin_scope() as scope:
        scope.load(RESOURCES / "plugins" / "example_feed.py")
        run = run_feed("example_feed", http={api: listing}, today=TODAY, options={"subjects": ["genomics"]})
        backfill = run_feed("example_feed", http={api: listing}, today=TODAY, since=date(2026, 9, 1))
        with pytest.raises(ValueError, match="subjects must be a list"):
            run_feed("example_feed", options={"subjects": "genomics"})
    assert [record.title for record in run.records] == ["Fresh preprint"]
    assert [record.title for record in backfill.records] == ["Fresh preprint", "Old preprint"]
    first = run.records[0]
    assert (first.source, first.bucket, first.venue, first.source_id) == (
        "example_feed", "arxiv", "Example Preprints", "p1")
    assert run.stats == {"skipped_no_abstract": 1}
    assert run.requests[0].url.params["from"] == "2026-11-26" and run.requests[0].url.params["subject"] == "genomics"
    assert run.requests[1].url.params["cursor"] == "c2"
    assert source_clock.waits == []
    with pytest.raises(ValueError, match="No feed 'jmlr'"):
        run_feed("jmlr")


def test_arxiv_feed_reads_profile_categories_and_asks_for_the_same_window(arxiv, inputs):
    settings, profile = inputs
    profile = replace(profile, arxiv_categories=("cs.LG", "math.ST"))
    with Database(":memory:") as db:
        stats = {}
        collect_feed(db, settings, profile, registry.get("arxiv"), DAY, stats)
    assert arxiv.requests == [(("cs.LG", "math.ST"), date(2026, 11, 19), DAY)]
    assert stats == {"since": "2026-11-19", "fetched": 0, "added": 0, "completed": True}
    assert first_feed_day(DAY) == date(2026, 11, 19)


# Daily run


@pytest.mark.parametrize("failing", ["arxiv", "preprints"])
def test_daily_collects_every_feed_and_one_failure_does_not_stop_the_others(arxiv, inputs, tmp_path, failing):
    settings, profile = inputs
    profile = replace(profile, feeds=("arxiv", "preprints"))
    log = []
    arxiv.records = [_paper("An arXiv paper", arxiv_id="2611.00001")]
    if failing == "arxiv":
        arxiv.error = SourceError("arXiv", "HTTP 503", 503)
    with plugin_scope():
        _register_preprints(log, fail=failing == "preprints", records=[
            Record(title="A plugin preprint", abstract="Plugin.", url="https://preprints.example/1", paper_date=DAY),
            Record(title="Too new", abstract="Later.", url="https://preprints.example/2", paper_date=DAY + timedelta(1)),
        ])
        gate_dir = tmp_path / "gate"
        with Database(tmp_path / "db.sqlite") as db:
            for number in range(20):  # outside the topic, at no venue with a queue
                db.upsert_paper(replace(_paper(f"Background {number}"), bucket=Bucket.CONFERENCE, venue="Unlisted"))
            stats = run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=gate_dir)
            run = db.last_successful_run("daily")
            plugin_paper = db.find_paper_by_title("A plugin preprint")
            arxiv_paper = db.find_paper_by_title("An arXiv paper")
            assert db.find_paper_by_title("Too new") is None
            assert (venue_id(plugin_paper), venue_id(arxiv_paper)) == ("preprints", "arxiv")
            assert plugin_paper.status == arxiv_paper.status == Status.EMBEDDED
            report = status_report(db, DAY, gate_dir)
            saved = json.loads(run["stats_json"])
            last_run = _last_run(db.conn.execute(
                "SELECT 'x' AS date, job, status, finished_at, stats_json FROM runs ORDER BY id DESC").fetchone())

    other = "preprints" if failing == "arxiv" else "arxiv"
    assert run["status"] == "succeeded" and "arxiv" not in saved
    assert set(stats["feeds"]) == {"arxiv", "preprints"}
    assert stats["feeds"][other]["completed"] and stats["feeds"][other]["added"] == 1
    assert "completed" not in stats["feeds"][failing] and stats["feeds"][failing]["added"] == 1
    error = stats["feeds"][failing]["error"]
    assert error == ("arXiv: HTTP 503" if failing == "arxiv"
                     else f"Venue preprints (plugin {__file__}) failed: KeyError: 'items'")
    assert report["recent_runs"][0]["feed_errors"] == {failing: error}
    assert report["recent_runs"][0].get("arxiv_error") == (error if failing == "arxiv" else None)
    assert last_run["feed_errors"] == {failing: error}
    topic = profile.active_topics[0].id
    # Both feeds' papers are Members the read stage tried (extraction fails in this test, so neither is read).
    assert (stats["topics"][topic]["members"], stats["topics"][topic]["extract_failed"]) == (2, 2)
    assert log == [(date(2026, 11, 19), DAY)]


def test_each_feed_resumes_from_its_own_progress(arxiv, inputs, tmp_path):
    settings, profile = inputs
    profile = replace(profile, feeds=("arxiv", "preprints"))
    log = []
    with plugin_scope():
        _register_preprints(log, fail=True)
        with Database(tmp_path / "db.sqlite") as db:
            run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=tmp_path / "gate")
            run_daily(db, settings, profile, Embeddings(), DAY + timedelta(days=2), gate_dir=tmp_path / "gate")
    # arXiv completed on DAY and resumes the day before it; the failing feed keeps its first window.
    assert [request[1] for request in arxiv.requests] == [date(2026, 11, 19), DAY - timedelta(days=1)]
    assert [since for since, _ in log] == [date(2026, 11, 19), date(2026, 11, 19)]


def test_runs_from_before_feeds_still_drive_arxiv_progress_only(arxiv, inputs, tmp_path):
    settings, profile = inputs
    profile = replace(profile, feeds=("arxiv", "preprints"))
    log = []
    with plugin_scope():
        _register_preprints(log)
        with Database(tmp_path / "db.sqlite") as db:
            run_id = db.start_run("daily")
            db.finish_run(run_id, stats={"run_date": "2026-11-17", "arxiv": {"since": "2026-11-16", "completed": True}})
            for spec in (registry.get("arxiv"), registry.get("preprints")):
                collect_feed(db, settings, profile, spec, DAY, {})
    assert arxiv.requests[0][1] == date(2026, 11, 16)
    assert log == [(date(2026, 11, 19), DAY)]


def test_no_feeds_collects_nothing_and_the_run_still_succeeds(arxiv, inputs, tmp_path):
    settings, profile = inputs
    with Database(tmp_path / "db.sqlite") as db:
        stats = run_daily(db, settings, replace(profile, feeds=()), Embeddings(), DAY, gate_dir=tmp_path / "gate")
    assert stats["feeds"] == {} and arxiv.requests == []


# One paper in two feeds


@pytest.mark.parametrize("arxiv_first", [True, False])
def test_a_paper_in_two_feeds_keeps_its_first_feed_and_every_identifier(arxiv_first):
    from_arxiv = _paper("Shared paper", arxiv_id="2611.00002")
    from_plugin = replace(_paper("Shared paper", day=DAY - timedelta(days=1)), source="preprints", source_id="p9",
                          venue="Preprints", doi="10.1101/p9", url="https://preprints.example/p9")
    first, second = (from_arxiv, from_plugin) if arxiv_first else (from_plugin, from_arxiv)
    with plugin_scope():
        _register_preprints([])
        with Database(":memory:") as db:
            paper_id = db.upsert_paper(first)
            for _ in range(2):  # later runs yield both again, in either order
                db.upsert_paper(second)
                db.upsert_paper(first)
            paper = db.get_paper(paper_id)
            assert venue_id(paper) == ("arxiv" if arxiv_first else "preprints")
    assert paper.venue == (None if arxiv_first else "Preprints")
    assert (paper.arxiv_id, paper.doi, paper.bucket) == ("2611.00002", "10.1101/p9", Bucket.FEED)
    assert paper.paper_date == first.paper_date


def test_plugin_feed_papers_age_out_like_arxiv_papers(inputs):
    from paperglean.read import age_out_feed_papers

    settings, _ = inputs
    with plugin_scope():
        _register_preprints([])
        with Database(":memory:") as db:
            old = db.upsert_paper(replace(_paper("Old preprint", day=DAY - timedelta(days=30)), venue="Preprints"))
            arxiv_old = db.upsert_paper(_paper("Old arXiv paper", day=DAY - timedelta(days=30)))
            for paper_id in (old, arxiv_old):
                db.set_status(paper_id, Status.EMBEDDED)
            age_out_feed_papers(db, settings, DAY, skip=set())
            assert db.get_paper(old).status == db.get_paper(arxiv_old).status == Status.AGED_OUT
            assert db.get_paper(old).status_detail == "outside the Preprints window"
            assert db.get_paper(arxiv_old).status_detail == "outside the arXiv window"
            db.upsert_paper(replace(_paper("Old preprint"), bucket=Bucket.JOURNAL, venue="JMLR"))
            assert db.get_paper(old).status == Status.EMBEDDED


# Settings and profile


def _user_settings(text: str) -> None:
    user_paths().user_settings.write_text(textwrap.dedent(text))


def _profile_with(tmp_path, **changes):
    """profile_with_seeds.yaml with top-level keys replaced (None removes one), loaded."""
    raw = yaml.safe_load((ROOT / "tests/fixtures/profile_with_seeds.yaml").read_text())
    for key, value in changes.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_profile(path, load_settings(shared_only=True).gate)


def test_a_reader_receives_exactly_the_feeds_their_profile_lists(tmp_path):
    assert _profile_with(tmp_path).feeds == ("arxiv",)
    journal_only = {"published": {"count": 3, "venues": ["iclr", "neurips", "jmlr"]}}
    raw = yaml.safe_load((ROOT / "tests/fixtures/profile_with_seeds.yaml").read_text())
    topics = [{**raw["topics"][0], "interest": journal_only}, *raw["topics"][1:]]
    none = _profile_with(tmp_path, feeds=[], arxiv_categories=None, topics=topics)
    assert (none.feeds, none.arxiv_categories) == ((), ())
    biology = _profile_with(tmp_path, arxiv_categories=["q-bio.GN", "q-bio.QM", "q-bio.BM"])
    assert biology.arxiv_categories == ("q-bio.GN", "q-bio.QM", "q-bio.BM")
    for changes, message in (
        ({"feeds": None}, r"feeds is required"),
        ({"feeds": "arxiv"}, "must be a list"),
        ({"feeds": ["jmlr"]}, r"Invalid feed id in feeds: 'jmlr' \(registered feeds: arxiv, biorxiv\)"),
        ({"feeds": ["arxiv", "preprints"]}, r"Invalid feed id in feeds: 'preprints'"),
        ({"arxiv_categories": None}, "arxiv_categories is required when feeds lists arxiv"),
        ({"feeds": [], "topics": topics}, "arxiv_categories is set, but feeds does not list arxiv"),
        ({"feeds": ["biorxiv"], "arxiv_categories": None}, r"t_icl\.interest counts arxiv, which feeds does not list"),
    ):
        with pytest.raises(ConfigError, match=message):
            _profile_with(tmp_path, **changes)
    with plugin_scope():
        _register_preprints([])
        assert _profile_with(tmp_path, feeds=["arxiv", "preprints"]).feeds == ("arxiv", "preprints")
        with pytest.raises(ConfigError, match="more than once"):
            _profile_with(tmp_path, feeds=["preprints", "arxiv", "preprints"])


def test_feeds_in_settings_are_refused_with_where_they_moved():
    for text, message in (("feeds: [arxiv]\n", "moved to profile.yaml"),
                          ("sources:\n  arxiv: {categories: [cs.LG]}\n", "arxiv_categories in profile.yaml")):
        _user_settings(text)
        with pytest.raises(ConfigError, match=message):
            load_settings()


def test_feed_errors_mention_plugins_that_failed_to_load(monkeypatch, tmp_path):
    monkeypatch.setattr(registry, "_plugin_errors", ["preprints.py: ImportError"])
    with pytest.raises(ConfigError, match="plugins failed to load"):
        _profile_with(tmp_path, feeds=["arxiv", "preprints"])


def test_feed_quotas_work_for_interest_and_never_for_explore(tmp_path):
    raw = yaml.safe_load((ROOT / "tests/fixtures/profile_with_seeds.yaml").read_text())
    gate = load_settings(shared_only=True).gate
    path = tmp_path / "profile.yaml"
    with plugin_scope():
        _register_preprints([])
        raw["quotas"] = {"explore": {"jmlr": 1}}
        raw["feeds"] = ["arxiv", "preprints"]
        raw["topics"][0]["interest"] = {"arxiv": 1, "preprints": 2}
        path.write_text(yaml.safe_dump(raw))
        profile = load_profile(path, gate)
        assert ("interest.preprints", {topic.id: 2 for topic in profile.active_topics}) in [
            (queue, quotas) for _, _, queue, quotas in quota_queues(profile)
        ]
        # A feed takes a count of its own; it is never one of the published venues.
        raw["topics"][0]["interest"] = {"published": {"count": 1, "venues": ["jmlr", "preprints"]}}
        path.write_text(yaml.safe_dump(raw))
        with pytest.raises(ConfigError, match="'preprints' is a daily feed; give it its own count beside published"):
            load_profile(path, gate)
        raw["topics"][0]["interest"] = {"arxiv": 1, "preprints": 2}
        for venue in ("arxiv", "preprints"):
            raw["quotas"]["explore"] = {venue: 1}
            path.write_text(yaml.safe_dump(raw))
            with pytest.raises(ConfigError, match=f"'{venue}' is a daily feed, and feeds have no Explore queue"):
                load_profile(path, gate)


def test_check_warns_about_listed_feeds_that_no_topic_counts(inputs):
    settings, profile = inputs
    warnings = []

    def report(name, passed, detail, *, warning=False):
        warnings.append((name, passed, warning, detail))

    with plugin_scope():
        _register_preprints([])
        journal_only = InterestQuota(counts={"published": 1}, venues=("jmlr",))
        quiet = replace(profile, topics=tuple(replace(topic, interest=journal_only) for topic in profile.topics))
        _report_feeds(settings, replace(quiet, feeds=("arxiv",)), report)
        assert [name for name, *_ in warnings] == ["Feed arxiv"] and "never become cards" in warnings[0][3]
        warnings.clear()
        _report_feeds(settings, replace(profile, feeds=("arxiv", "preprints")), report)
        assert warnings == []


# Ingest on request


PREPRINTS_PLUGIN = '''
from datetime import date
from paperglean.plugin import Record, feed

@feed("preprints", name="Preprints", route="ml", hosts={"preprints.example": 1.0})
def fetch(ctx):
    for item in ctx.client.get("https://preprints.example/new.json", params={"from": str(ctx.since)}).json():
        yield Record(title=item["title"], abstract="A.", url=item["url"], paper_date=date.fromisoformat(item["date"]))
'''
ITEMS = [{"title": f"Preprint {day}", "url": f"https://preprints.example/{day}", "date": f"2026-11-{day:02}"}
         for day in (28, 26, 22, 10)]


@respx.mock
def test_ingest_feed_tries_and_backfills_without_touching_daily_progress(tmp_path, capsys):
    route = respx.get("https://preprints.example/new.json").respond(json=ITEMS)
    directory = shared_paths().plugins
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "preprints.py").write_text(PREPRINTS_PLUGIN)
    assert cli.main(["ingest", "preprints", "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert route.calls[0].request.url.params["from"] == str(date.today() - timedelta(days=7))
    assert preview["id"] == "preprints" and preview["origin"].endswith("preprints.py")
    settings = replace(load_settings(), embedding=replace(load_settings().embedding, dimensions=2))
    with Database(tmp_path / "db.sqlite") as db:
        stats = ingest(db, settings, Embeddings(), "preprints", today=TODAY, since=date(2026, 11, 1))
        assert stats["added"] == 3 and stats["since"] == "2026-11-01"
        assert [row["job"] for row in db.conn.execute("SELECT job FROM runs")] == ["ingest:preprints"]
        assert ingest_list(db)[0]["id"] == "preprints" and ingest_list(db)[0]["papers"] == 3
    assert not shared_paths().venue_records.exists()
    assert cli.main(["ingest", "preprints", "--year", "2025"]) == 1
    assert "Preprints is a feed: start from a date with --since, not --year" in capsys.readouterr().err


def test_ingest_feed_arxiv_uses_profile_categories(arxiv, tmp_path):
    profile = load_profile(ROOT / "tests/fixtures/profile_with_seeds.yaml", load_settings(shared_only=True).gate)
    profile = replace(profile, arxiv_categories=("q-bio.GN",))
    with Database(tmp_path / "db.sqlite") as db:
        preview = ingest(db, load_settings(), None, "arxiv", today=TODAY, dry_run=True, profile=profile)
    assert preview["since"] == "2026-11-20" and arxiv.requests == [(("q-bio.GN",), date(2026, 11, 20), TODAY)]
