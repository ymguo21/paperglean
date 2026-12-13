import http.client
import json
import re
import shutil
from contextlib import closing, contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from threading import Thread
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from paperglean import map_view, web
from paperglean.cards import local_date, read_cards
from paperglean.cli import main
from paperglean.config import load_settings
from paperglean.feedback import CardNotFound, write_feedback
from paperglean.models import Bucket, SourceRecord, Status
from paperglean.paths import RESOURCES, user_paths
from paperglean.profile import load_profile
from paperglean.review import quality_review
from paperglean.store.db import Database, encode_vector
from paperglean.summary import read_summary

FIXTURES = Path(__file__).with_name("fixtures")
DAY = date(2026, 11, 22)
EARLIER = DAY - timedelta(days=2)
REF = f"{DAY}/1"
EMPTY = {
    "interest": None, "quality": None, "note": None, "read": False, "read_at": None,
    "deep_marked_at": None, "deep_done_at": None,
}


@pytest.fixture
def cards_db():
    paths = user_paths()
    shutil.copyfile(FIXTURES / "profile_with_seeds.yaml", paths.profile)
    settings = load_settings(credentials=False)
    profile = load_profile(paths.profile, settings.gate)
    output = (FIXTURES / "screen" / "suggested.json").read_text()
    with Database(paths.db) as db:
        for run_date, card_no, topic_id in [(DAY, 1, "t_icl"), (DAY, 2, None), (EARLIER, 1, "t_inactive")]:
            title = f"A $literal$ title {run_date} #{card_no}"
            db.upsert_paper(SourceRecord(
                title=title, abstract="Abstract", authors=(), paper_date=EARLIER,
                url="https://example.test/paper", bucket=Bucket.ARXIV, source="fixture", source_id=title,
            ))
            db.conn.execute(
                """
                INSERT INTO screenings
                  (paper_id, run_date, path, queue, queue_topic, gate_score, llm_model, profile_hash, output_json,
                   quality, topic_id, suggested_topic, passed, card_no)
                VALUES (?, ?, 'interest', 'interest.arxiv', 't_icl', 0.75, 'fixture', ?, ?, 4, ?, 'Topic', 1, ?)
                """,
                (db.find_paper_by_title(title).id, run_date.isoformat(), profile.hash, output, topic_id, card_no),
            )
        for run_date in (DAY, EARLIER, EARLIER - timedelta(days=1)):
            db.finish_run(db.start_run("daily"), stats={"run_date": run_date.isoformat()})
        write_feedback(db, f"{DAY}/2", note="A note without a rating")
    return paths, settings, profile


@contextmanager
def serve_cards(paths, settings):
    with web.CardServer(0, paths, settings.gate) as instance:
        thread = Thread(target=instance.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield instance
        finally:
            instance.shutdown()
            thread.join()


@pytest.fixture
def server(cards_db):
    paths, settings, _ = cards_db
    with serve_cards(paths, settings) as instance:
        yield instance


def request(server, method, path, *, headers=None, body=None):
    with closing(http.client.HTTPConnection(web.HOST, server.server_port, timeout=2)) as connection:
        connection.request(method, path, body=body, headers=headers or {})
        with connection.getresponse() as response:
            return response.status, response.headers, response.read()


def test_users_have_independent_servers_tokens_and_card_data(server, cards_db):
    first_paths, _, _ = cards_db
    (first_paths.home / "bob").mkdir()
    second_paths = user_paths("bob")
    shutil.copyfile(first_paths.profile, second_paths.profile)
    with serve_cards(second_paths, load_settings(credentials=False, paths=second_paths)) as second_server:
        assert server.server_port != second_server.server_port
        assert server.token != second_server.token
        assert web._probe(server.server_port, first_paths.db)
        assert web._probe(second_server.server_port, second_paths.db)
        with pytest.raises(RuntimeError, match="different PaperGlean database"):
            web._probe(second_server.server_port, first_paths.db)
        target = f"/api/cards?date={DAY}"
        assert len(json.loads(request(server, "GET", target)[2])["cards"]) == 2
        assert json.loads(request(second_server, "GET", target)[2])["cards"] == []
        assert json.loads(request(server, "GET", "/api/summary")[2])["user_id"] == "alice"
        assert json.loads(request(second_server, "GET", "/api/summary")[2])["user_id"] == "bob"
        status, _, _ = request(
            second_server, "POST", "/api/feedback", body=json.dumps({"ref": REF, "interest": 5}),
            headers={
                "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{second_server.server_port}",
                "X-PaperGlean-Token": server.token,
            },
        )
        assert status == 403
    with Database(first_paths.db) as first_db, Database(second_paths.db) as second_db:
        assert first_db.conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 3
        assert second_db.conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 0


@pytest.fixture
def post_feedback(server):
    status, _, page = request(server, "GET", "/card")
    assert status == 200
    token = re.search(rb'name="paperglean-token" content="([^"]+)"', page)[1].decode()
    assert token != "__PAPERGLEAN_TOKEN__"
    headers = {
        "Content-Type": "application/json",
        "Origin": f"http://127.0.0.1:{server.server_port}",
        "X-PaperGlean-Token": token,
    }

    def post(fields, **overrides):
        request_headers = {key: value for key, value in (headers | overrides).items() if value is not None}
        status, response_headers, body = request(
            server, "POST", "/api/feedback", body=json.dumps(fields), headers=request_headers,
        )
        assert "Access-Control-Allow-Origin" not in response_headers
        return status, json.loads(body)

    return post


def test_cards_match_reader_and_schema(server, cards_db):
    paths, _, profile = cards_db
    validator = Draft202012Validator(
        json.loads((RESOURCES / "cards.schema.json").read_text()), format_checker=Draft202012Validator.FORMAT_CHECKER,
    )
    today = local_date(profile)
    cases = [
        (f"date={DAY}", DAY, False),
        (f"date={EARLIER - timedelta(days=1)}", EARLIER - timedelta(days=1), False),
        ("unread=1", today, True),
        ("", today, False),
    ]
    with Database(paths.db) as db:
        for query, day, unread in cases:
            status, _, body = request(server, "GET", f"/api/cards?{query}")
            assert status == 200
            payload = json.loads(body)
            assert payload == read_cards(db, profile, day, unread=unread)
            validator.validate(payload)
        status, _, body = request(server, "GET", "/api/cards?date=2026-01-01")
        assert status == 200
        assert json.loads(body) == {"date": "2026-01-01", "status": "pending", "cards": []}
    for query in ("date=20261122", f"date={DAY}&unread=1", "unrated=1", "unread=false"):
        assert request(server, "GET", f"/api/cards?{query}")[0] == 400


def test_card_dates_descending_with_counts(server):
    status, _, body = request(server, "GET", "/api/dates")
    assert status == 200
    assert json.loads(body) == [
        {"date": str(DAY), "count": 2, "read": 0, "unread": 2},
        {"date": str(EARLIER), "count": 1, "read": 0, "unread": 1},
    ]


def test_cards_use_active_topic_names_and_other(server):
    _, _, body = request(server, "GET", f"/api/cards?date={DAY}")
    cards = json.loads(body)["cards"]
    assert [(card["topic_id"], card["topic"]) for card in cards] == [
        ("t_icl", "In-Context Learning"), (None, "Other"),
    ]
    assert [card["why"]["screening"]["adjacent"] for card in cards] == [False, True]
    assert cards[1]["why"]["screening"]["queue_topic"] == "In-Context Learning"
    assert parse_qs(urlsplit(cards[0]["map_url"]).query) == {
        "path": ["interest"], "topic": ["t_icl"], "card": [REF],
    }
    _, _, body = request(server, "GET", f"/api/cards?date={EARLIER}")
    card, = json.loads(body)["cards"]
    assert (card["topic_id"], card["topic"]) == (None, "Other")
    # Placed under a topic that is no longer active: still adjacent to the queue's topic.
    assert card["why"]["screening"]["adjacent"] is True


def test_a_card_moved_to_a_new_topic_shows_under_it_and_keeps_its_screening(server, cards_db):
    paths, settings, profile = cards_db
    ref = f"{DAY}/2"
    with Database(paths.db) as db:
        moved = db.card_paper_id(ref)
        write_feedback(db, ref, interest=5, quality=4)
        assert [row["paper_id"] for row in db.engaged_outside_topics(("t_icl",))] == [moved]
        assert [card["ref"] for card in quality_review(db, settings, profile)["new_topic_candidates"]] == [ref]
        db.relabel_cards([moved], "t_icl")
        # discover and the quality review no longer count it outside your topics; the summary counts it under t_icl.
        assert db.engaged_outside_topics(("t_icl",)) == []
        assert quality_review(db, settings, profile)["new_topic_candidates"] == []
        counts = db.reading_counts_by_topic(("t_icl",), "2026-01-01", "2027-01-01")
        assert {row["topic"]: row["cards"] for row in counts} == {"t_icl": 2, None: 1}
        assert db.map_card_rows([moved])[moved]["topic_id"] == "t_icl"
    status, _, body = request(server, "GET", f"/api/cards?date={DAY}")
    assert status == 200
    payload = json.loads(body)
    Draft202012Validator(json.loads((RESOURCES / "cards.schema.json").read_text())).validate(payload)
    cards = payload["cards"]
    assert [(card["topic_id"], card["topic"]) for card in cards] == [("t_icl", "In-Context Learning")] * 2
    # The Screening's own verdict stays, with the topic the Card was moved to.
    screening = cards[1]["why"]["screening"]
    assert (screening["topic_id"], screening["topic"], screening["adjacent"]) == (None, "Other", True)
    assert screening["relabeled_to"] == "In-Context Learning" and cards[0]["why"]["screening"]["relabeled_to"] is None


def test_a_card_carries_its_evidence_after_the_result(cards_db):
    paths, _, profile = cards_db
    text = json.loads((FIXTURES / "screen" / "suggested.json").read_text())["summary"]
    with Database(paths.db) as db:
        payload = read_cards(db, profile, DAY)
    Draft202012Validator(json.loads((RESOURCES / "cards.schema.json").read_text())).validate(payload)
    card = next(card for card in payload["cards"] if card["ref"] == REF)
    assert {key: card[key] for key in ("gist", "background", "idea", "result", "evidence")} == text
    page = (RESOURCES / "web" / "cards.js").read_text()
    assert '["result", "Result"], ["evidence", "Evidence"]]' in page
    # The summary's preferences are grouped by contribution profile; the sidebar lists each group under its id.
    assert "Object.entries(summary.preferences)" in page and "summary.preferences.prefer" not in page


def test_a_card_stored_without_evidence_is_refused(cards_db):
    paths, _, profile = cards_db
    output = json.loads((FIXTURES / "screen" / "suggested.json").read_text())
    del output["summary"]["evidence"]
    with Database(paths.db) as db:
        db.conn.execute("UPDATE screenings SET output_json = ? WHERE paper_id = ?",
                        (json.dumps(output), db.card_paper_id(REF)))
        with pytest.raises(ValueError, match="lacks evidence"):
            read_cards(db, profile, DAY)


@pytest.mark.parametrize(("path", "media"), [
    ("/map?path=explore", "text/html"), ("/map.css", "text/css"),
    ("/map.js", "text/javascript"), ("/theme.js", "text/javascript"), ("/theme-init.js", "text/javascript"),
    ("/api/map", "application/json"),
])
def test_map_routes_have_strict_security_headers(server, path, media):
    status, headers, body = request(server, "GET", path)
    assert status == 200 and body
    assert headers["Content-Type"].split(";")[0] == media
    assert headers["Cache-Control"] == "no-store"
    assert headers["Referrer-Policy"] == "no-referrer"
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Content-Security-Policy"] == (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "base-uri 'none'; frame-ancestors 'none'"
    )
    if media == "text/html":
        assert b'<html lang="en">' in body and b'<a href="/map" id="nav-map" aria-current="page">Map</a>' in body
        assert b"__PAPERGLEAN_TOKEN__" not in body and b"<canvas" in body
    assert request(server, "GET", path, headers={"Host": f"other.test:{server.server_port}"})[0] == 403
    assert b'<a href="/map" id="nav-map">Map</a>' in request(server, "GET", "/card")[2]


@pytest.mark.parametrize(("path", "location"), [
    ("/", "/card"), (f"/?date={DAY}", f"/card?date={DAY}"), ("/?unread=1", "/card?unread=1"),
])
def test_home_sends_the_reader_to_the_cards_page_with_its_view(server, path, location):
    # `/` is kept for a reader's intro page; until there is one, it opens Cards on the same date or unread view.
    status, headers, body = request(server, "GET", path)
    assert (status, headers["Location"], body) == (302, location, b"")
    assert headers["Cache-Control"] == "no-store"
    assert request(server, "GET", path, headers={"Host": f"other.test:{server.server_port}"})[0] == 403


def test_cards_and_map_share_one_header_and_apply_the_theme_before_painting():
    pages = [(RESOURCES / "web" / name).read_text() for name in ("cards.html", "map.html")]

    def shared(page):
        leading = page[page.index('<div class="topbar-leading">'):page.index("</nav>", page.index('class="segmented page-nav"'))]
        theme = page[page.index('<button type="button" class="theme-button"'):page.index("</header>")]
        return leading.replace(' aria-current="page"', ""), theme

    assert shared(pages[0]) == shared(pages[1])
    for page in pages:
        # The theme script runs before the body, so a saved theme never flashes the default one.
        assert page.index('<script src="/theme-init.js"></script>') < page.index("<body")
        # Refresh, then the theme button, end the bar on both pages, so page-specific buttons never move them.
        refresh = 'id="refresh"' if 'id="refresh"' in page else 'id="map-refresh"'
        assert page.index(refresh) < page.index('id="theme-toggle"') < page.index("</header>")


def test_pages_name_the_selection_values_apart_from_the_readers_ratings():
    web_dir = RESOURCES / "web"
    cards = (web_dir / "cards.js").read_text()
    page = (web_dir / "map.js").read_text() + (web_dir / "map.html").read_text()
    # The pick rule is the current rank-based one, and q, d and the Screening's score keep their shown names.
    assert "(1 − λ) × ${gainName} rank + λ × Quality percentile rank" in cards
    assert "(1 − λ) × Coverage gain rank + λ × Quality percentile rank" in cards
    for text in ("Quality percentile", "ML conference calibration", "Coverage gain", "prior"):
        assert text in cards and text in page
    for stale in ("from 0.6 to 1", "× prior", "Pre-read quality", "Screened Quality", "Screening Quality"):
        assert stale not in cards and stale not in page
    for stale in ("Diversity", "Calibration", "top x%", "of its edition", "Area", "Quality share", "quality_share",
                  "closer to covered"):
        assert stale not in page


def test_map_page_carries_the_feedback_token(server):
    # A Card's panel on the map saves feedback with the same token the Cards page uses.
    body = request(server, "GET", "/map")[2]
    assert f'<meta name="paperglean-token" content="{server.token}">'.encode() in body


def test_map_progress_rows_are_all_coverage_rows():
    page = (RESOURCES / "web" / "map.js").read_text()
    for name in ('"Coverage"', '"All Members"', '"All papers"', "`High Quality (Top ${top})`",
                 "`High Interest (Top ${top})`"):
        assert name in page
    # High Interest is always the top 30% by Interest; the engagement fallback is gone.
    for stale in ("Engaged / rated", "engaged`", "interest.rated", "interest.engaged", "target is", "can be larger"):
        assert stale not in page


def test_a_topics_group_frames_its_cards_and_never_fades_them():
    # Choosing High Quality or High Interest frames the group's Cards in the row's colour; a Card's fill only ever says
    # read or unread, so no Card is faded to look unread.
    script = (RESOURCES / "web" / "map.js").read_text()
    page = (RESOURCES / "web" / "map.html").read_text()
    assert "colors[RING_COLORS[group]]" in script and "inGroup(item) ? 1 :" not in script
    assert 'id="key-group" hidden' in page and 'class="k-group"' in page


@pytest.mark.parametrize(("path", "expected"), [
    ("/api/map?venue=", 400), ("/api/map?venue=iclr&venue=jmlr", 400), ("/api/map?day=1", 400),
    ("/api/map?venue=%FF", 400), ("/api/map?venue=bad%20id", 400), ("/api/map?venue=nonexistent", 404),
    ("/api/map/topic", 400), ("/api/map/topic?id=", 400), ("/api/map/topic?id=one&id=two", 400),
    ("/api/map/topic?id=t_icl&venue=iclr", 400), ("/api/map/topic?id=t_inactive", 404),
    ("/api/map/cluster?id=-1", 400), ("/api/map/cluster?id=1.0", 400), ("/api/map/cluster?id=1", 404),
])
def test_map_query_errors_are_json(server, path, expected):
    status, _, body = request(server, "GET", path)
    assert status == expected
    assert isinstance(json.loads(body)["error"], str)


def test_map_payloads_and_explore_card_deep_link(server, cards_db, monkeypatch):
    paths, settings, profile = cards_db
    monkeypatch.setattr(map_view, "local_date", lambda profile: DAY)
    status, _, body = request(server, "GET", "/api/map")
    overview = json.loads(body)
    assert status == 200
    assert set(overview) == {"has_map", "interest", "explore"}
    assert overview["has_map"] is False and overview["explore"]["clusters"] == []
    progress = {
        "coverage": {"covered": 0, "count": 0, "share": None},
        "quality": {"covered": 0, "count": 0, "share": None},
        "interest": {"covered": 0, "count": 0, "share": None, "ranked": False,
                     "reason": "the Interest model has not been validated yet"},
    }
    assert overview["interest"]["topics"] == [
        {"id": "t_icl", "name": "In-Context Learning", "count": 0, "progress": progress},
    ]
    assert overview["interest"]["ranking"] == {"ranked": False, "reason": progress["interest"]["reason"]}
    status, _, body = request(server, "GET", "/api/map/topic?id=t_icl")
    topic = json.loads(body)
    assert status == 200
    assert set(topic) == {
        "id", "name", "members", "cards", "seeds", "edges", "seed_edges", "card_edges", "root", "progress", "ranking",
        "top_fraction", "tau",
    }
    assert topic["members"] == topic["seeds"] == topic["edges"] == topic["seed_edges"] == topic["card_edges"] == []
    # Every Card of the coverage window covers, read or not.
    assert [(card["ref"], card["read"]) for card in topic["cards"]] == [(REF, False)]
    assert topic["progress"] == progress

    with Database(paths.db) as db:
        write_feedback(db, REF, read=True)
        paper_id = db.upsert_paper(SourceRecord(
            title="A journal paper with a cluster", abstract="Abstract", authors=(), paper_date=DAY,
            url="https://example.test/journal", bucket=Bucket.JOURNAL, venue="JMLR", source="fixture", source_id="j1",
        ))
        row = np.zeros(settings.embedding.dimensions)
        row[0] = 1
        db.save_embedding(paper_id, settings.embedding.space, row)
        db.set_status(paper_id, Status.EMBEDDED)
        db.insert_screening(
            paper_id=paper_id, run_date=DAY, path="explore", queue="explore.jmlr", queue_topic=None, queue_pos=1,
            gate_score=None, gate_topic_id=None, llm_model="fixture", profile_hash=profile.hash,
            output=json.loads((FIXTURES / "screen" / "suggested.json").read_text()), quality=4,
            score_capped=False, topic_id=None, suggested_topic=None, passed=True, reject_reason=None,
            tokens_in=0, tokens_cached=0, tokens_out=0, selection={"method": "coverage", "cluster_id": 3},
        )
        db.set_card_number(paper_id, 3)
        db.set_status(paper_id, Status.CARDED)
        write_feedback(db, f"{DAY}/3", read=True)
        db.replace_research_map(
            [(7, 1, 1, encode_vector(row), ["journal"], "Current cluster")], [(paper_id, 7)],
            built_on=DAY, embedding_model=settings.embedding.space, dim=len(row), papers=1,
        )

    status, _, body = request(server, "GET", "/api/map?venue=jmlr")
    cluster, = json.loads(body)["explore"]["clusters"]
    assert status == 200
    assert (cluster["id"], cluster["x"], cluster["y"], cluster["count"]) == (7, 0, 0, 1)
    status, _, body = request(server, "GET", "/api/map/cluster?id=7&venue=jmlr")
    detail = json.loads(body)
    assert status == 200
    assert detail["representative"] == {
        "id": paper_id, "title": "A journal paper with a cluster",
        "venue": "JMLR", "url": "https://example.test/journal",
    }
    assert [card["ref"] for card in detail["recent_cards"]] == [f"{DAY}/3"]
    topic = json.loads(request(server, "GET", "/api/map/topic?id=t_icl")[2])
    assert [(card["ref"], card["read"]) for card in topic["cards"]] == [(REF, True)]
    assert topic["cards"][0]["position"] is None
    assert cluster["cards"] == {"read": 1, "unread": 0}
    status, _, body = request(server, "GET", f"/api/cards?date={DAY}")
    assert status == 200
    card = next(item for item in json.loads(body)["cards"] if item["paper_id"] == paper_id)
    assert card["map_url"] == "/map?path=explore&cluster=7"
    assert request(server, "POST", "/api/map/topic?id=t_icl", body="{}", headers={
        "Origin": f"http://127.0.0.1:{server.server_port}", "Content-Type": "application/json",
        "X-PaperGlean-Token": server.token,
    })[0] == 404


def test_topic_route_draws_window_cards_with_their_read_state_and_backbone(server, cards_db, monkeypatch):
    paths, settings, _ = cards_db
    monkeypatch.setattr(map_view, "local_date", lambda profile: DAY)
    with Database(paths.db) as db:
        first_id = db.card_paper_id(REF)
        second_id = db.card_paper_id(f"{DAY}/2")
        db.conn.execute("UPDATE screenings SET topic_id = 't_icl' WHERE paper_id = ?", (second_id,))
        rows = np.zeros((2, settings.embedding.dimensions))
        rows[0, 0] = 1
        rows[1, :2] = [.8, .6]
        for paper_id, row in zip([first_id, second_id], rows, strict=True):
            db.save_embedding(paper_id, settings.embedding.space, row)
        write_feedback(db, REF, read=True)
        write_feedback(db, f"{EARLIER}/1", read=True)

    path = "/api/map/topic?id=t_icl"
    first = json.loads(request(server, "GET", path)[2])
    assert [(card["id"], card["read"]) for card in first["cards"]] == [(first_id, True), (second_id, False)]
    backbone = [{"source": first_id, "target": second_id, "similarity": pytest.approx(.8, abs=.001)}]
    assert first["card_edges"] == backbone

    with Database(paths.db) as db:
        write_feedback(db, f"{DAY}/2", read=True)
    status, _, body = request(server, "GET", path)
    assert status == 200
    updated = json.loads(body)
    assert [(card["id"], card["read"]) for card in updated["cards"]] == [(first_id, True), (second_id, True)]
    assert updated["card_edges"] == backbone


@pytest.mark.parametrize("language", ["en", "zh"])
def test_page_carries_the_profiles_output_language(cards_db, language):
    paths, settings, _ = cards_db
    paths.profile.write_text(paths.profile.read_text().replace("output_language: en", f"output_language: {language}"))
    with serve_cards(paths, settings) as server:
        status, _, page = request(server, "GET", "/card")
        assert status == 200
        assert f'<meta name="paperglean-language" content="{language}">'.encode() in page
        # A profile broken after the server started leaves the page in English; the card data reports the error.
        paths.profile.write_text("topics: [")
        status, _, page = request(server, "GET", "/card")
        assert status == 200
        assert b'<meta name="paperglean-language" content="en">' in page


def test_summary(server, cards_db, monkeypatch):
    paths, settings, _ = cards_db
    now = datetime(2026, 11, 22, 12, tzinfo=UTC)
    monkeypatch.setattr(web, "read_summary", lambda db, profile, gate_dir: read_summary(db, profile, gate_dir, now=now))
    profile_text = paths.profile.read_text()
    paths.profile.write_text("paths: {interest: false}\n" + profile_text.replace(
        "  - id: t_inactive",
        """  - id: t_empty
    name: Zero-card topic
    description: Another topic.
    seeds: [arxiv:2601.98761, arxiv:2601.98762, arxiv:2601.98763, "title: Seed four", "title: Seed five"]
  - id: t_inactive""",
    ))
    paths.gate_dir.mkdir()
    (paths.gate_dir / "t_icl.yaml").write_text(
        "topic_id: t_icl\nname: In-Context Learning\nmodel_version: fixture\n"
        "positives: {seeds: 4, feedback: 0}\nnegatives: {explicit: 0, background: 0}\n"
        "seeds: [{status: not_found}]\nmetrics: {explicit_auc: null, pool_top10: []}\n",
    )
    with Database(paths.db) as db:
        profile = load_profile(paths.profile, settings.gate)
        assert read_summary(db, profile, paths.gate_dir, now=now)["quality_alignment"] == {
            "count": 0, "mean_difference": None, "within_one": None,
        }
        write_feedback(db, REF, interest=5, quality=2)
        write_feedback(db, f"{EARLIER}/1", interest=3, quality=5)
        db.conn.execute("UPDATE feedback SET updated_at = '2026-11-14T12:00:00Z' WHERE paper_id = 1")
        db.conn.execute("UPDATE feedback SET updated_at = '2026-11-15T12:00:00Z' WHERE paper_id IN (2, 3)")
        db.conn.execute("UPDATE papers SET status = 'embedded', seed_only = (id = 2) WHERE id IN (1, 2)")
        db.conn.execute("""
            UPDATE runs SET finished_at = '2026-11-22T12:00:00Z',
                stats_json = json_set(stats_json, '$.arxiv.error', 'arXiv: HTTP 503')
            WHERE id = 3
        """)
        db.finish_run(db.start_run("ingest:fixture"))
    status, _, body = request(server, "GET", "/api/summary")
    assert status == 200
    assert json.loads(body) == {
        "user_id": "alice",
        "paths": {"interest": False, "explore": True},
        "reading": {"cards": 3, "rated": 3, "read": 0, "unread": 3, "deep_done": 0, "deep_pending": 0, "rated_last_7_days": 2},
        "topics": [
            {"id": "t_icl", "name": "In-Context Learning", "cards": 1, "rated": 1, "read": 0,
             "mean_interest": 5, "seeds_ok": 4, "seeds_missing": 1},
            {"id": "t_empty", "name": "Zero-card topic", "cards": 0, "rated": 0, "read": 0,
             "mean_interest": None, "seeds_ok": None, "seeds_missing": None},
        ],
        "other": {"cards": 2, "rated": 2, "read": 0, "mean_interest": 3},
        "quality_alignment": {"count": 2, "mean_difference": 0.5, "within_one": 0.5},
        "preferences": {"ml": {"prefer": ["Explanatory principles"], "avoid": ["Routine benchmark comparisons"]}},
        "pool": {"papers": 1, "last_run": {
            "date": str(EARLIER - timedelta(days=1)), "job": "daily", "status": "succeeded", "finished_at": "2026-11-22T12:00:00Z",
            "arxiv_error": "arXiv: HTTP 503", "feed_errors": {"arxiv": "arXiv: HTTP 503"},
        }},
        "discovery": {"map": None, "emerging": []},
    }


def test_health_distinguishes_database(server, cards_db, tmp_path):
    paths, _, _ = cards_db
    assert web._probe(server.server_port, paths.db)
    with pytest.raises(RuntimeError, match="different PaperGlean database"):
        web._probe(server.server_port, tmp_path / "different.sqlite")


def test_host_is_local_for_get_and_post(server, post_feedback):
    assert request(server, "GET", "/card", headers={"Host": f"localhost:{server.server_port}"})[0] == 200
    for host in ("example.test", "localhost", "127.0.0.1:65536"):
        assert request(server, "GET", "/card", headers={"Host": host})[0] == 403
        assert request(server, "GET", "/api/summary", headers={"Host": host})[0] == 403
        assert post_feedback({"ref": REF, "interest": 4}, Host=host)[0] == 403
    localhost = f"localhost:{server.server_port}"
    assert post_feedback({"ref": REF, "interest": 4}, Host=localhost)[0] == 403
    assert post_feedback({"ref": REF, "interest": 4}, Host=localhost, Origin=f"http://{localhost}")[0] == 200


@pytest.mark.parametrize("headers", [
    {"X-PaperGlean-Token": None},
    {"X-PaperGlean-Token": "wrong"},
    {"Origin": "http://example.test"},
    {"Content-Type": "text/plain"},
])
def test_feedback_rejects_unsafe_post(post_feedback, headers, cards_db):
    assert post_feedback({"ref": REF, "interest": 4}, **headers)[0] == 403
    paths, _, profile = cards_db
    with Database(paths.db) as db:
        assert read_cards(db, profile, DAY)["cards"][0]["feedback"] == EMPTY


def test_feedback_api_sets_and_clears_partial_fields(post_feedback, server):
    assert post_feedback({"ref": REF, "interest": 4, "quality": 2}) == (
        200, EMPTY | {"interest": 4, "quality": 2},
    )
    assert post_feedback({"ref": REF, "note": "A café note"}) == (
        200, EMPTY | {"interest": 4, "quality": 2, "note": "A café note"},
    )
    assert post_feedback({"ref": REF, "interest": 0}) == (
        200, EMPTY | {"quality": 2, "note": "A café note"},
    )
    assert post_feedback({"ref": REF, "quality": 0, "note": ""}) == (200, EMPTY)
    _, _, body = request(server, "GET", f"/api/cards?date={DAY}")
    assert json.loads(body)["cards"][0]["feedback"] == EMPTY


@pytest.mark.parametrize("fields", [
    {"interest": 6}, {"quality": -1}, {"interest": True}, {"quality": 3.0},
    {"note": None}, {"read": 1}, {"read": "yes"}, {"other": "field"}, {},
    {"deep": 1}, {"deep": "true"}, {"deep": None}, {"deep_done": 1}, {"deep_done": "true"},
    {"deep_done": None}, {"deep": False, "deep_done": True},
    {"read_at": "2026-11-22T12:00:00Z"}, {"deep_done_at": "2026-11-22T12:00:00Z"},
])
def test_feedback_api_rejects_invalid_fields(post_feedback, fields):
    status, payload = post_feedback({"ref": REF, **fields})
    assert status == 400
    assert payload["error"]


def test_feedback_api_reports_unknown_ref(post_feedback):
    status, payload = post_feedback({"ref": f"{DAY}/100", "interest": 3})
    assert status == 404
    assert "No card matches" in payload["error"]


def test_feedback_api_toggles_read_and_filters_unread(server, post_feedback):
    def unread_refs():
        _, _, body = request(server, "GET", "/api/cards?unread=1")
        return [card["ref"] for card in json.loads(body)["cards"]]

    assert unread_refs() == [REF, f"{DAY}/2", f"{EARLIER}/1"]
    status, marked = post_feedback({"ref": REF, "read": True})
    assert status == 200
    assert marked["read"] is True
    assert isinstance(marked["read_at"], str) and marked["read_at"]
    assert marked == EMPTY | {"read": True, "read_at": marked["read_at"]}
    assert unread_refs() == [f"{DAY}/2", f"{EARLIER}/1"]
    assert post_feedback({"ref": REF, "read": False}) == (200, EMPTY)
    assert unread_refs() == [REF, f"{DAY}/2", f"{EARLIER}/1"]


def test_feedback_module_preserves_omitted_values_and_validates(cards_db):
    paths, _, _ = cards_db
    with Database(paths.db) as db:
        assert write_feedback(db, REF, interest=5, note="note") == EMPTY | {"interest": 5, "note": "note"}
        saved = write_feedback(db, "1", quality=4, read=True)
        assert isinstance(saved["read_at"], str) and saved["read_at"]
        assert saved == EMPTY | {
            "interest": 5, "quality": 4, "note": "note", "read": True, "read_at": saved["read_at"],
        }
        assert write_feedback(db, REF, interest=0, quality=0, note="", read=False) == EMPTY
        with pytest.raises(CardNotFound, match="No card"):
            write_feedback(db, f"{DAY}/100", note="note")
        with pytest.raises(ValueError, match="1 to 5"):
            write_feedback(db, REF, quality=6)


def test_marking_read_or_deep_keeps_the_rating_time(cards_db, monkeypatch):
    paths, _, _ = cards_db
    first_mark = "2026-11-22T12:00:00.000001Z"
    next_mark = "2026-11-22T12:00:00.000002Z"
    monkeypatch.setattr("paperglean.feedback.utc_now", Mock(side_effect=[first_mark] + [next_mark] * 4))

    def updated_at():
        return db.conn.execute("SELECT updated_at FROM feedback WHERE paper_id = 1").fetchone()[0]

    with Database(paths.db) as db:
        assert write_feedback(db, REF, deep=True) == EMPTY | {"deep_marked_at": first_mark}
        assert updated_at() == first_mark
        assert write_feedback(db, REF, deep=True)["deep_marked_at"] == first_mark
        write_feedback(db, REF, read=True, deep=False)
        write_feedback(db, REF, read=False)
        assert updated_at() == first_mark
        write_feedback(db, REF, deep=True, quality=3)
        assert updated_at() == next_mark


def test_deep_feedback_api_sets_and_clears_mark_and_done(post_feedback, server, monkeypatch, capsys):
    mark = "2026-11-22T12:00:00.000001Z"
    done = "2026-11-22T12:00:00.000002Z"
    monkeypatch.setattr("paperglean.feedback.utc_now", Mock(side_effect=[mark] + [done] * 5))
    marked = EMPTY | {"deep_marked_at": mark}
    completed = marked | {"deep_done_at": done}

    assert post_feedback({"ref": REF, "deep": True}) == (200, marked)
    assert main(["deep-read", "done", REF]) == 0
    assert json.loads(capsys.readouterr().out) == completed
    status, _, body = request(server, "GET", f"/api/cards?date={DAY}")
    assert status == 200
    payload = json.loads(body)
    assert payload["cards"][0]["feedback"] == completed
    Draft202012Validator(
        json.loads((RESOURCES / "cards.schema.json").read_text()), format_checker=Draft202012Validator.FORMAT_CHECKER,
    ).validate(payload)
    assert post_feedback({"ref": REF, "deep": False}) == (200, EMPTY)
    assert post_feedback({"ref": REF, "deep_done": True}) == (200, EMPTY | {"deep_marked_at": done, "deep_done_at": done})
    assert post_feedback({"ref": REF, "deep_done": False}) == (200, EMPTY | {"deep_marked_at": done})
    assert post_feedback({"ref": REF, "deep": False}) == (200, EMPTY)


def test_deep_read_cli_lists_marks_by_profile_date(cards_db, capsys, monkeypatch):
    paths, _, _ = cards_db
    first = "2026-11-22T07:59:59.999999Z"
    local_start = "2026-11-22T08:00:00.000000Z"
    local_end = "2026-11-23T08:00:00.000000Z"
    paths.profile.write_text(paths.profile.read_text().replace("output_language: en", "output_language: zh"))
    monkeypatch.setattr("paperglean.feedback.utc_now", Mock(side_effect=[local_end, first, local_start, local_end]))
    monkeypatch.setattr("paperglean.config._environment", Mock(side_effect=AssertionError("credentials accessed")))
    with Database(paths.db) as db:
        db.conn.execute("UPDATE papers SET arxiv_id = '2611.12345' WHERE id = 3")
        write_feedback(db, REF, deep=True)
        write_feedback(db, f"{DAY}/2", deep=True)
        write_feedback(db, f"{EARLIER}/1", deep=True)
    assert main(["deep-read", "done", f"{EARLIER}/1"]) == 0
    assert json.loads(capsys.readouterr().out)["deep_done_at"] == local_end
    assert main(["deep-read", "list"]) == 0
    pending = json.loads(capsys.readouterr().out)
    assert [card["ref"] for card in pending] == [f"{DAY}/2", REF]
    assert [card["deep_marked_at"] for card in pending] == [first, local_end]
    assert all(card["deep_done_at"] is None for card in pending)

    assert main(["deep-read", "list", "--date", str(DAY)]) == 0
    item, = json.loads(capsys.readouterr().out)
    assert item["ref"] == f"{EARLIER}/1"
    assert item["paper_id"] == 3
    assert item["arxiv_id"] == "2611.12345"
    assert item["venue"] == "arXiv"
    assert item["date"] == str(EARLIER)
    assert item["deep_marked_at"] == local_start
    assert item["deep_done_at"] == local_end
    for field in ("title", "url", "arxiv_id", "venue", "date", "gist", "background", "idea", "result", "evidence"):
        assert item[field] in item["prompt"]
    assert item["prompt"].startswith(
        "Use the `paperglean-explainer` skill to explain this paper. Write in Simplified Chinese.\n"
        f"Get the full text with `uv run paperglean --user {paths.user_id} paper fetch {EARLIER}/1 --route ml`.\n"
        "When you give the paper its score, and whenever the score changes later, record it with "
        f"`uv run paperglean --user {paths.user_id} deep-read score {EARLIER}/1 <1-5> --reason \"<the reason, in one "
        "line>\"`; when I give my own score, record that with `--by reader`.\n"
        "When I ask to archive this paper, use the `paperglean-archiver` skill.\n\n"
    )
    assert f"Ref: {EARLIER}/1\nUser ID: {paths.user_id}\n" in item["prompt"]
    assert "Start by reading the paper itself" not in item["prompt"]
    assert f"\nContribution type: {item['classification']} ({item['profile']})\n" in item["prompt"]
    assert ("Only if, while explaining, you see that it gets the paper's main claim wrong, end the explanation with "
            "one short line after the Where to Go Next questions, `**Card check:** <what the card says> → <what the "
            "paper shows>`.\n\nCard:\n") in item["prompt"]
    assert item["prompt"].endswith(
        f"Gist: {item['gist']}\nBackground: {item['background']}\nIdea: {item['idea']}\nResult: {item['result']}\n"
        f"Evidence: {item['evidence']}\n"
    )


def test_deep_read_cli_cannot_complete_unmarked_card(cards_db, capsys):
    assert main(["deep-read", "done", REF]) == 1
    output = capsys.readouterr()
    assert "not marked for deep reading" in output.err
    assert not output.out


def test_static_assets_and_traversal(server):
    for path, media_type in (("/card", "text/html"), ("/cards.css", "text/css"), ("/cards.js", "text/javascript")):
        status, headers, body = request(server, "GET", path)
        assert status == 200
        assert headers["Content-Type"].startswith(media_type)
        assert headers["Cache-Control"] == "no-store"
        assert body
    for path in ("/../settings.yaml", "/%2e%2e/settings.yaml", "/cards.js/../cards.html", "/cards.html", "/card/"):
        assert request(server, "GET", path)[0] == 404


def test_cli_reuses_server_and_passes_requested_date(monkeypatch, capsys):
    probe = Mock(return_value=True)
    spawn = Mock()
    browser = Mock(return_value=True)
    credentials = Mock(side_effect=AssertionError("credentials accessed"))
    monkeypatch.setattr(web, "_probe", probe)
    monkeypatch.setattr(web.subprocess, "Popen", spawn)
    monkeypatch.setattr(web.webbrowser, "open", browser)
    monkeypatch.setattr("paperglean.config._environment", credentials)
    assert main(["web", "--date", str(DAY)]) == 0
    probe.assert_called_once_with(58371, user_paths().db)
    spawn.assert_not_called()
    browser.assert_called_once_with(f"http://127.0.0.1:58371/card?date={DAY}")
    assert capsys.readouterr().out == f"http://127.0.0.1:58371/card?date={DAY}\n"


def test_cli_starts_detached_server_and_prints_url_without_browser(monkeypatch, capsys):
    (user_paths().home / "bob").mkdir()
    paths = user_paths("bob")
    paths.user_settings.write_text("web:\n  port: 9071\n")
    probe = Mock(side_effect=[False, False, True])
    process = Mock()
    process.poll.return_value = None
    spawn = Mock(return_value=process)
    browser = Mock(side_effect=web.webbrowser.Error("Unavailable"))
    monkeypatch.setattr(web, "_probe", probe)
    monkeypatch.setattr(web.subprocess, "Popen", spawn)
    monkeypatch.setattr(web.webbrowser, "open", browser)
    monkeypatch.setattr(web.time, "sleep", Mock())
    assert main(["--user", "bob", "web", "--unread"]) == 0
    call = spawn.call_args
    assert call.args[0][-2:] == ["-m", "paperglean.web"]
    assert call.kwargs["start_new_session"]
    assert call.kwargs["stdin"] == web.subprocess.DEVNULL
    assert call.kwargs["stderr"] == web.subprocess.STDOUT
    assert call.kwargs["env"]["PAPERGLEAN_HOME"] == str(paths.home)
    assert call.kwargs["env"]["PAPERGLEAN_USER"] == "bob"
    assert Path(call.kwargs["stdout"].name) == paths.logs_dir / "web.log"
    assert probe.call_count == 3
    assert all(args == (9071, paths.db) for args, _ in probe.call_args_list)
    output = capsys.readouterr()
    assert output.out == "http://127.0.0.1:9071/card?unread=1\n"
    assert "Could not open a browser" in output.err


def test_cli_fails_if_port_is_occupied(monkeypatch, capsys):
    spawn = Mock()
    browser = Mock()
    monkeypatch.setattr(web, "_probe", Mock(side_effect=RuntimeError("Port 58371 is in use by another service")))
    monkeypatch.setattr(web.subprocess, "Popen", spawn)
    monkeypatch.setattr(web.webbrowser, "open", browser)
    assert main(["web"]) == 1
    assert "Port 58371 is in use by another service" in capsys.readouterr().err
    spawn.assert_not_called()
    browser.assert_not_called()


def test_idle_shutdown_counts_from_latest_request(cards_db, monkeypatch):
    paths, settings, _ = cards_db
    clock = Mock(return_value=0)
    with web.CardServer(0, paths, settings.gate, clock=clock) as instance:
        def advance():
            if clock.return_value == 0:
                assert instance.timeout == 3600
                clock.return_value = 10
                instance.touch()
                clock.return_value += 3599
            else:
                assert clock.return_value == 3609
                assert instance.timeout == 1
                clock.return_value += 1

        handle = Mock(side_effect=advance)
        monkeypatch.setattr(instance, "handle_request", handle)
        instance.serve_until_idle()
        assert clock.return_value == 3610
        assert handle.call_count == 2


def test_cards_cli_shows_the_quality_reason(cards_db, capsys):
    reason = json.loads((FIXTURES / "screen" / "suggested.json").read_text())["quality"]["reason"]
    assert main(["cards", "--date", str(DAY)]) == 0
    assert json.loads(capsys.readouterr().out)["cards"][0]["reason"] == reason
