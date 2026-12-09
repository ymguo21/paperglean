import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from random import Random

import numpy as np
import pytest

from paperglean import map_view
from paperglean.attributes.interest import STORE_VERSION, InterestModel
from paperglean.config import load_settings
from paperglean.discovery import cluster_states
from paperglean.emerging import candidates, situation_key, write_cache
from paperglean.feedback import write_feedback
from paperglean.map_view import MapCache, MapNotFound, MapView, card_backbone, project
from paperglean.models import Bucket, DecisionType, SourceRecord, Status
from paperglean.paths import user_paths
from paperglean.pipeline.coverage import interest_ranks, tier_windows, unit
from paperglean.pipeline.selection import SelectionDiversity, covering_cards, pre_read_quality
from paperglean.profile import load_profile
from paperglean.store.db import Database, encode_vector

DAY = date(2026, 12, 8)
TOPIC = "t_icl"
FIXTURES = Path(__file__).with_name("fixtures")


def save_calibration(paths, *, interest=True, explore=True):
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    paths.interest_model.write_text(json.dumps({
        "version": STORE_VERSION,
        "report": {
            "validated": interest,
            "explore_validated": explore,
            "cv_auc_within_topic": .83,
            "explore_cv_auc": .88,
            "examples": {"positive": 4, "negative": 3, "weak_negative": 5},
            "explore_examples": {"positive": 6, "negative": 4, "weak_negative": 7},
        },
    }))


def add_paper(db, settings, title, row, *, venue=None, tier=None, rating=None):
    bucket = Bucket.ARXIV if venue is None else Bucket.JOURNAL if venue == "JMLR" else Bucket.CONFERENCE
    paper_id = db.upsert_paper(SourceRecord(
        title=title, abstract="Abstract", authors=(), paper_date=DAY, url="https://example.test/paper",
        bucket=bucket, source="map-fixture", source_id=title, venue=venue, venue_year=DAY.year,
        decision_type=tier, rating_mean=rating,
    ))
    if row is not None:
        db.save_embedding(paper_id, settings.embedding.space, unit(np.asarray(row, dtype=np.float32)))
        db.set_status(paper_id, Status.EMBEDDED)
    return paper_id


def add_screening(db, paper_id, day, *, topic=None, passed=True, venue="arxiv", path="interest", rating=None, read=False):
    db.insert_screening(
        paper_id=paper_id, run_date=day, path=path, queue=f"{path}.{venue}", queue_topic=topic, queue_pos=1,
        gate_score=None, gate_topic_id=topic, llm_model="m", profile_hash="h",
        output=json.loads((FIXTURES / "screen" / "suggested.json").read_text()),
        quality=4, score_capped=False, topic_id=topic, suggested_topic=None,
        passed=passed, reject_reason=None if passed else "negative", tokens_in=0, tokens_cached=0, tokens_out=0,
        selection=None,
    )
    if passed:
        number = db.next_card_number(day)
        db.set_card_number(paper_id, number)
        if rating is not None or read:
            write_feedback(db, f"{day}/{number}", interest=rating, read=read)
    if db.get_paper(paper_id).status == Status.EMBEDDED:
        db.set_status(paper_id, Status.CARDED if passed else Status.REJECTED)


def populate_map(db, settings, profile, paths, day=DAY):
    papers = {}
    for name, row, venue, tier, rating in [
        ("Fake Seed: In-Context Induction", (1, 0, 0), None, None, None),
        ("Fake Seed for Prompt Examples", None, None, None, None),
        ("In-context induction", (1, .16, .04), None, None, None),
        ("Prompt representations", (1, .19, .06), "ICLR", DecisionType.SPOTLIGHT, 8),
        ("A theory of in-context generalization", (1, -.5, .1), None, None, None),
        ("Computational limits of prompting", (1, .24, -.4), None, None, None),
        ("Unembedded Card", None, None, None, None),
        ("Structure in reinforcement learning", (-1, .25, .1), "ICLR", DecisionType.ORAL, 9),
        ("Sparse policy optimization", (-1, .45, .25), "ICLR", DecisionType.SPOTLIGHT, 7),
        ("Optimization in high dimensions", (-1, .53, .1), "ICLR", DecisionType.UNTIERED, 6),
        ("Transfer to new tasks", (-1, .25, 0), "JMLR", None, None),
        ("Reproducible inference", (-1, -.6, -.1), "JMLR", None, None),
        ("Learning geometry", (-1, -.65, -.1), "JMLR", None, None),
        ("An unplaced journal paper", (-1, -.8, -.6), "JMLR", None, None),
        ("Poster outside Explore", (-1, .33, .1), "ICLR", DecisionType.POSTER, 5),
        ("A disabled venue", (-1, .33, .6), "NeurIPS", DecisionType.ORAL, 9),
        ("An Interest screening outside the topic", (-1, -.25, .7), "ICLR", DecisionType.ORAL, 7),
    ]:
        papers[name] = add_paper(db, settings, name, row, venue=venue, tier=tier, rating=rating)

    add_screening(db, papers["In-context induction"], day, topic=TOPIC, rating=5, read=True)
    add_screening(db, papers["Unembedded Card"], day, topic=TOPIC, read=True)
    add_screening(db, papers["Structure in reinforcement learning"], day, path="explore", venue="iclr", rating=5,
                  read=True)
    add_screening(db, papers["Transfer to new tasks"], day - timedelta(days=settings.select.window_days),
                  path="explore", venue="jmlr", rating=4, read=True)
    add_screening(db, papers["Learning geometry"], day, path="explore", venue="jmlr", passed=False)
    add_screening(db, papers["An Interest screening outside the topic"], day, venue="iclr", passed=False)
    add_screening(db, papers["Prompt representations"], day, venue="iclr", rating=4)
    add_screening(db, papers["Computational limits of prompting"], day, topic=TOPIC)

    placed = []
    for name, paper_id in papers.items():
        if name in ("Reproducible inference", "Learning geometry"):
            placed.append((paper_id, 2))
        elif name == "A disabled venue":
            placed.append((paper_id, 3))
        elif name not in ("An unplaced journal paper", "Unembedded Card", "Fake Seed for Prompt Examples"):
            placed.append((paper_id, 1))
    db.replace_research_map([
        (1, 1, sum(cluster == 1 for _, cluster in placed), encode_vector(unit(np.array([-1, .26, .1]))),
         ["optimization"], "Learning dynamics"),
        (2, 2, 2, encode_vector(unit(np.array([-1, -.65, -.1]))), ["inference", "geometry", "learning"], None),
        (3, 2, 1, encode_vector(unit(np.array([-1, .33, .6]))), ["outside"], "Disabled scope"),
    ], placed, built_on=day, embedding_model=settings.embedding.space, dim=3, papers=len(placed))
    db.finish_run(db.start_run("daily"), stats={"run_date": day.isoformat()})

    paths.gate_dir.mkdir(parents=True, exist_ok=True)
    (paths.gate_dir / f"{TOPIC}.yaml").write_text("{}")
    model_dir = paths.gate_dir / "models"
    model_dir.mkdir()
    (model_dir / "1.json").write_text(json.dumps({
        "model_version": "1", "embedding_model": settings.embedding.space,
        "topics": {TOPIC: {"coefficients": [12, 0, 0], "intercept": -7}},
    }))
    save_calibration(paths)
    outside = candidates(db, profile)
    write_cache(paths.topic_themes, {"drafts": {
        "situation": situation_key(outside, profile),
        "themes": [{"name": "Learning dynamics", "members": [card["ref"] for card in outside],
                    "relation": None, "related_topic_id": None, "reason": None}],
    }})
    return papers


@pytest.fixture
def research_map(monkeypatch):
    monkeypatch.setattr(map_view, "local_date", lambda profile: DAY)
    paths = user_paths()
    settings = load_settings(credentials=False)
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=3),
                       select=replace(settings.select, tier_step=1))
    profile = load_profile("tests/fixtures/profile_with_seeds.yaml", settings.gate)
    profile = replace(profile, quotas={**profile.quotas, "explore": {"jmlr": 1, "iclr": 2}})
    with Database(paths.db) as db:
        ids = populate_map(db, settings, profile, paths)
        yield MapView(db, settings, profile, paths), ids


def normalized_cover(universe):
    coverage = universe.coverage
    return dict(zip(universe.ids, coverage.cover / coverage.tau, strict=True))


def test_topic_nodes_use_selection_space_members_nearest_and_attributes(research_map):
    view, ids = research_map
    payload = view.topic(TOPIC)
    members = {item["id"]: item for item in payload["members"]}
    expected_members = [
        ids["In-context induction"], ids["Prompt representations"],
        ids["A theory of in-context generalization"], ids["Computational limits of prompting"],
    ]
    assert sorted(members) == sorted(expected_members)
    assert {item["id"] for item in payload["seeds"]} == {
        ids["Fake Seed: In-Context Induction"], ids["Fake Seed for Prompt Examples"],
    }
    assert next(seed for seed in payload["seeds"] if seed["id"] == ids["Fake Seed for Prompt Examples"])["position"] is None

    ctx = view.ctx
    topic_cards = [ids["In-context induction"], ids["Unembedded Card"]]
    universe = SelectionDiversity(ctx, covering={TOPIC: topic_cards}).universe(TOPIC)
    quality = pre_read_quality(ctx, universe.ids)
    interest = InterestModel.from_context(ctx).scores(universe.ids, TOPIC)
    coverage = normalized_cover(universe)
    ranks = interest_ranks({key: score.value for key, score in interest.items()}, Random(0))
    windows = tier_windows(len(members), ctx.settings.select.tier_reach, ctx.settings.select.tier_step)
    expected_edges = []
    for paper_id, scores in zip(universe.ids, universe.scores(universe.ids), strict=True):
        member = members[paper_id]
        expected_tier = next(tier for tier, end in windows.items() if ranks[paper_id] < end)
        assert member["tier"] == expected_tier
        assert member["interest"] == interest[paper_id].value
        assert member["quality"] == quality[paper_id]
        assert member["diversity"] == scores.value
        assert member["coverage"] == pytest.approx(coverage[paper_id])
        if coverage[paper_id] >= .5:
            expected_edges.append({"member": paper_id, "card": scores.nearest, "coverage": member["coverage"]})
            assert member["covering_card"] == scores.nearest
        else:
            assert member["covering_card"] is None
    assert 0 < len(expected_edges) < len(members)
    assert payload["edges"] == expected_edges
    assert all(edge["card"] in {card["id"] for card in payload["cards"]} for edge in expected_edges)
    assert [card["id"] for card in payload["cards"]] == topic_cards
    assert payload["card_edges"] == []
    anchor = next(item for item in payload["cards"] if item["id"] == ids["In-context induction"])
    assert (anchor["ref"], anchor["reader_interest"], anchor["screened_quality"]) == (f"{DAY}/1", 5, 4)
    assert anchor["covers"] == sum(edge["card"] == anchor["id"] for edge in expected_edges)
    points = {item["id"]: item["position"] for item in payload["members"] + payload["cards"] + payload["seeds"]
              if item["position"] is not None}
    assert np.asarray(list(points.values())).shape == (len(points), 2)
    assert np.allclose([points[key] for key in sorted(points)], project(universe.rows(sorted(points))))


def test_topic_progress_uses_membership_weights_and_top_fraction(research_map):
    view, _ = research_map
    payload = view.topic(TOPIC)
    overview = view.overview()["interest"]
    members = payload["members"]
    assert len(overview["topics"]) == 1
    assert overview["topics"][0]["count"] == len(members)
    assert overview["progress"] == overview["topics"][0]["progress"] == payload["progress"]

    def weighted(papers):
        return sum(item["weight"] * item["coverage"] for item in papers) / sum(item["weight"] for item in papers)

    coverage = payload["progress"]
    count = 2  # ceil(0.30 * 4)
    assert coverage["coverage"] == pytest.approx(weighted(members))
    assert coverage["quality"] == pytest.approx(weighted(sorted(members, key=lambda item: -item["quality"])[:count]))
    assert coverage["interest"] == pytest.approx(weighted(sorted(members, key=lambda item: -item["interest"])[:count]))


def test_explore_scopes_progress_per_venue_and_keeps_screened_papers(research_map):
    default_view, ids = research_map
    settings = replace(default_view.settings, select=replace(default_view.settings.select, explore_min_percentile=.2))
    view = MapView(default_view.db, settings, default_view.profile, default_view.paths)
    overview = view.overview()
    explore = overview["explore"]
    assert overview["has_map"]
    assert [item["id"] for item in explore["venues"]] == ["jmlr", "iclr"]
    jmlr = [ids[key] for key in ("Transfer to new tasks", "Reproducible inference", "Learning geometry",
                                "An unplaced journal paper")]
    iclr = [ids[key] for key in ("Structure in reinforcement learning", "Sparse policy optimization",
                                "Optimization in high dimensions")]
    assert explore["count"] == len(jmlr + iclr)
    ctx = view.ctx
    covering = [ids["In-context induction"], ids["Unembedded Card"], ids["Structure in reinforcement learning"]]
    universe = SelectionDiversity(ctx, covering={None: covering}).universe(None)
    coverage = normalized_cover(universe)
    quality = pre_read_quality(ctx, jmlr + iclr)
    interest = InterestModel.from_context(ctx).scores(jmlr + iclr)

    def average(keys, values):
        return np.mean([values[key] for key in keys])

    def expected_progress(pools):
        top_quality, top_interest, all_ids = [], [], []
        for ids in pools:
            ranks = interest_ranks({key: interest[key].value for key in ids}, Random(0))
            limit = int(np.ceil(.3 * len(ids)))
            top_quality.extend(sorted(ids, key=lambda key: -quality[key])[:limit])
            top_interest.extend(key for key in ids if ranks[key] < limit)
            all_ids.extend(ids)
        return average(top_interest, coverage), average(all_ids, coverage), average(top_quality, coverage)

    assert list(explore["progress"].values()) == pytest.approx(expected_progress([jmlr, iclr]))
    clusters = {cluster["id"]: cluster for cluster in explore["clusters"]}
    assert set(clusters) == {1, 2}
    assert clusters[1]["count"] == 4  # Three ICLR papers and the older JMLR Card.
    assert clusters[2]["count"] == 2  # Includes a rejected Explore screening.
    assert clusters[1]["emerging"]
    assert clusters[2]["label"] == "inference / geometry"
    assert clusters[1]["kind"] == cluster_states(view.db, view.profile, ctx.models)[1].kind
    cluster_ids = iclr + jmlr[:1]
    assert clusters[1]["avg_interest"] == pytest.approx(average(cluster_ids, {key: s.value for key, s in interest.items()}))
    assert clusters[1]["avg_quality"] == pytest.approx(average(cluster_ids, quality))
    assert clusters[1]["avg_coverage"] == pytest.approx(average(cluster_ids, coverage))
    diversity = dict(zip(sorted(jmlr + iclr), universe.scores(sorted(jmlr + iclr)), strict=True))
    assert clusters[1]["avg_diversity"] == pytest.approx(average(cluster_ids, {key: s.value for key, s in diversity.items()}))
    filtered = view.overview("iclr")["explore"]
    assert list(filtered["progress"].values()) == pytest.approx(expected_progress([iclr]))
    assert [(item["id"], item["count"]) for item in filtered["clusters"]] == [(1, 3), (2, 0)]
    assert [(item["x"], item["y"]) for item in filtered["clusters"]] == [(item["x"], item["y"]) for item in clusters.values()]
    detail = view.cluster(1, "iclr")
    assert detail["representative"]["id"] == iclr[0]
    assert [card["id"] for card in detail["recent_cards"]] == iclr[:1]
    assert [card["id"] for card in view.cluster(1, "jmlr")["recent_cards"]] == jmlr[:1]
    assert view.cluster(2, "iclr")["representative"] is None
    assert default_view.overview("iclr")["explore"]["count"] == 1
    assert [card["id"] for card in default_view.cluster(1, "iclr")["recent_cards"]] == iclr[:1]
    with pytest.raises(MapNotFound, match="Cluster"):
        view.cluster(3, None)
    with pytest.raises(MapNotFound, match="venue"):
        view.overview("neurips")


def test_interest_validation_is_independent_and_uses_current_auc_threshold(research_map):
    view, _ = research_map
    save_calibration(view.paths, interest=False)
    response = view.overview()
    required = view.settings.interest.min_examples
    assert response["interest"]["calibration"] == {"validated": False, "current": 4, "required": required}
    assert response["interest"]["progress"]["interest"] is None
    assert response["explore"]["calibration"]["validated"]
    assert {member["tier"] for member in view.topic(TOPIC)["members"]} == {"prior"}

    stricter = replace(view.settings, select=replace(view.settings.select, min_interest_auc=.95))
    strict_view = MapView(view.db, stricter, view.profile, view.paths)
    assert strict_view.overview()["explore"]["progress"]["interest"] is None


def test_empty_research_map_and_enabled_venues_without_papers(monkeypatch):
    monkeypatch.setattr(map_view, "local_date", lambda profile: DAY)
    paths = user_paths()
    settings = load_settings(credentials=False)
    profile = load_profile("tests/fixtures/profile_with_seeds.yaml", settings.gate)
    with Database(":memory:") as db:
        empty = MapView(db, settings, profile, paths)
        response = empty.overview()
        assert not response["has_map"]
        assert response["explore"]["enabled"]
        assert response["explore"]["clusters"] == []
        assert response["interest"]["progress"] == {"interest": None, "coverage": 0, "quality": 0}
        assert empty.topic(TOPIC)["edges"] == []
        no_paths = replace(profile, topics=(), paths={"interest": False, "explore": False})
        disabled = MapView(db, settings, no_paths, paths).overview()
        assert disabled["interest"]["topics"] == []
        assert not disabled["explore"]["enabled"]
        json.dumps(disabled, allow_nan=False)


def test_topic_with_members_but_no_covering_cards(research_map, monkeypatch):
    view, _ = research_map
    later = DAY + timedelta(days=view.settings.select.window_days + 1)
    monkeypatch.setattr(map_view, "local_date", lambda profile: later)
    result = MapView(view.db, view.settings, view.profile, view.paths).topic(TOPIC)
    assert result["members"] and result["seeds"]
    assert not result["cards"] and not result["edges"]
    assert all(item["coverage"] == 0 and item["covering_card"] is None for item in result["members"])


def test_map_read_filter_leaves_the_daily_covering_set_and_interest_scores_intact(research_map):
    view, ids = research_map
    default_cards = covering_cards(view.ctx)
    read_cards = covering_cards(view.ctx, read_only=True)
    unread = ids["Prompt representations"]
    no_feedback = ids["Computational limits of prompting"]
    cross_topic = ids["Structure in reinforcement learning"]
    assert {unread, no_feedback, cross_topic} <= set(default_cards)
    assert cross_topic in read_cards and not ({unread, no_feedback} & set(read_cards))
    assert ids["Transfer to new tasks"] not in read_cards  # The exclusive date boundary.
    before = view.topic(TOPIC)
    assert not ({unread, no_feedback, cross_topic} & {card["id"] for card in before["cards"]})

    screening = view.db.map_card_rows([unread])[unread]
    assert screening["topic_id"] is None
    write_feedback(view.db, f"{DAY}/{screening['card_no']}", read=True)
    updated = MapView(view.db, view.settings, view.profile, view.paths)
    after = updated.topic(TOPIC)
    assert unread in {card["id"] for card in after["cards"]}  # A read Card can belong by Membership.
    assert cross_topic not in {card["id"] for card in after["cards"]}
    assert covering_cards(updated.ctx) == default_cards
    assert [member["interest"] for member in after["members"]] == [member["interest"] for member in before["members"]]
    first, second = updated.selection.universe(TOPIC).rows([ids["In-context induction"], unread])
    assert after["card_edges"] == [{
        "source": ids["In-context induction"], "target": unread, "similarity": pytest.approx(first @ second),
    }]


def test_unread_cards_do_not_cover_either_map_path(research_map):
    view, _ = research_map
    for paper_id, card in view.read_cards.items():
        assert paper_id in covering_cards(view.ctx)
        write_feedback(view.db, f"{card['run_date']}/{card['card_no']}", read=False)
    updated = MapView(view.db, view.settings, view.profile, view.paths)
    overview = updated.overview()
    assert overview["interest"]["progress"]["coverage"] == overview["explore"]["progress"]["coverage"] == 0
    assert all(node["avg_coverage"] == 0 for node in overview["explore"]["clusters"])
    topic = updated.topic(TOPIC)
    assert topic["members"]
    assert topic["edges"] == topic["card_edges"] == topic["cards"] == []


def test_card_backbone_uses_maximum_similarity_and_drops_only_weak_bridges():
    angles = np.deg2rad([0, 15, 28, 110, 120, 240])
    rows = np.column_stack((np.cos(angles), np.sin(angles)))
    ids = [11, 12, 13, 14, 15, 16]
    edges = card_backbone(ids, rows)
    assert edges == card_backbone(ids, rows)
    assert {frozenset((edge["source"], edge["target"])) for edge in edges} == {
        frozenset((11, 12)), frozenset((12, 13)), frozenset((14, 15)),
    }
    for edge in edges:
        assert edge["similarity"] == pytest.approx(rows[ids.index(edge["source"])] @ rows[ids.index(edge["target"])])
    assert card_backbone([], np.empty((0, 2))) == []
    assert card_backbone([11], rows[:1]) == []
    assert card_backbone([11, 12], np.array([[1, 0], [.35, np.sqrt(1 - .35**2)]]))[0]["similarity"] == .35


def test_exact_and_landmark_projection_edge_cases_and_reproducibility():
    assert project(np.zeros((0, 3))).shape == (0, 2)
    assert project(np.ones((1, 3))).tolist() == [[0, 0]]
    assert project(np.eye(2)).tolist() == [[-.5, 0], [.5, 0]]
    assert np.array_equal(project(np.vstack([np.eye(3)[0]] * 4)), np.zeros((4, 2)))
    exact = project(np.eye(3))
    distances = np.linalg.norm(exact[:, None] - exact, axis=-1)
    assert distances[np.triu_indices(3, 1)] == pytest.approx([1, 1, 1], abs=.004)
    assert np.array_equal(exact, project(np.eye(3)))

    rows = np.repeat(np.eye(2), 415, axis=0)
    landmarks = project(rows)
    assert landmarks.shape == (len(rows), 2)
    assert np.isfinite(landmarks).all()
    assert np.array_equal(landmarks, project(rows))
    assert np.linalg.norm(landmarks[0] - landmarks[-1]) == pytest.approx(1)
    assert np.allclose(landmarks[0], landmarks[:415])


def test_cache_reuses_a_generation_and_invalidates_on_wal_model_and_local_day(monkeypatch):
    paths = user_paths()
    paths.profile.write_text((FIXTURES / "profile_with_seeds.yaml").read_text())
    today = DAY
    monkeypatch.setattr(map_view, "local_date", lambda profile: today)
    cache = MapCache(paths)
    with Database(paths.db) as db:
        start = cache.get("/api/map", None, None)
        assert cache.get("/api/map", None, None) is start
        add_paper(db, load_settings(credentials=False), "New paper", None)
        updated = cache.get("/api/map", None, None)
        assert updated is not start
        assert cache.get("/api/map", None, None) is updated
        save_calibration(paths)
        calibrated = cache.get("/api/map", None, None)
        assert calibrated["interest"]["calibration"]["validated"]
        assert calibrated is not updated
        today += timedelta(days=1)
        assert cache.get("/api/map", None, None) is not calibrated
