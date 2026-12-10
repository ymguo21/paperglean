import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from paperglean import map_view
from paperglean.attributes.base import InterestScore
from paperglean.attributes.interest import STORE_VERSION, InterestModel
from paperglean.config import load_settings
from paperglean.discovery import cluster_states
from paperglean.emerging import candidates, situation_key, write_cache
from paperglean.feedback import write_feedback
from paperglean.map_view import (
    CARD_RADIUS, MapCache, MapNotFound, MapView, canvas_scale, card_backbone, classical_mds, declutter, glyph_overlaps,
    QUALITY_PROBABILITY_MINIMUM, hang_leaves, project, quality_probabilities, rooted_tree, stress_projection, top_covered,
    top_group, tree_layout,
)
from paperglean.models import Bucket, DecisionType, SourceRecord, Status
from paperglean.paths import user_paths
from paperglean.pipeline.coverage import VenueFacts, unit
from paperglean.pipeline.selection import SelectionDiversity, covering_cards, pre_read_quality
from paperglean.select_settings import TIERS
from paperglean.profile import load_profile
from paperglean.store.db import Database, encode_vector

DAY = date(2026, 12, 8)
TOPIC = "t_icl"
FIXTURES = Path(__file__).with_name("fixtures")


def save_calibration(paths, *, interest=True, explore=True):
    """A stored validation: the Topic passes its own (AUC 0.83) or not (0.52); Explore passes or not."""
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    paths.interest_model.write_text(json.dumps({
        "version": STORE_VERSION,
        "report": {
            "explore_validated": explore,
            "cv_auc_within_topic": .83,
            "explore_cv_auc": .88,
            "examples": {"positive": 12, "negative": 4, "weak_negative": 8},
            "explore_examples": {"positive": 6, "negative": 4, "weak_negative": 7},
            "by_topic": {TOPIC: {
                "examples": {"positive": 12, "weak_negative": 8, "negative": 4}, "cv_auc": .83 if interest else .52,
                "ranked": interest, "reason": None,
            }},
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
        ("Kernel views of prompting", (1, -.3, -.35), None, None, None),
        ("Sparse attention in context", (1, .5, .45), "ICLR", DecisionType.ORAL, 8),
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




def covered_by_window(view, universe):
    """Members some Card of the window reaches tau for, computed from the rows rather than the coverage state."""
    cards = [paper_id for paper_id in covering_cards(view.ctx) if paper_id in universe.vectors]
    tau = universe.coverage.tau
    nearest = (universe.rows(universe.ids) @ universe.rows(cards).T).max(axis=1)
    return {paper_id for paper_id, value in zip(universe.ids, nearest, strict=True) if value >= tau - 1e-6}


def test_covered_set_is_every_window_card_drawn_read_or_unread(research_map):
    view, ids = research_map
    window = covering_cards(view.ctx)
    assert list(view.cards) == window
    unread = {ids["Prompt representations"], ids["Computational limits of prompting"]}
    assert unread <= set(window) and ids["Transfer to new tasks"] not in window  # The exclusive date boundary.
    payload = view.topic(TOPIC)
    cards = {card["id"]: card for card in payload["cards"]}
    own = {ids["In-context induction"]: True, ids["Unembedded Card"]: True, **dict.fromkeys(unread, False)}
    assert {key: card["read"] for key, card in cards.items() if card["in_topic"]} == own
    # A Card from elsewhere is drawn only as the nearest Card of a Member.
    assert {key for key, card in cards.items() if not card["in_topic"]} <= {edge["card"] for edge in payload["edges"]}
    assert cards[ids["In-context induction"]]["ref"] == f"{DAY}/1"
    anchor = cards[ids["In-context induction"]]
    assert (anchor["reader_interest"], anchor["screened_quality"]) == (5, 4)

    for row in view.db.map_card_rows(sorted(unread)).values():
        write_feedback(view.db, f"{row['run_date']}/{row['card_no']}", read=True)
    updated = MapView(view.db, view.settings, view.profile, view.paths).topic(TOPIC)
    assert all(card["read"] for card in updated["cards"] if card["in_topic"])
    # Marking a Card read changes its style and the Interest feedback, not what it covers.
    keys = ("id", "position", "coverage", "covered", "covering_card", "gain")
    assert [{key: item[key] for key in keys} for item in updated["members"]] == [
        {key: item[key] for key in keys} for item in payload["members"]
    ]
    assert updated["edges"] == payload["edges"] and updated["progress"]["coverage"] == payload["progress"]["coverage"]


def test_topic_nodes_hang_each_member_from_its_nearest_own_card_or_a_covering_card(research_map):
    view, ids = research_map
    payload = view.topic(TOPIC)
    ctx = view.ctx
    universe = SelectionDiversity(ctx).universe(TOPIC)
    window = set(covering_cards(ctx))
    open_members = [paper_id for paper_id in universe.ids if paper_id not in window]
    assert sorted(open_members) == sorted(ids[key] for key in (
        "A theory of in-context generalization", "Kernel views of prompting", "Sparse attention in context",
    ))
    members = {item["id"]: item for item in payload["members"]}
    assert list(members) == open_members
    assert {item["id"] for item in payload["seeds"]} == {
        ids["Fake Seed: In-Context Induction"], ids["Fake Seed for Prompt Examples"],
    }
    assert next(seed for seed in payload["seeds"] if seed["id"] == ids["Fake Seed for Prompt Examples"])["position"] is None

    tau = universe.coverage.tau
    assert payload["tau"] == tau > 0
    cards = [paper_id for paper_id in covering_cards(ctx) if paper_id in universe.vectors]
    own = np.array([paper_id in view.topic_cards[TOPIC] for paper_id in cards])
    assert own.any() and not own.all()
    similarity = universe.rows(open_members) @ universe.rows(cards).T
    covered = covered_by_window(view, universe)
    quality = pre_read_quality(ctx, open_members)
    interest = InterestModel.from_context(ctx).scores(universe.ids, TOPIC)
    gains = dict(zip(open_members, universe.scores(open_members), strict=True))
    expected_edges = []
    for row, paper_id in zip(similarity, open_members, strict=True):
        member = members[paper_id]
        # A covered Member hangs from a Card that covers it, own first; any other from its nearest own Card.
        covering = row >= tau - 1e-6
        allowed = covering & own if (covering & own).any() else covering if covering.any() else own
        index = int(np.where(allowed, row, -np.inf).argmax())
        nearest, line = cards[index], float(row[index])
        # Every Member keeps its line; it says whether the Member is covered, as only covered lines are drawn.
        expected_edges.append({"member": paper_id, "card": nearest, "similarity": pytest.approx(line),
                               "covered": paper_id in covered})
        assert (member["covering_card"], member["similarity"]) == (nearest, pytest.approx(line))
        assert member["coverage"] == pytest.approx(min(1.0, max(float(row.max()), 0) / tau))
        assert member["covered"] == (paper_id in covered)
        assert member["quality"] == quality[paper_id]
        assert member["interest"] == interest[paper_id].value
        assert member["interest_prior"] == (interest[paper_id].evidence_weight < 1)
        assert member["gain"] == gains[paper_id].value
        assert member["tier"] in TIERS  # The fixture's Interest path validates.
    # An uncovered Member, even one no Card is similar to, keeps its line in the layout.
    assert any(not edge["covered"] for edge in payload["edges"])
    assert payload["edges"] == expected_edges
    # A Card covers the Members whose visible line ends at it.
    covers = {card["id"]: card["covers"] for card in payload["cards"]}
    assert all(covers[key] == sum(edge["card"] == key and edge["covered"] for edge in expected_edges) for key in covers)

    points = {item["id"]: item["position"] for item in payload["members"] + payload["cards"] + payload["seeds"]
              if item["position"] is not None}
    drawn = sorted(points)
    expected = set(universe.ids) | {card["id"] for card in payload["cards"]} | {ids["Fake Seed: In-Context Induction"]}
    assert drawn == sorted(expected - {ids["Unembedded Card"]})
    embedded_cards = [card["id"] for card in payload["cards"] if card["position"] is not None]
    assert len(payload["card_edges"]) == len(embedded_cards) - 1
    joined = {key for edge in payload["card_edges"] for key in (edge["source"], edge["target"])}
    assert joined == set(embedded_cards)
    seed = next(seed for seed in payload["seeds"] if seed["id"] == ids["Fake Seed: In-Context Induction"])
    row = (universe.rows([seed["id"]]) @ universe.rows(cards).T)[0]
    covering = row >= tau - 1e-6
    allowed = covering & own if (covering & own).any() else covering if covering.any() else own
    index = int(np.where(allowed, row, -np.inf).argmax())
    assert payload["seed_edges"] == [{"seed": seed["id"], "card": cards[index], "similarity": pytest.approx(row[index])}]
    assert (seed["parent"], seed["similarity"]) == (cards[index], pytest.approx(row[index]))


def drawn_lines(payload):
    """Every drawn line as (one end, other end, similarity), by paper id."""
    return [(edge["source"], edge["target"], edge["similarity"]) for edge in payload["card_edges"]] + [
        (edge["card"], edge["member"], edge["similarity"]) for edge in payload["edges"]
    ] + [(edge["card"], edge["seed"], edge["similarity"]) for edge in payload["seed_edges"]]


def test_topic_lines_have_their_true_length_at_one_scale_from_the_medoid_card(research_map):
    view, ids = research_map
    payload = view.topic(TOPIC)
    universe = view._topic(TOPIC).universe
    points = {item["id"]: np.array(item["position"])
              for item in payload["members"] + payload["cards"] + payload["seeds"] if item["position"] is not None}
    lines = drawn_lines(payload)
    assert len(lines) == len(points) - 1  # A tree over every drawn paper.
    for one, other, similarity in lines:
        true = 1 - float(universe.rows([one])[0] @ universe.rows([other])[0])
        assert true == pytest.approx(1 - similarity)
        # The layout's unit is the cosine distance itself, so the common scale is 1.
        assert np.linalg.norm(points[one] - points[other]) == pytest.approx(true, rel=1e-6)
    cards = [card["id"] for card in payload["cards"] if card["position"] is not None]
    own = [card["id"] for card in payload["cards"] if card["position"] is not None and card["in_topic"]]
    rows = universe.rows(own)
    medoid = own[int(np.clip(1 - rows @ rows.T, 0, 2).sum(axis=1).argmin())]  # Among the Topic's own Cards.
    assert payload["root"] == medoid
    assert next(card for card in payload["cards"] if card["id"] == medoid)["parent"] is None
    assert all(card["parent"] in cards for card in payload["cards"] if card["id"] != medoid and card["id"] in cards)
    # The same input gives the same positions.
    again = MapView(view.db, view.settings, view.profile, view.paths).topic(TOPIC)
    assert [item["position"] for item in again["members"] + again["cards"]] == [
        item["position"] for item in payload["members"] + payload["cards"]
    ]


def test_tree_layout_without_cards_or_with_one_card():
    rows = unit(np.random.default_rng(5).normal(size=(9, 4)))
    distances = np.clip(1 - rows @ rows.T, 0, 2)
    np.fill_diagonal(distances, 0)
    start = classical_mds(rows)
    # No Card: no tree, and the papers keep their classical MDS positions.
    parents, order = rooted_tree(distances, 0, [])
    assert order == [] and (parents == -1).all()
    assert np.array_equal(tree_layout(distances, parents, order, start), start)
    # One Card: everything hangs from it at its true distance.
    parents, order = rooted_tree(distances, 1, [])
    assert order == [0]
    parents[1:] = 0
    positions = tree_layout(distances, parents, order, start)
    assert np.allclose(np.linalg.norm(positions[1:] - positions[0], axis=1), distances[0, 1:], rtol=1e-6)
    assert np.array_equal(positions, tree_layout(distances, parents, order, start))
    # Several Cards: the root is the medoid Card, and the tree is breadth-first from it.
    parents, order = rooted_tree(distances, 4, [(0, 1), (1, 2), (2, 3)])
    assert order[0] == int(distances[:4, :4].sum(axis=1).argmin())
    assert sorted(order) == [0, 1, 2, 3] and (parents[4:] == -1).all()
    # With the Topic's own Cards named, the root is their medoid.
    own = [1, 3]
    parents, order = rooted_tree(distances, 4, [(0, 1), (1, 2), (2, 3)], own)
    assert order[0] == own[int(distances[np.ix_(own, own)].sum(axis=1).argmin())] and parents[order[0]] == -1


def test_topic_without_cards_keeps_classical_positions_and_draws_no_lines(research_map, monkeypatch):
    view, _ = research_map
    later = DAY + timedelta(days=view.settings.select.window_days + 1)
    monkeypatch.setattr(map_view, "local_date", lambda profile: later)
    payload = MapView(view.db, view.settings, view.profile, view.paths).topic(TOPIC)
    universe = view._topic(TOPIC).universe
    assert not payload["cards"] and payload["root"] is None and not drawn_lines(payload)
    drawn = [item for item in payload["members"] + payload["seeds"] if item["position"] is not None]
    expected = classical_mds(universe.rows([item["id"] for item in drawn]))
    assert np.allclose([item["position"] for item in drawn], expected)


def test_topic_with_one_card_hangs_everything_from_it(research_map):
    view, ids = research_map
    only = ids["In-context induction"]
    for paper_id in list(view.cards):
        if paper_id != only:
            view.db.conn.execute("UPDATE screenings SET passed = 0, card_no = NULL WHERE paper_id = ?", (paper_id,))
    payload = MapView(view.db, view.settings, view.profile, view.paths).topic(TOPIC)
    assert [card["id"] for card in payload["cards"]] == [only] and payload["root"] == only
    assert payload["card_edges"] == []
    lines = drawn_lines(payload)
    assert {one for one, _, _ in lines} == {only}
    assert len(lines) == len(payload["members"]) + sum(seed["position"] is not None for seed in payload["seeds"])


def test_covered_shares_count_members_reaching_tau_and_the_top_by_quality_and_interest(research_map):
    view, ids = research_map
    ctx = view.ctx
    universe = SelectionDiversity(ctx).universe(TOPIC)
    members = list(universe.ids)
    covered = covered_by_window(view, universe)
    assert {ids["In-context induction"], ids["Prompt representations"]} <= covered  # Carded Members are covered.
    quality = pre_read_quality(ctx, members)
    interest = {key: score.value for key, score in InterestModel.from_context(ctx).scores(members, TOPIC).items()}
    payload = view.topic(TOPIC)
    progress = payload["progress"]
    overview = view.overview()["interest"]
    assert overview["progress"] == overview["topics"][0]["progress"] == progress
    assert overview["topics"][0]["count"] == len(members) == 6
    assert progress["coverage"] == {"covered": len(covered), "count": 6, "share": len(covered) / 6}
    for attribute, values in (("quality", quality), ("interest", interest)):
        top = whole_top(values, .3)
        found = len(top & covered)
        row = progress[attribute]
        assert (row["covered"], row["count"]) == (found, len(top)) and len(top) >= 2  # ceil(0.3 * 6), with ties
        assert isinstance(row["covered"], int) and row["share"] == found / len(top)
        # Choosing the row on the map shows its group: the Members and Cards with its flag add up to the row's count.
        flagged = {item["id"] for item in payload["members"] + payload["cards"] if item[f"high_{attribute}"]}
        assert flagged == top
    assert (progress["interest"]["ranked"], progress["interest"]["reason"]) == (True, None)

    # While the Topic does not rank by Interest, High Interest still covers its top by Interest scores, and the row
    # says why ranking is off.
    save_calibration(view.paths, interest=False)
    unranked = MapView(view.db, view.settings, view.profile, view.paths).topic(TOPIC)["progress"]["interest"]
    assert {key: unranked[key] for key in ("covered", "count", "share")} == {
        key: progress["interest"][key] for key in ("covered", "count", "share")
    }
    assert (unranked["ranked"], unranked["reason"]) == (
        False, "the Topic has a validation AUC of 0.520, under select.min_interest_auc 0.65",
    )
    assert "engaged" not in unranked and "rated" not in unranked


def whole_top(values, fraction):
    """The top `fraction` by value, the k-th value's ties included whole."""
    target = int(np.ceil(fraction * len(values) - 1e-9))
    cut = sorted(values.values(), reverse=True)[target - 1]
    return {key for key, value in values.items() if value >= cut}


def test_top_covered_includes_the_whole_tie_block_at_the_cut():
    values = {1: .9, 2: .5, 3: .5, 4: .5, 5: .1}
    # 40% of five papers is two; the three tied at 0.5 with the second join paper 1, so the top holds four.
    assert top_group(values, .4) == {1, 2, 3, 4}
    assert top_covered(values, {2}, .4) == (1, 4)
    assert top_covered(values, {1, 2, 3}, .4) == (3, 4)
    assert top_covered(values, {5}, .4) == (0, 4)
    assert top_covered({1: .9, 2: .8, 3: .5}, {2}, .4) == (1, 2)  # No tie at the cut: exactly 40%.
    assert top_covered({}, set(), .3) == (0, 0)
    assert top_covered({7: .2}, {7}, .3) == (1, 1)
    assert all(isinstance(value, int) for value in top_covered(values, {2}, .4))


def test_ranking_reasons_and_no_calibration_display(research_map):
    view, _ = research_map
    response = view.overview()
    assert response["interest"]["ranking"] == response["explore"]["ranking"] == {"ranked": True, "reason": None}
    assert "calibration" not in response["interest"] and "calibration" not in view.topic(TOPIC)
    stricter = replace(view.settings, select=replace(view.settings.select, min_interest_auc=.85))
    strict = MapView(view.db, stricter, view.profile, view.paths).overview()
    # Each Topic ranks on its own validation; the Interest path ranks when any Topic does.
    assert strict["interest"]["ranking"] == {
        "ranked": False, "reason": "no Topic has passed its own Interest validation",
    }
    assert strict["interest"]["topics"][0]["progress"]["interest"]["reason"] == (
        "the Topic has a validation AUC of 0.830, under select.min_interest_auc 0.85"
    )
    assert strict["explore"]["ranking"]["ranked"]
    assert strict["interest"]["progress"]["interest"]["ranked"] is False
    strict_topic = MapView(view.db, stricter, view.profile, view.paths).topic(TOPIC)
    assert strict_topic["ranking"]["ranked"] is False
    assert all(member["tier"] is None for member in strict_topic["members"])
    disabled = replace(view.settings, interest=replace(view.settings.interest, enabled=False))
    assert MapView(view.db, disabled, view.profile, view.paths).overview()["explore"]["ranking"] == {
        "ranked": False, "reason": "interest.enabled is false",
    }


def test_interest_prior_is_less_than_one_cards_worth_of_evidence():
    assert InterestScore(.4, .5, .99).on_prior
    assert not InterestScore(.4, .5, 1.0).on_prior


def test_explore_clusters_count_window_cards_and_mark_prior_interest(research_map):
    default_view, ids = research_map
    settings = replace(default_view.settings, select=replace(default_view.settings.select, explore_min_percentile=.2))
    view = MapView(default_view.db, settings, default_view.profile, default_view.paths)
    explore = view.overview()["explore"]
    assert [item["id"] for item in explore["venues"]] == ["jmlr", "iclr"]
    jmlr = [ids[key] for key in ("Transfer to new tasks", "Reproducible inference", "Learning geometry",
                                "An unplaced journal paper")]
    iclr = [ids[key] for key in ("Structure in reinforcement learning", "Sparse policy optimization",
                                "Optimization in high dimensions")]
    assert explore["count"] == len(jmlr + iclr)
    ctx = view.ctx
    clusters = {cluster["id"]: cluster for cluster in explore["clusters"]}
    assert set(clusters) == {1, 2}
    assert not any("area" in cluster for cluster in clusters.values())
    # Cards of the window in each Cluster, from either path: two read (one per path) and two unread Interest Cards.
    assert clusters[1]["cards"] == {"read": 2, "unread": 2}
    assert clusters[2]["cards"] == {"read": 0, "unread": 0}  # A rejected screening is not a Card.
    assert (clusters[1]["count"], clusters[2]["count"]) == (4, 2)
    assert clusters[1]["emerging"] and clusters[2]["label"] == "inference / geometry"
    assert clusters[1]["kind"] == cluster_states(view.db, view.profile, ctx.models)[1].kind
    members = iclr + jmlr[:1]
    scores = InterestModel.from_context(ctx).scores(members)
    assert clusters[1]["interest"] == pytest.approx(np.mean([scores[key].value for key in members]))
    assert clusters[1]["interest_prior"] == (np.median([scores[key].evidence_weight for key in members]) < 1)
    # The fixture's ICLR edition has 9 papers, fewer than the 20 a High Quality probability needs.
    assert (clusters[1]["quality_probability"], clusters[1]["quality_papers"]) == (None, 7)
    assert "quality" not in clusters[1]
    # A Cluster's rows: its candidates, and the papers of Explore's High Quality and High Interest groups (each
    # venue's top 30%, ties included) that fall in it.
    pools = {"jmlr": jmlr, "iclr": iclr}
    pool_ids = jmlr + iclr
    quality = pre_read_quality(ctx, pool_ids)
    interest = {key: score.value for key, score in InterestModel.from_context(ctx).scores(pool_ids).items()}
    universe = SelectionDiversity(ctx).universe(None)
    reached = {key for key, value in zip(universe.ids, universe.coverage.cover, strict=True)
               if value >= universe.coverage.tau - 1e-6} | set(covering_cards(ctx))
    group = {
        name: set().union(*(whole_top({key: values[key] for key in pool}, .3) for pool in pools.values()))
        for name, values in (("quality", quality), ("interest", interest))
    }

    def share(found):
        return {"covered": len(found & reached), "count": len(found),
                "share": len(found & reached) / len(found) if found else None}

    assert clusters[1]["coverage"] == {
        "coverage": share(set(members)),
        "quality": share(group["quality"] & set(members)),
        "interest": share(group["interest"] & set(members)),
    }
    # Summed over the Clusters, each row adds up to the top row, apart from group papers without a Cluster.
    unplaced = {ids["An unplaced journal paper"]}
    for name in ("quality", "interest"):
        top_row = explore["progress"][name]
        assert top_row["count"] == len(group[name])
        assert sum(cluster["coverage"][name]["count"] for cluster in clusters.values()) == (
            top_row["count"] - len(group[name] & unplaced)
        )
    # A Cluster holding none of a group's papers has no share in that mode, and so no ring.
    empty = {"covered": 0, "count": 0, "share": None}
    filtered_clusters = {cluster["id"]: cluster for cluster in view.overview("iclr")["explore"]["clusters"]}
    assert filtered_clusters[2]["coverage"] == dict.fromkeys(("coverage", "quality", "interest"), empty)
    assert "anchors" not in view.overview()["explore"]
    assert not {"progress", "avg_coverage", "avg_diversity"} & clusters[1].keys()

    universe = SelectionDiversity(ctx).universe(None)
    coverage = universe.coverage
    covered = {key for key, value in zip(universe.ids, coverage.cover, strict=True) if value >= coverage.tau - 1e-6}
    covered |= set(covering_cards(ctx))
    detail = view.cluster(1, None)
    assert detail["coverage"] == clusters[1]["coverage"] and "covered" not in detail
    assert "gain" not in detail  # The panel no longer shows a Cluster's mean Coverage gain.
    newest = detail["recent_cards"][0]
    assert (newest["id"], newest["read"]) == (ids["Computational limits of prompting"], False)
    assert {card["id"] for card in detail["recent_cards"]} == {
        ids["In-context induction"], ids["Prompt representations"], ids["Computational limits of prompting"],
        ids["Structure in reinforcement learning"],
    }
    assert view.cluster(1, "iclr")["representative"]["id"] == iclr[0]
    assert view.cluster(2, "iclr")["representative"] is None
    filtered = view.overview("iclr")["explore"]
    assert [(item["id"], item["count"]) for item in filtered["clusters"]] == [(1, 3), (2, 0)]
    assert [(item["x"], item["y"]) for item in filtered["clusters"]] == [(item["x"], item["y"]) for item in clusters.values()]
    centroids = np.stack([view._explore().centroids[key] for key in clusters])
    assert np.allclose([(item["x"], item["y"]) for item in clusters.values()], stress_projection(centroids))
    assert default_view.overview("iclr")["explore"]["count"] == 1
    with pytest.raises(MapNotFound, match="Cluster"):
        view.cluster(3, None)
    with pytest.raises(MapNotFound, match="venue"):
        view.overview("neurips")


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
        assert response["interest"]["progress"]["coverage"] == {"covered": 0, "count": 0, "share": None}
        assert response["interest"]["progress"]["interest"]["ranked"] is False
        assert empty.topic(TOPIC)["edges"] == []
        no_paths = replace(profile, topics=(), paths={"interest": False, "explore": False})
        disabled = MapView(db, settings, no_paths, paths).overview()
        assert disabled["interest"]["topics"] == []
        assert not disabled["explore"]["enabled"]
        json.dumps(disabled, allow_nan=False)


def test_topic_with_members_but_no_cards_in_the_window(research_map, monkeypatch):
    view, _ = research_map
    later = DAY + timedelta(days=view.settings.select.window_days + 1)
    monkeypatch.setattr(map_view, "local_date", lambda profile: later)
    result = MapView(view.db, view.settings, view.profile, view.paths).topic(TOPIC)
    assert len(result["members"]) == 6 and result["seeds"]
    assert not result["cards"] and not result["edges"]
    assert all(item["coverage"] == 0 and not item["covered"] and item["covering_card"] is None
               for item in result["members"])
    assert result["progress"]["coverage"]["share"] == 0


def test_card_backbone_is_a_minimum_spanning_tree_over_cosine_distances():
    angles = np.deg2rad([0, 15, 28, 110, 120, 250])
    rows = np.column_stack((np.cos(angles), np.sin(angles)))
    ids = [11, 12, 13, 14, 15, 16]
    edges = card_backbone(ids, rows)
    assert edges == card_backbone(ids, rows)
    # Every Card joins, including the far ones, along the shortest links.
    assert {frozenset((edge["source"], edge["target"])) for edge in edges} == {
        frozenset((11, 12)), frozenset((12, 13)), frozenset((13, 14)), frozenset((14, 15)), frozenset((11, 16)),
    }
    for edge in edges:
        assert edge["similarity"] == pytest.approx(rows[ids.index(edge["source"])] @ rows[ids.index(edge["target"])])
    assert card_backbone([], np.empty((0, 2))) == []
    assert card_backbone([11], rows[:1]) == []


def test_classical_mds_keeps_distances_without_moving_points():
    assert project(np.zeros((0, 3))).shape == (0, 2)
    assert project(np.ones((1, 3))).tolist() == [[0, 0]]
    assert project(np.eye(2)).tolist() == [[-.5, 0], [.5, 0]]
    assert np.array_equal(project(np.vstack([np.eye(3)[0]] * 4)), np.zeros((4, 2)))
    # Three orthogonal rows are an equilateral triangle, exactly.
    exact = project(np.eye(3))
    distances = np.linalg.norm(exact[:, None] - exact, axis=-1)
    assert distances[np.triu_indices(3, 1)] == pytest.approx([1, 1, 1], abs=1e-9)

    rows = unit(np.random.default_rng(3).normal(size=(40, 6)))
    rows[7] = rows[3]  # A coincident pair stays coincident: no overlap removal.
    positions = project(rows)
    assert np.array_equal(positions, project(rows)) and np.array_equal(positions, classical_mds(rows))
    assert np.allclose(positions[7], positions[3], rtol=0, atol=1e-12)
    # Torgerson: the top two axes of the double-centred squared cosine distances, up to their signs.
    squared = np.clip(1 - rows @ rows.T, 0, 2) ** 2
    np.fill_diagonal(squared, 0)
    centring = np.eye(len(rows)) - 1 / len(rows)
    values, vectors = np.linalg.eigh(-.5 * centring @ squared @ centring)
    expected = vectors[:, -2:] * np.sqrt(values[-2:])
    assert np.allclose(positions @ positions.T, expected @ expected.T)
    # Positions depend on the distances alone: any rotation of the embedding space leaves them unchanged.
    rotation = np.linalg.qr(np.random.default_rng(4).normal(size=(6, 6)))[0]
    assert np.allclose(project(rows @ rotation), positions)
    # The orientation is fixed: each axis has its largest coordinate positive.
    assert all(positions[np.abs(positions[:, axis]).argmax(), axis] > 0 for axis in range(2))

    # Explore Clusters use deterministic stress MDS, which fits the distances more closely than classical MDS.
    rows = unit(np.random.default_rng(6).normal(size=(30, 8)))
    distances = np.clip(1 - rows @ rows.T, 0, 2)
    np.fill_diagonal(distances, 0)

    def stress(points):
        shown = np.linalg.norm(points[:, None] - points, axis=-1)
        return float(((shown - distances) ** 2).sum())

    stressed = stress_projection(rows)
    assert np.array_equal(stressed, stress_projection(rows))
    assert stress(stressed) < stress(classical_mds(rows))
    assert stress_projection(np.eye(2)).tolist() == [[-.5, 0], [.5, 0]]

    rows = np.repeat(np.eye(2), 415, axis=0)
    assert np.array_equal(stress_projection(rows), project(rows))  # Landmarks above LANDMARK_THRESHOLD.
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
        assert calibrated["interest"]["ranking"]["ranked"]
        assert calibrated is not updated
        today += timedelta(days=1)
        assert cache.get("/api/map", None, None) is not calibrated


def glyph_radii(payload):
    """Each drawn paper's glyph radius in pixels as map.js draws it, by paper id."""
    radii = {card["id"]: (6 if card["in_topic"] else 5) * np.sqrt(2) for card in payload["cards"]}
    radii |= {member["id"]: 3.5 + 7.5 * member["quality"] for member in payload["members"]}
    radii |= {seed["id"]: 5.0 for seed in payload["seeds"] if seed["parent"] != seed["id"]}
    return radii


def test_topic_glyphs_overlap_only_where_a_line_is_shorter_than_its_glyphs(research_map):
    view, ids = research_map
    payload = view.topic(TOPIC)
    radii = glyph_radii(payload)
    items = {item["id"]: item for item in payload["members"] + payload["cards"] + payload["seeds"]
             if item["position"] is not None and item["id"] in radii}
    keys = sorted(items)
    positions = np.array([items[key]["position"] for key in keys])
    scale = canvas_scale(positions)
    parents = {key: items[key].get("covering_card", items[key].get("parent")) for key in keys}
    overlapping = []
    for left, right in zip(*np.triu_indices(len(keys), 1), strict=True):
        if np.linalg.norm(positions[left] - positions[right]) * scale < radii[keys[left]] + radii[keys[right]]:
            overlapping.append((keys[left], keys[right]))
    # The two near-identical prompting Cards are joined by a line about 1 px long at this scale: no turn parts them.
    assert overlapping == [(ids["In-context induction"], ids["Prompt representations"])]
    one, other = overlapping[0]
    assert parents[other] == one or parents[one] == other


def test_declutter_turns_rods_until_glyphs_part_and_keeps_every_length():
    rng = np.random.default_rng(11)
    cards = unit(rng.normal(size=(3, 6)))
    leaves = unit(np.repeat(cards, 12, axis=0) + rng.normal(scale=.35, size=(36, 6)))
    rows = np.vstack([cards, leaves])
    distances = np.clip(1 - rows @ rows.T, 0, 2)
    np.fill_diagonal(distances, 0)
    edges = [(edge["source"], edge["target"]) for edge in card_backbone([0, 1, 2], cards)]
    parents, order = rooted_tree(distances, 3, edges)
    parents[3:] = (leaves @ cards.T).argmax(axis=1)
    laid = tree_layout(distances, parents, order, classical_mds(rows))
    radii = np.array([CARD_RADIUS] * 3 + [3.5 + 7.5 * value for value in rng.uniform(size=36)])
    assert glyph_overlaps(laid, radii) > 0
    parted = declutter(laid, distances, parents, order, radii)
    assert glyph_overlaps(parted, radii) == 0
    children = np.flatnonzero(parents >= 0)
    shown = np.linalg.norm(parted[children] - parted[parents[children]], axis=1)
    assert np.allclose(shown, distances[children, parents[children]], rtol=1e-6, atol=0)
    assert np.array_equal(parted, declutter(laid, distances, parents, order, radii))
    # Only rods turn: a layout without overlaps is left as it is.
    assert np.array_equal(declutter(parted, distances, parents, order, radii * 0), parted)


def test_hang_leaves_borrows_a_card_only_when_it_covers_and_prefers_own_covering_cards():
    tau = .5
    own = np.array([True, True, False, False])
    similarity = np.array([
        [.30, .20, .45, .10],  # Covered by nothing: its nearest own Card, though a borrowed one is nearer.
        [.30, .20, .70, .10],  # Covered only by a borrowed Card: that one.
        [.55, .20, .90, .80],  # Covered by an own Card: the own one, though a borrowed Card covers it more.
        [.10, .60, .20, .95],  # Two own Cards? Only one covers: it.
    ])
    assert hang_leaves(similarity, own, tau).tolist() == [0, 2, 0, 1]
    # A Topic without its own Cards hangs uncovered leaves from their nearest Card.
    assert hang_leaves(similarity[:1], np.zeros(4, dtype=bool), tau).tolist() == [2]
    # With tau zero nothing counts as covered.
    assert hang_leaves(similarity, own, 0.0).tolist() == [0, 0, 0, 1]


def test_cards_from_elsewhere_are_drawn_only_where_they_cover_and_name_their_source(research_map):
    view, ids = research_map
    payload = view.topic(TOPIC)
    tau = payload["tau"]
    lines = {card["id"]: [edge["similarity"] for edge in payload["edges"] if edge["card"] == card["id"]]
             + [edge["similarity"] for edge in payload["seed_edges"] if edge["card"] == card["id"]]
             for card in payload["cards"]}
    for card in payload["cards"]:
        if not card["in_topic"]:
            assert lines[card["id"]] and all(value >= tau - 1e-6 for value in lines[card["id"]])
    assert {card["source"] for card in payload["cards"] if card["in_topic"]} == {"In-Context Learning"}
    # Every covered Member hangs from a Card that covers it.
    for member in payload["members"]:
        if member["covered"]:
            assert member["similarity"] >= tau - 1e-6
    # The explore Card covers no ICL Member in this fixture, so it is not drawn.
    assert ids["Structure in reinforcement learning"] not in {card["id"] for card in payload["cards"]}


def test_quality_probability_counts_calibration_conference_papers_with_an_edition_percentile():
    # An ICLR edition of 30 rated posters: percentiles (rank - 0.5) / 30, so ranks 22 to 30 reach 0.7.
    pool = [VenueFacts(paper_id, "iclr", 2026, float(paper_id), "poster") for paper_id in range(1, 31)]
    # A JMLR volume and a COLT edition without in-venue signal never count.
    pool += [VenueFacts(paper_id, "jmlr", 2026, None, None) for paper_id in range(31, 61)]
    pool += [VenueFacts(paper_id, "colt", 2026, None, None) for paper_id in range(61, 91)]
    clusters = dict.fromkeys(range(1, 31), 1) | dict.fromkeys(range(31, 91), 1)
    clusters |= {paper_id: 2 for paper_id in range(1, 11)}  # A Cluster with only 10 counted papers.
    chances = quality_probabilities(pool, clusters, .3)
    assert chances[1] == (pytest.approx(9 / 20), 20)  # Papers 11 to 30; 22 to 30 are in the top 30%.
    assert chances[2] == (None, 10)  # Fewer than QUALITY_PROBABILITY_MINIMUM: not computed.
    assert QUALITY_PROBABILITY_MINIMUM == 20
    # Every paper of the edition still sets the percentiles, even outside any Cluster.
    assert quality_probabilities(pool, {paper_id: 3 for paper_id in range(11, 31)}, .3)[3] == (pytest.approx(9 / 20), 20)


def test_topic_cards_carry_the_readers_feedback_and_the_models_interest(research_map):
    view, ids = research_map
    card = ids["Computational limits of prompting"]
    row = view.db.map_card_rows([card])[card]
    write_feedback(view.db, f"{row['run_date']}/{row['card_no']}", interest=2, quality=5, note="Check the bound")
    payload = MapView(view.db, view.settings, view.profile, view.paths).topic(TOPIC)
    cards = {item["id"]: item for item in payload["cards"]}
    rated, unrated = cards[card], cards[ids["Prompt representations"]]
    assert (rated["reader_interest"], rated["reader_quality"], rated["note"]) == (2, 5, "Check the bound")
    assert (unrated["reader_quality"], unrated["note"]) == (None, None)
    # The model's values the panel shows beside unrated controls: Interest in this Topic, and screened Quality.
    model = InterestModel.from_context(view.ctx).scores(list(cards), TOPIC)
    for key, item in cards.items():
        assert item["model_interest"] == model[key].value
        assert item["model_interest_prior"] == model[key].on_prior
        assert item["screened_quality"] == 4
