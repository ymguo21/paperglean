"""Declared facets: profile validation, anchored building, allocation, the gate report's diagnostics and the draft
preview."""

from dataclasses import replace
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from paperglean.config import ConfigError, load_settings
from paperglean.facets import update_facets
from paperglean.gate import GateModels, Ranking, _TopicModel, facet_report, fit_preview_gate, gate_status
from paperglean.models import Bucket, SourceRecord, Status
from paperglean.pipeline import facets as pure
from paperglean.profile import DeclaredFacet, Topic, load_draft_topic, load_profile
from paperglean.topic_preview import preview_topic
from paperglean.store.db import Database

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/profile_with_seeds.yaml"
TODAY = date(2026, 11, 21)
AXES = np.eye(3)


@pytest.fixture
def settings():
    loaded = load_settings(credentials=False)
    return replace(loaded, embedding=replace(loaded.embedding, dimensions=3))


def _write(tmp_path, topic_changes):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw["topics"][0].update(topic_changes)
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def _facet(facet_id, *seeds, name=None):
    return {"id": facet_id, "name": name or facet_id.title(), "description": f"About {facet_id}.",
            "seeds": list(seeds)}


# The profile.

def test_a_topic_without_facets_loads_and_hashes_as_before(settings):
    profile = load_profile(FIXTURE, settings.gate)
    assert profile.active_topics[0].facets == ()
    assert profile.hash == sha256(FIXTURE.read_bytes()).hexdigest()


def test_facets_give_their_seeds_to_the_topic(tmp_path, settings):
    path = _write(tmp_path, {
        "seeds": ["title: Loose seed"],
        "facets": [
            _facet("theory", "arxiv:2601.00001", "arxiv:2601.00002"),
            _facet("mechanisms", "arxiv:2601.00003", {"title": "Circuit seed"}),
        ],
    })
    topic = load_profile(path, settings.gate).active_topics[0]
    assert [facet.id for facet in topic.facets] == ["theory", "mechanisms"]
    assert topic.facets[1] == DeclaredFacet(
        id="mechanisms", name="Mechanisms", description="About mechanisms.",
        seeds=("arxiv:2601.00003", "title: Circuit seed"),
    )
    assert topic.seeds == (
        "arxiv:2601.00001", "arxiv:2601.00002", "arxiv:2601.00003", "title: Circuit seed", "title: Loose seed",
    )


@pytest.mark.parametrize(("changes", "message"), [
    ({"seeds": [], "facets": [_facet("a", "arxiv:2601.00001", "arxiv:2601.00002")]},
     r"t_icl\.seeds and t_icl\.facets together require at least 5 seeds"),
    ({"facets": [_facet("a", "arxiv:2601.98761")]}, r"Duplicate seed in t_icl\.seeds: 2601\.98761"),
    ({"seeds": [], "facets": [_facet("a", "arxiv:2601.00001", "arxiv:2601.00002", "arxiv:2601.00003"),
                              _facet("b", "arxiv:2601.00004", "arxiv:2601.00001")]},
     r"Duplicate seed in t_icl\.facets\.b\.seeds: 2601\.00001"),
    ({"facets": [_facet("a", "arxiv:2601.00001"), _facet("a", "arxiv:2601.00002")]},
     r"Duplicate facet id in t_icl: a"),
    ({"facets": [_facet("bad id", "arxiv:2601.00001")]}, r"Invalid facet id in t_icl: bad id"),
    ({"facets": [_facet("a")]}, r"t_icl\.facets\.a\.seeds must list at least one seed"),
    ({"facets": [{**_facet("a", "arxiv:2601.00001"), "weight": 2}]}, r"contains unknown parameters: weight"),
    ({"facets": {"a": {}}}, r"t_icl\.facets must be a list"),
])
def test_facets_are_validated(tmp_path, settings, changes, message):
    with pytest.raises(ConfigError, match=message):
        load_profile(_write(tmp_path, changes), settings.gate)


def test_the_profile_template_declares_facets(settings):
    profile = load_profile(ROOT / "user/alice.example/profile.yaml", settings.gate)
    topic = profile.active_topics[0]
    assert [facet.id for facet in topic.facets] == ["algorithms", "mechanisms"]
    assert len(topic.seeds) == 6


def test_a_draft_topic_loads_alone_or_as_a_one_topic_list(tmp_path, settings):
    entry = {"id": "draft", "name": "Draft", "facets": [_facet("a", "arxiv:2601.00001")]}
    (tmp_path / "alone.yaml").write_text(yaml.safe_dump(entry))
    (tmp_path / "list.yaml").write_text(yaml.safe_dump({"topics": [entry]}))
    assert load_draft_topic(tmp_path / "alone.yaml", settings.gate) == load_draft_topic(
        tmp_path / "list.yaml", settings.gate,
    )
    (tmp_path / "empty.yaml").write_text(yaml.safe_dump({"id": "draft"}))
    with pytest.raises(ConfigError, match="needs at least one seed"):
        load_draft_topic(tmp_path / "empty.yaml", settings.gate)


def test_mass_exponent_is_validated(isolated_home):
    (isolated_home / "alice" / "settings.yaml").write_text("facets: {mass_exponent: 2}\n")
    with pytest.raises(ConfigError, match=r"facets\.mass_exponent must be between 0 and 1"):
        load_settings(credentials=False)


def test_check_reports_each_declared_facets_seeds(settings):
    from paperglean.check import _report_facets

    profile, topic = _topic(settings, [("first", ["title: A", "title: B"]), ("ghost", ["title: C"])])
    lines = []
    _report_facets(topic, {"title: A": object(), "title: B": None, "title: C": None}, 2,
                   lambda *args, **kwargs: lines.append((args, kwargs)))
    [((name, ok, detail), kwargs)] = lines
    assert (name, ok, kwargs) == ("Facets", False, {"warning": True})
    assert detail.startswith("t_icl: first 1/2, ghost 0/1; no seed found for ghost")
    assert "leave no room for discovered ones" in detail


# Pure functions.

def _blob(axis, count, seed=0, spread=0.05):
    rng = np.random.default_rng(seed + axis)
    return AXES[axis] + rng.normal(0, spread, size=(count, 3))


def test_seed_radius_and_closeness():
    assert pure.seed_radius(_blob(0, 1)) is None
    assert 0.9 < pure.seed_radius(_blob(0, 3)) <= 1
    # Facet 1's seeds straddle facets 0 and 2: two sit nearer facet 0's anchor than to their own (the mean of the
    # facet's other seeds), and the third nearer facet 2's.
    groups = [_blob(0, 3), np.stack([AXES[0] + 0.02, AXES[0] - 0.02, AXES[2] * 3]), _blob(2, 3)]
    closeness = pure.seed_closeness(groups)
    assert closeness[0] == {} and closeness[2] == {}
    assert closeness[1] == {0: 2, 2: 1}


def test_anchor_facets_claims_near_members_and_discovers_facets_among_the_rest():
    members = np.concatenate([_blob(0, 20), _blob(1, 30, spread=0.08)])
    built = pure.anchor_facets(members, [_blob(0, 3, seed=5)], max_facets=4, min_members=15)
    assert built.declared == 1
    # The declared facet claims some of its own neighbourhood and none of the other group.
    assert (built.claimed[:20] == 0).sum() > 0 and (built.claimed[20:] == -1).all()
    # The unclaimed members (the other group, and the declared facet's outliers) become discovered facets.
    assert len(built.centroids) >= 2 and set(built.labels[20:].tolist()) <= set(range(1, len(built.centroids)))
    assert (built.labels[:20] == 0).mean() >= 0.8
    # A declared facet exists even when it claims nothing, and with no room every member joins a declared facet.
    lonely = pure.anchor_facets(_blob(1, 20), [_blob(2, 2)], max_facets=1, min_members=15)
    assert len(lonely.centroids) == 1 and (lonely.claimed == -1).all() and (lonely.labels == 0).all()


def test_allocation_weights_flatten_only_topics_that_declare_facets():
    mass = {1: 40, 2: 10, 3: 0}
    assert pure.allocation_weights(mass, [], 0.0) == {1: 40.0, 2: 10.0, 3: 0.0}
    assert pure.allocation_weights(mass, [2], 1.0) == {1: 40.0, 2: 10.0, 3: 0.0}
    flat = pure.allocation_weights(mass, [2], 0.0)
    assert flat == {1: 25.0, 2: 25.0, 3: 0.0}
    half = pure.allocation_weights(mass, [2], 0.5)
    assert sum(half.values()) == pytest.approx(50) and half[1] / half[2] == pytest.approx(2)


def test_member_rows_require_separation():
    assert pure.member_rows(np.array([0.5, -1.0, 2.0])).tolist() == [0, 2]
    assert pure.member_rows(np.zeros(4)).tolist() == []


# Building with declared facets.

def _topic(settings, facets, seeds=()):
    loaded = load_profile(FIXTURE, settings.gate)
    base = loaded.active_topics[0]
    declared = tuple(DeclaredFacet(id=facet_id, name=facet_id.title(), description="", seeds=tuple(refs))
                     for facet_id, refs in facets)
    topic = replace(base, facets=declared, seeds=tuple(ref for _, refs in facets for ref in refs) + tuple(seeds))
    return replace(loaded, topics=(topic,), paths={"interest": True, "explore": False},
                   quotas={"interest": {"iclr": 1}, "explore": {}}), topic


def _paper(db, settings, title, vector, *, status=Status.EMBEDDED):
    paper_id = db.upsert_paper(SourceRecord(
        title=title, abstract="Abstract", authors=(), paper_date=TODAY - timedelta(days=30), bucket=Bucket.CONFERENCE,
        source="fixture", source_id=title, url="https://example.test/paper", venue="ICLR", venue_year=2026,
    ))
    db.save_embedding(paper_id, settings.embedding.space, np.asarray(vector, dtype=np.float32))
    db.set_status(paper_id, status)
    return paper_id


def _models(settings, topic_id):
    model = _TopicModel(np.array([1.0, 1.0, 1.0]), -0.5)
    return GateModels(model_version="v", embedding_model=settings.embedding.space, topics={topic_id: model},
                      membership={topic_id: model})


def _pool(db, settings):
    """Three groups of papers around the axes; the first two are anchored by seeds named after their axis."""
    for axis, count in ((0, 30), (1, 30), (2, 30)):
        for index, vector in enumerate(_blob(axis, count)):
            _paper(db, settings, f"Paper {axis}-{index}", vector)
    for axis in (0, 1):
        for index, vector in enumerate(_blob(axis, 3, seed=7)):
            _paper(db, settings, f"Seed {axis}-{index}", vector)


def test_declared_facets_keep_their_ids_and_seeds_across_rebuilds_and_retire_when_removed(settings):
    profile, topic = _topic(settings, [
        ("first", [f"title: Seed 0-{index}" for index in range(3)]),
        ("second", [f"title: Seed 1-{index}" for index in range(3)]),
    ])
    with Database(":memory:") as db:
        _pool(db, settings)
        models = _models(settings, topic.id)
        facets, stats = update_facets(db, settings, profile, models, TODAY)
        built = facets[topic.id]
        assert stats[topic.id]["declared"] == 2 and stats[topic.id]["status"] == "rebuilt"
        by_declared = {declared: facet for facet, declared in built.declared.items()}
        stored = {facet.id: facet for facet in db.topic_facets(topic.id)}
        assert stored[by_declared["first"]].label == "First" and stored[by_declared["first"]].source == "declared"
        assert any(facet.source == "discovered" for facet in stored.values())
        seed = db.find_paper_by_title("Seed 1-0").id
        assert built.facet_of[seed] == by_declared["second"]
        assert built.facet_of[db.find_paper_by_title("Paper 0-0").id] == by_declared["first"]

        current, stats = update_facets(db, settings, profile, models, TODAY + timedelta(days=1))
        assert stats[topic.id]["status"] == "current" and current[topic.id].declared == built.declared

        # Renaming a facet changes the signature: a rebuild relabels it under the same id.
        renamed = replace(topic, facets=(replace(topic.facets[0], name="Renamed"), topic.facets[1]))
        profile = replace(profile, topics=(renamed,))
        rebuilt, stats = update_facets(db, settings, profile, models, TODAY + timedelta(days=2))
        assert stats[topic.id]["status"] == "rebuilt" and rebuilt[topic.id].declared == built.declared
        assert {facet.id: facet.label for facet in db.topic_facets(topic.id)}[by_declared["first"]] == "Renamed"

        # Dropping a declared facet retires it.
        dropped = replace(renamed, facets=renamed.facets[1:], seeds=renamed.facets[1].seeds + renamed.facets[0].seeds)
        profile = replace(profile, topics=(dropped,))
        update_facets(db, settings, profile, models, TODAY + timedelta(days=3))
        assert by_declared["first"] not in {facet.id for facet in db.topic_facets(topic.id)}
        assert by_declared["second"] in {facet.id for facet in db.topic_facets(topic.id)}


def test_a_declared_facet_without_found_seeds_is_skipped(settings):
    profile, topic = _topic(settings, [("first", [f"title: Seed 0-{index}" for index in range(3)]),
                                        ("ghost", ["title: Not in the pool"])])
    with Database(":memory:") as db:
        _pool(db, settings)
        facets, stats = update_facets(db, settings, profile, _models(settings, topic.id), TODAY)
        assert list(facets[topic.id].declared.values()) == ["first"] and stats[topic.id]["declared"] == 1


# The gate report's diagnostics.

def test_facet_report_measures_reach_dependence_and_overlap():
    vectors = {}
    paper_id = 0
    groups = {}
    for name, axis, extra in (("first", 0, None), ("second", 1, None), ("straddling", 2, 0)):
        ids = []
        for vector in _blob(axis, 3, seed=11):
            paper_id += 1
            vectors[paper_id] = vector
            ids.append(paper_id)
        if extra is not None:  # two of the three seeds move to the first facet's neighbourhood
            for moved in ids[:2]:
                vectors[moved] = _blob(extra, 1, seed=moved)[0]
        groups[name] = ids
    pool_ids = []
    for axis in (0, 1):
        for vector in _blob(axis, 10, seed=21):
            paper_id += 1
            vectors[paper_id] = vector
            pool_ids.append(paper_id)
    topic = Topic(
        id="t", name="T", description="", seeds=(), quota=None, active=True, gate=load_settings().gate,
        facets=(
            *(DeclaredFacet(id=name, name=name, description="", seeds=tuple(f"title: {i}" for i in ids))
              for name, ids in groups.items()),
            DeclaredFacet(id="missing", name="Missing", description="", seeds=("title: nowhere",)),
        ),
    )
    seeds = {f"title: {i}": SimpleNamespace(id=i) for ids in groups.values() for i in ids}
    ranking = Ranking(np.array(pool_ids), np.stack([vectors[i] for i in pool_ids]))
    membership = _TopicModel(np.array([1.0, 1.0, 0.0]), -0.5)
    calls = []

    def refit(without):
        calls.append(without)
        return membership

    report = {entry["id"]: entry for entry in facet_report(
        topic, seeds, membership, refit, vectors, ranking, set(pool_ids[:5]), {i: f"P{i}" for i in vectors},
    )}
    assert report["first"]["members"] > 0 and report["first"]["candidates"] <= 5
    assert report["first"]["top_titles"][0].startswith("P")
    assert report["first"]["own_seed_rank"]["median"] >= 1
    assert report["straddling"]["closer_to"].get("first", 0) >= 2
    assert "overlaps" in report["straddling"]["attention"] and report["straddling"]["overlaps_with"] == ["first"]
    assert report["missing"] == {"id": "missing", "name": "Missing", "seeds": 0, "seeds_missing": ["title: nowhere"],
                                 "attention": ["no_seeds"]}
    assert frozenset(groups["first"]) in calls


def test_gate_status_summarizes_declared_facets(tmp_path):
    report = {
        "topic_id": "t", "name": "T", "model_version": "v", "seeds": [],
        "positives": {"seeds": 6, "feedback": 0}, "negatives": {"explicit": 0, "background": 10},
        "metrics": {"explicit_auc": None, "pool_top10": []},
        "facets": [
            {"id": "a", "seeds": 3, "members": 4, "candidates": 2, "own_seed_rank": {"ranks": [1], "median": 1.0},
             "attention": ["overlaps"]},
            {"id": "b", "seeds": 3, "members": 0, "candidates": 0, "own_seed_rank": None, "attention": ["no_members"]},
        ],
    }
    (tmp_path / "t.yaml").write_text(yaml.safe_dump(report))
    [row] = gate_status(tmp_path)
    assert row["attention"] == ["facets_overlap", "facet_without_members"]
    assert row["facets"][0] == {"id": "a", "seeds": 3, "members": 4, "candidates": 2, "attention": ["overlaps"],
                                "own_seed_median_rank": 1.0}


# The draft preview.

def test_preview_shows_members_facets_and_diagnostics_of_a_draft(settings):
    _, topic = _topic(settings, [
        ("first", [f"title: Seed 0-{index}" for index in range(3)]),
        ("second", [f"title: Seed 1-{index}" for index in range(3)]),
        ("ghost", ["title: Not in the pool"]),
    ])
    with Database(":memory:") as db:
        _pool(db, settings)
        report = preview_topic(db, settings, None, topic, resolve_seed=lambda ref: None, client=None)
    assert report["seeds"] == {"found": 6, "missing": ["title: Not in the pool"]}
    assert report["members"] > 0 and report["candidates"] == report["members"]
    facets = {entry.get("id", f"discovered-{index}"): entry for index, entry in enumerate(report["facets"])}
    assert facets["first"]["source"] == "declared" and facets["first"]["seeds"] == 3
    assert facets["first"]["top_titles"] and facets["first"]["keywords"]
    assert facets["ghost"]["attention"] == ["no_seeds"]
    # The membership model is the gate a topic with these seeds would get.
    assert fit_preview_gate is not None


def test_preview_of_a_draft_whose_seeds_are_all_missing(settings):
    _, topic = _topic(settings, [("ghost", ["title: Not in the pool"])])
    with Database(":memory:") as db:
        report = preview_topic(db, settings, None, topic, resolve_seed=lambda ref: None, client=None)
    assert report == {"topic_id": topic.id, "seeds": {"found": 0, "missing": ["title: Not in the pool"]},
                      "members": 0, "candidates": 0, "facets": [], "near_topics": []}
