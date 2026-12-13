import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from jsonschema import Draft202012Validator
from openai import APIConnectionError

from paperglean.cards import read_cards
from paperglean.config import ConfigError, load_settings
from paperglean.daily import run_daily
from paperglean.discovery import (
    _LABEL_INSTRUCTIONS,
    _LABEL_SCHEMA,
    TIERS,
    cluster_states,
    discover,
    discovery_report,
    emerging_summary,
    ensure_map,
    label_clusters,
)
from paperglean.feedback import write_feedback
from paperglean.membership import MembershipModels, _TopicModel, load_models
from paperglean.models import Bucket, DecisionType, Extraction, ExtractionMethod, Screening, SourceRecord, Status
from paperglean.paths import RESOURCES
from paperglean.profile import InterestQuota, load_profile
from paperglean.store.db import Database, encode_vector
from paperglean.why import Evidence

ROOT = Path(__file__).resolve().parents[1]
DAY = date(2026, 11, 21)
DIM = 8
# Two areas (first axis vs second axis), each with three tight groups on their own extra axis.
GROUPS = {
    "a1": (0, 2, "speculative decoding draft verification"),
    "a2": (0, 3, "transformer expressivity circuits"),
    "a3": (0, 4, "positional encoding length generalization"),
    "b1": (1, 5, "protein structure folding"),
    "b2": (1, 6, "single-cell perturbation response"),
    "b3": (1, 7, "molecular property graph"),
}
OUTPUT = json.loads((ROOT / "tests/fixtures/screen/suggested.json").read_text())


def _settings(papers_per_cluster=10):
    settings = load_settings()
    return replace(
        settings,
        embedding=replace(settings.embedding, dimensions=DIM),
        discovery=replace(settings.discovery, papers_per_cluster=papers_per_cluster),
    )


def _vector(group, rng):
    area, axis, _ = GROUPS[group]
    vector = np.zeros(DIM)
    vector[area], vector[axis] = 1.0, 0.35
    return vector + rng.normal(0, 0.01, DIM)


def _add(db, settings, title, vector, *, abstract="Abstract", tier=DecisionType.ORAL):
    paper_id = db.upsert_paper(SourceRecord(
        title=title, abstract=abstract, authors=(), paper_date=DAY - timedelta(days=30),
        bucket=Bucket.CONFERENCE, venue="ICLR", venue_year=2026, decision_type=tier,
        url="https://example.test/paper", source="fixture", source_id=title,
    ))
    db.set_status(paper_id, Status.EMBEDDED)
    db.save_embedding(paper_id, settings.embedding.model, np.asarray(vector))
    return paper_id


def _pool(db, settings, per_group=20):
    rng = np.random.default_rng(0)
    groups = {}
    for group, (_, _, words) in GROUPS.items():
        groups[group] = [
            _add(db, settings, f"{words} study {group} {index}", _vector(group, rng), abstract=f"We study {words}.")
            for index in range(per_group)
        ]
    return groups


def _clusters_of(db, paper_ids):
    marks = ", ".join("?" * len(paper_ids))
    return {row[0] for row in db.conn.execute(
        f"SELECT cluster_id FROM paper_clusters WHERE paper_id IN ({marks})", paper_ids,
    )}


def _size(db, cluster):
    return db.conn.execute("SELECT COUNT(*) FROM paper_clusters WHERE cluster_id = ?", (cluster,)).fetchone()[0]


def _card(
    db, paper_id, *, path="explore", card_no, selection=None, interest=None, topic_id=None, queue_topic=None,
    run_date=DAY, read=None, deep=None, gate_score=None,
):
    queue = f"{path}.iclr"
    db.conn.execute(
        """
        INSERT INTO screenings (paper_id, run_date, path, queue, queue_topic, gate_score, llm_model, profile_hash,
                                output_json, quality, topic_id, passed, card_no, selection_json)
        VALUES (?, ?, ?, ?, ?, ?, 'fixture', 'hash', ?, 4, ?, 1, ?, ?)
        """,
        (paper_id, run_date.isoformat(), path, queue, queue_topic,
         gate_score if gate_score is not None else 0.8 if path == "interest" else None,
         json.dumps(OUTPUT), topic_id, card_no, json.dumps(selection) if selection else None),
    )
    if interest is not None or read is not None or deep is not None:
        write_feedback(db, f"{run_date}/{card_no}", interest=interest, read=read, deep=deep)


def test_research_map_clusters_groups_and_keeps_ids_and_labels_across_rebuilds():
    settings = _settings()
    with Database(":memory:") as db:
        groups = _pool(db, settings)
        stats = ensure_map(db, settings, DAY)
        assert stats["status"] == "rebuilt" and stats["papers"] == 120 and stats["clusters"] >= 6

        cluster_sets = {group: _clusters_of(db, ids) for group, ids in groups.items()}
        for group, clusters in cluster_sets.items():
            others = set().union(*(value for key, value in cluster_sets.items() if key != group))
            assert not clusters & others, f"{group} shares a cluster with another group"
        area = dict(db.conn.execute("SELECT id, area FROM clusters").fetchall())
        areas = {group: {area[cluster] for cluster in clusters} for group, clusters in cluster_sets.items()}
        assert len(areas["a1"] | areas["a2"] | areas["a3"]) == 1
        assert len(areas["b1"] | areas["b2"] | areas["b3"]) == 1
        assert areas["a1"] != areas["b1"]
        keywords = {
            keyword for cluster in cluster_sets["b2"]
            for keyword in json.loads(db.conn.execute(
                "SELECT keywords_json FROM clusters WHERE id = ?", (cluster,)).fetchone()[0])
        }
        assert {"single-cell perturbation", "perturbation response", "single-cell"} & keywords
        assert db.conn.execute("SELECT SUM(size) FROM clusters").fetchone()[0] == 120

        labeled = min(cluster_sets["a1"])
        db.conn.execute("UPDATE clusters SET label = 'Speculative decoding' WHERE id = ?", (labeled,))
        assert ensure_map(db, settings, DAY) == {"status": "current", "papers": 120, "assigned": 0}

        later = DAY + timedelta(days=settings.discovery.rebuild_days)
        assert ensure_map(db, settings, later)["status"] == "rebuilt"
        assert {row[0] for row in db.conn.execute("SELECT id FROM clusters")} == set(area)
        assert db.conn.execute("SELECT label FROM clusters WHERE id = ?", (labeled,)).fetchone()[0] == (
            "Speculative decoding"
        )
        assert {group: _clusters_of(db, ids) for group, ids in groups.items()} == cluster_sets

        new_paper = _add(db, settings, "A new decoding paper", _vector("a1", np.random.default_rng(1)))
        assert ensure_map(db, settings, later) == {"status": "current", "papers": 121, "assigned": 1}
        assert _clusters_of(db, [new_paper]) <= cluster_sets["a1"]


def test_research_map_waits_for_a_large_enough_pool():
    settings = _settings(papers_per_cluster=100)
    with Database(":memory:") as db:
        _pool(db, settings, per_group=5)
        assert ensure_map(db, settings, DAY) == {"status": "too_small", "papers": 30, "minimum": 200}
        assert db.conn.execute("SELECT COUNT(*) FROM clusters").fetchone()[0] == 0


def test_discovery_settings_are_validated(tmp_path):
    path = tmp_path / "settings.yaml"
    defaults = (RESOURCES / "settings.yaml").read_text()
    path.write_text(defaults.replace("papers_per_cluster: 150", "papers_per_cluster: 9"))
    with pytest.raises(ConfigError, match=r"discovery\.papers_per_cluster"):
        load_settings(path)
    path.write_text(defaults.replace("rebuild_days: 7", "rebuild_days: 0"))
    with pytest.raises(ConfigError, match=r"discovery\.rebuild_days"):
        load_settings(path)


@pytest.fixture
def mapped():
    settings = _settings()
    profile = load_profile(ROOT / "tests/fixtures/gate/profile.yaml", settings.gate)
    db = Database(":memory:")
    groups = _pool(db, settings)
    rng = np.random.default_rng(2)
    seeds = [_add(db, settings, f"Alpha seed {number}", _vector("a1", rng)) for number in range(2, 6)]
    ensure_map(db, settings, DAY)
    yield db, settings, profile, groups, seeds
    db.close()


def test_cluster_roles_follow_topic_seeds_and_areas(mapped):
    db, _, profile, groups, seeds = mapped
    states = cluster_states(db, profile)
    by_group = {group: {states[cluster].kind for cluster in _clusters_of(db, ids)} for group, ids in groups.items()}
    seed_clusters = _clusters_of(db, seeds)
    assert {states[cluster].kind for cluster in seed_clusters} == {"core"}
    assert all(states[cluster].seed_topics == ("t_alpha",) for cluster in seed_clusters)
    assert by_group["a2"] == by_group["a3"] == {"adjacent"}
    assert by_group["b1"] == by_group["b2"] == by_group["b3"] == {"far"}
    assert all(
        states[cluster].near_topics == ("t_alpha",)
        for group in ("a2", "a3") for cluster in _clusters_of(db, groups[group])
    )


def _hand_map(db, settings, layout, titles=None):
    """Store a research map with the given clusters: {cluster id: (area, [paper vectors])}; return member ids.

    `titles` names chosen papers by (cluster id, index), such as a seed's title.
    """
    titles = titles or {}
    members, rows, placed = {}, [], []
    for cluster_id, (area, vectors) in layout.items():
        members[cluster_id] = [
            _add(db, settings, titles.get((cluster_id, index), f"Paper {cluster_id}.{index}"), vector)
            for index, vector in enumerate(vectors)
        ]
        rows.append((cluster_id, area, len(vectors), encode_vector(np.mean(vectors, axis=0)), [], None))
        placed.extend((paper_id, cluster_id) for paper_id in members[cluster_id])
    db.replace_research_map(rows, placed, built_on=DAY, embedding_model=settings.embedding.space, dim=DIM,
                            papers=len(placed))
    return members


def _gates(settings, **axes):
    """Topic gates that score 1 on their axis at probability ~0.99 and 0 at ~0.01; 0.5 on it scores exactly 0.5."""
    return MembershipModels(model_version="v", embedding_model=settings.embedding.space, topics={
        topic: _TopicModel(10.0 * np.eye(DIM)[axis], -5.0) for topic, axis in axes.items()
    })


def _hand_layout():
    background, alpha, beta, edge = np.eye(DIM)[0], np.eye(DIM)[2], np.eye(DIM)[3], 0.5 * np.eye(DIM)[2]
    return {
        # Area 0. Core: 3 alpha and 1 beta papers of 10 (share 0.4).
        1: (0, [alpha] * 3 + [beta] + [background] * 6),
        # Adjacent: one paper exactly at probability 0.5 of 10 (0.1, above the map's 6 / 80 = 0.075).
        2: (0, [edge] + [background] * 9),
        # Area 1. Far though some papers fit: 1 of 20 (0.05) is below the map's share.
        3: (1, [beta] + [background] * 19),
        # Far: nothing fits.
        4: (1, [background] * 40),
    }


def test_cluster_kinds_follow_gate_interest_shares():
    settings = _settings()
    profile = load_profile(ROOT / "tests/fixtures/gate/profile.yaml", settings.gate)
    with Database(":memory:") as db:
        # A t_alpha seed in the far cluster: seeds no longer decide the kind once gates are trained.
        _hand_map(db, settings, _hand_layout(), titles={(3, 5): "Alpha seed 2"})

        states = cluster_states(db, profile, _gates(settings, t_alpha=2, t_beta=3))
        assert {cluster: state.kind for cluster, state in states.items()} == {
            1: "core", 2: "adjacent", 3: "far", 4: "far",
        }
        assert {cluster: state.interest_share for cluster, state in states.items()} == {
            1: 0.4, 2: 0.1, 3: 0.05, 4: 0.0,
        }
        assert states[1].topic_shares == (("t_alpha", 0.3), ("t_beta", 0.1))
        assert states[1].near_topics == ("t_alpha", "t_beta")
        assert states[2].near_topics == ("t_alpha",) and states[3].near_topics == ("t_beta",)
        assert states[4].near_topics == ()
        assert states[3].seed_topics == ("t_alpha",)

        # Without gates, or with gates from another embedding space, the seed-and-area rule applies.
        for models in (None, replace(_gates(settings, t_alpha=2), embedding_model="other-space")):
            fallback = cluster_states(db, profile, models)
            assert {cluster: state.kind for cluster, state in fallback.items()} == {
                1: "far", 2: "far", 3: "core", 4: "adjacent",
            }
            assert fallback[4].near_topics == ("t_alpha",) and fallback[4].interest_share is None


def test_scoring_the_map_is_one_pass_over_the_stored_vectors(monkeypatch):
    settings = _settings()
    profile = load_profile(ROOT / "tests/fixtures/gate/profile.yaml", settings.gate)
    with Database(":memory:") as db:
        _hand_map(db, settings, _hand_layout())
        calls = []
        original = Database.clustered_vectors
        monkeypatch.setattr(Database, "clustered_vectors", lambda self, *args: calls.append(args) or original(self, *args))
        cluster_states(db, profile, _gates(settings, t_alpha=2, t_beta=3))
        assert calls == [(settings.embedding.space, DIM)]


def test_explore_hit_rates_report_core_clusters_and_keep_older_cards_by_their_draw():
    settings = _settings()
    with Database(":memory:") as db:
        members = _hand_map(db, settings, {index: (0, [np.eye(DIM)[0]] * 10) for index in range(1, 7)})
        numbers = iter(range(1, 100))

        def card(cluster, index, kind, map_kind, interest, tier=None):
            cluster_info = {"id": cluster, "kind": kind, "near_topics": [], "liked": 0, "disliked": 0, "keywords": []}
            if map_kind is not None:
                cluster_info["map_kind"] = map_kind
            if tier is not None:
                cluster_info.update(tier=tier, interest=0.5, recent_cards=0, recent_days=14)
            _card(db, members[cluster][index], card_no=next(numbers), interest=interest, selection={
                "method": "cluster", "venue": "iclr", "neighbors": [], "cluster": cluster_info,
            })

        # Picked before `map_kind` was recorded: counted by their draw, as before.
        card(1, 0, "adjacent", None, 5)
        card(5, 0, "far", None, 1)
        # Picked since: counted by their cluster's own kind.
        card(1, 1, "adjacent", "core", 5)
        card(2, 0, "adjacent", "core", 2)
        card(3, 0, "adjacent", "adjacent", 4)
        card(6, 0, "far", "far", 5)
        # Picked by interest tier: also counted by tier, and by kind as before.
        card(1, 2, "adjacent", "core", 5, tier="high")
        card(5, 1, "far", "far", 1, tier="high")
        card(6, 1, "far", "far", 4, tier="low")
        rates = discovery_report(db)["explore_hit_rate"]["cluster"]
        assert (rates["rated"], rates["liked"]) == (9, 6)
        assert rates["core"] == {"rated": 3, "liked": 2, "hit_rate": 2 / 3}
        assert rates["adjacent"] == {"rated": 2, "liked": 2, "hit_rate": 1.0}
        assert rates["far"] == {"rated": 4, "liked": 2, "hit_rate": 0.5}
        assert sum(rates[kind]["rated"] for kind in ("core", "adjacent", "far")) == rates["rated"]
        # Cards picked before tiers are in no tier.
        assert rates["tier"] == {
            "high": {"rated": 2, "liked": 1, "hit_rate": 0.5},
            "medium": {"rated": 0, "liked": 0, "hit_rate": None},
            "low": {"rated": 1, "liked": 1, "hit_rate": 1.0},
        }


class FakeLLM:
    def __init__(self, labels):
        self.labels = iter(labels)
        self.requests = []
        self.responses = SimpleNamespace(create=self.create)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def close(self):
        pass

    def create(self, **request):
        self.requests.append(request)
        label = next(self.labels)
        if isinstance(label, Exception):
            raise label
        return SimpleNamespace(status="completed", output_text=json.dumps({"label": label}), usage=None)

    def install(self, monkeypatch):
        """Answer through the built-in Responses backend, so requests are the SDK calls it makes."""
        monkeypatch.setattr("paperglean.llm.openai_responses.OpenAI", lambda **_: self)
        return self


def test_labels_name_clusters_once_and_tolerate_failures(mapped, monkeypatch):
    db, settings, _, groups, _ = mapped
    first, second = sorted(_clusters_of(db, groups["b1"]) | _clusters_of(db, groups["b2"]))[:2]
    client = FakeLLM(["  Protein   folding ", APIConnectionError(request=httpx.Request("POST", "https://x.test"))])
    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = replace(settings, llm=replace(settings.llm, model="offline-model"), env={"LLM_API_KEY": "offline"})
    client.install(monkeypatch)

    usage = label_clusters(db, settings, [first, second, first])
    assert (usage["labeled"], usage["failed"], usage["calls"]) == (1, 1, 2)
    assert db.conn.execute("SELECT label FROM clusters WHERE id = ?", (first,)).fetchone()[0] == "Protein folding"
    assert db.conn.execute("SELECT label FROM clusters WHERE id = ?", (second,)).fetchone()[0] is None
    content = client.requests[0]["input"][1]["content"]
    assert content.startswith("Keywords: ") and content.count("\n- ") == min(8, _size(db, first))
    assert client.requests[0] == {
        "model": "offline-model",
        "input": [{"role": "developer", "content": _LABEL_INSTRUCTIONS},
                  {"role": "user", "content": content}],
        "text": {"format": {"type": "json_schema", "name": "cluster_label", "strict": True, "schema": _LABEL_SCHEMA}},
        "reasoning": {"effort": "low"},
        "store": False,
    }

    assert label_clusters(db, settings, [first]) == {
        "labeled": 0, "failed": 0, "calls": 0, "tokens_in": 0, "tokens_cached": 0, "tokens_out": 0,
    }
    monkeypatch.undo()
    no_key = label_clusters(db, replace(settings, env={}), [second])
    assert no_key["failed"] == 1 and no_key["calls"] == 0


def test_evidence_uses_topic_seeds_and_rated_cards(mapped):
    db, settings, profile, groups, seeds = mapped
    disliked = groups["a1"][0]
    _card(db, disliked, card_no=1, interest=1)
    evidence = Evidence(db, profile, settings.embedding.model, DIM)
    target = groups["a1"][1]
    nearest = evidence.nearest(target, topic="t_alpha")
    assert len(nearest) == 3
    assert {neighbor["kind"] for neighbor in nearest} <= {"seed", "rated"}
    assert {neighbor["paper_id"] for neighbor in nearest} <= set(seeds) | {disliked}
    assert all(neighbor["similarity"] > 0.9 for neighbor in nearest)
    rated = [neighbor for neighbor in evidence.nearest(disliked) if neighbor["kind"] == "rated"]
    assert not rated, "a card never lists itself"
    assert all(neighbor["kind"] == "rated" for neighbor in evidence.nearest(target, topic="t_beta"))
    assert evidence.nearest(10_000) == []


def test_cards_explain_recorded_and_older_selections(mapped):
    db, settings, profile, groups, seeds = mapped
    interest_paper, legacy_paper, explore_paper = groups["a1"][0], groups["a1"][1], groups["b1"][0]
    db.finish_run(db.start_run("daily"), stats={"run_date": DAY.isoformat()})
    _card(db, interest_paper, path="interest", card_no=1, topic_id=None, queue_topic="t_alpha", selection={
        "method": "interest", "venue": "iclr", "pool": 98,
        "topics": [{"id": "t_alpha", "score": 0.91, "rank": 2}, {"id": "t_beta", "score": 0.2, "rank": 40}],
        "neighbors": [{"kind": "seed", "paper_id": seeds[0], "title": "Alpha seed 2", "topic": "t_alpha",
                       "ref": None, "interest": None, "similarity": 0.97}],
    })
    _card(db, legacy_paper, path="interest", card_no=2, topic_id="t_alpha", queue_topic="t_alpha")
    cluster = min(_clusters_of(db, [explore_paper]))
    db.conn.execute("UPDATE clusters SET label = 'Protein folding' WHERE id = ?", (cluster,))
    _card(db, explore_paper, card_no=3, selection={
        "method": "cluster", "venue": "iclr",
        "cluster": {"id": cluster, "kind": "far", "near_topics": [], "liked": 1, "disliked": 0,
                    "keywords": ["protein structure"]},
        "neighbors": [],
    })

    cards = read_cards(db, profile, DAY)
    Draft202012Validator(json.loads((RESOURCES / "cards.schema.json").read_text())).validate(cards)
    recorded, legacy, explore = (card["why"] for card in cards["cards"])
    assert recorded["recorded"] and recorded["pool"] == 98
    assert [(topic["name"], topic["rank"]) for topic in recorded["topics"]] == [("Topic Alpha", 2), ("Topic Beta", 40)]
    assert recorded["neighbors"][0]["topic"] == "Topic Alpha"
    assert recorded["screening"] == {
        "topic_id": None, "topic": "Other", "matches": False, "reason": OUTPUT["topic"]["reason"],
        "adjacent": True, "queue_topic_id": "t_alpha", "queue_topic": "Topic Alpha", "relabeled_to": None,
    }
    assert not legacy["recorded"] and legacy["method"] == "interest"
    assert legacy["screening"]["matches"] is True and legacy["screening"]["adjacent"] is False
    assert legacy["neighbors"] and {neighbor["kind"] for neighbor in legacy["neighbors"]} == {"seed"}
    assert explore["cluster"]["label"] == "Protein folding" and explore["cluster"]["keywords"] == ["protein structure"]
    assert explore["screening"]["matches"] is None and explore["screening"]["adjacent"] is False
    assert explore["screening"]["queue_topic_id"] is None and explore["screening"]["queue_topic"] is None


def test_cards_render_the_original_coverage_and_random_records(mapped):
    db, _, profile, groups, _ = mapped
    db.finish_run(db.start_run("daily"), stats={"run_date": DAY.isoformat()})
    _card(db, groups["a1"][0], path="interest", card_no=1, topic_id="t_alpha", queue_topic="t_alpha", selection={
        "method": "coverage", "tier": None, "score": 1.6, "coverage_gain": 2.0, "fallback": False,
        "pre_quality": 0.8, "interest": 0.5, "membership": 0.9, "covered": 0, "nearest_covered": None,
        "pool": 22, "topics": [{"id": "t_alpha", "score": 0.9, "rank": None}], "neighbors": [],
    })
    _card(db, groups["b1"][0], card_no=2, selection={"method": "random", "venue": "iclr", "neighbors": []})
    cards = read_cards(db, profile, DAY)
    Draft202012Validator(json.loads((RESOURCES / "cards.schema.json").read_text())).validate(cards)
    coverage, random = [card["why"] for card in cards["cards"]]
    assert coverage["coverage"]["score"] == 1.6 and "mode" not in coverage["coverage"]
    assert random["method"] == "random" and random["coverage"] is None


def test_cards_show_a_clusters_interest_share_when_recorded(mapped):
    db, _, profile, groups, _ = mapped
    db.finish_run(db.start_run("daily"), stats={"run_date": DAY.isoformat()})
    old_paper, new_paper = groups["b1"][0], groups["a2"][0]
    old_cluster, new_cluster = min(_clusters_of(db, [old_paper])), min(_clusters_of(db, [new_paper]))
    _card(db, old_paper, card_no=1, selection={
        "method": "cluster", "venue": "iclr", "neighbors": [],
        "cluster": {"id": old_cluster, "kind": "far", "near_topics": [], "liked": 0, "disliked": 0, "keywords": []},
    })
    _card(db, new_paper, card_no=2, selection={
        "method": "cluster", "venue": "iclr", "neighbors": [],
        "cluster": {"id": new_cluster, "kind": "adjacent", "near_topics": ["t_alpha"], "liked": 1, "disliked": 0,
                    "passed_over": 2, "interest_share": 0.083, "keywords": ["transformer expressivity"],
                    "map_kind": "adjacent", "tier": "medium", "interest": 0.61, "recent_cards": 2, "recent_days": 14,
                    "run_picks": 1},
    })
    cards = read_cards(db, profile, DAY)
    Draft202012Validator(json.loads((RESOURCES / "cards.schema.json").read_text())).validate(cards)
    old, new = (card["why"] for card in cards["cards"])
    assert (old["cluster"]["interest_share"], old["cluster"]["passed_over"]) == (None, None)
    assert (new["cluster"]["interest_share"], new["cluster"]["passed_over"]) == (0.083, 2)
    # Cards picked before interest tiers have none of the tier fields.
    fields = ("tier", "interest", "recent_cards", "recent_days", "run_picks")
    assert [old["cluster"][field] for field in fields] == [None] * 5
    assert [new["cluster"][field] for field in fields] == ["medium", 0.61, 2, 14, 1]


def test_daily_records_selections_and_reports_explore_hit_rates(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = _settings()
    loaded = load_profile(ROOT / "tests/fixtures/profile_with_seeds.yaml", settings.gate)
    topic = replace(loaded.active_topics[0], interest=InterestQuota(counts={"published": 1}, venues=("iclr",)))
    profile = replace(
        loaded, topics=(topic,), paths={"interest": True, "explore": True}, quotas={"explore": {"iclr": 3}},
    )
    seed_rng = np.random.default_rng(5)

    class Embeddings:
        def embed(self, texts):
            return np.stack([_vector("a1", seed_rng) for _ in texts])

    def resolve(ref):
        kind, _, value = ref.partition(":")
        value = value.strip()
        return SourceRecord(
            title=f"Seed {value}" if kind == "arxiv" else value, abstract="Abstract", authors=(),
            paper_date=DAY - timedelta(days=400), url="https://example.test/seed", bucket=Bucket.ARXIV,
            source="fixture", source_id=value, arxiv_id=value if kind == "arxiv" else None,
        )

    def screen(paper, _extraction, _profile, _settings):
        return Screening(paper_id=paper.id, llm_model="offline", profile_hash=profile.hash, output=OUTPUT)

    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    monkeypatch.setattr(
        "paperglean.daily.extract_paper",
        lambda _db, _client, _settings, paper_id, **_: Extraction(paper_id=paper_id, method=ExtractionMethod.HTML),
    )
    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    with Database(":memory:") as db:
        _pool(db, settings)
        stats = run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=tmp_path / "gate", seed_resolver=resolve)
        assert stats["discovery"]["map"]["status"] == "rebuilt"
        assert stats["discovery"]["labels"]["labeled"] == 0

        cards = read_cards(db, profile, DAY)["cards"]
        Draft202012Validator(json.loads((RESOURCES / "cards.schema.json").read_text())).validate(
            {"date": DAY.isoformat(), "status": "done", "cards": cards})
        interest = [card["why"] for card in cards if card["path"] == "interest"]
        explore = [card["why"] for card in cards if card["path"] == "explore"]
        # Screening places every paper outside the topics; Membership decides, so the Interest card fills its slot.
        assert len(interest) == 1 and len(explore) == 3
        assert not interest[0]["screening"]["adjacent"] and interest[0]["screening"]["queue_topic_id"] == "t_icl"
        assert stats["queues"]["interest.published/t_icl"]["cards"] == 1
        assert interest[0]["recorded"] and interest[0]["method"] == "coverage" and interest[0]["topics"][0]["id"] == "t_icl"
        assert interest[0]["coverage"]["tier"] is None and interest[0]["coverage"]["nearest_covered"] is None
        assert interest[0]["topics"][0]["score"] >= 0.5 and interest[0]["pool"] >= 1
        assert interest[0]["neighbors"] and interest[0]["neighbors"][0]["kind"] == "seed"
        assert all(why["method"] == "coverage" for why in explore)
        assert stats["discovery"]["labels"]["failed"] == len({why["coverage"]["cluster_id"] for why in explore})
        states = cluster_states(db, profile, load_models(tmp_path / "gate"))
        assert all(why["coverage"]["cluster_kind"] == states[why["coverage"]["cluster_id"]].kind for why in explore)
        assert all(why["coverage"]["tier"] in TIERS for why in explore)
        assert [why["coverage"]["covered"] for why in explore] == [1, 2, 3]

        liked_ref, deep_ref, read_ref = (card["ref"] for card in cards if card["path"] == "explore")
        write_feedback(db, liked_ref, interest=5)
        report = discovery_report(db)
        assert report["map"]["papers"] >= 120 and report["map"]["clusters"] >= 6
        assert report["explore_hit_rate"]["coverage"]["rated"] == 1
        assert report["explore_hit_rate"]["coverage"]["hit_rate"] == 1.0
        assert report["explore_hit_rate"]["random"] == {"rated": 0, "liked": 0, "hit_rate": None}
        assert report["liked_cards"] == report["liked_clusters"] == 1

        # A deep mark alone is engagement. A card only marked read is no response by default, and a miss when read-only Cards are included.
        write_feedback(db, deep_ref, deep=True)
        write_feedback(db, read_ref, read=True)
        cluster = discovery_report(db)["explore_hit_rate"]["coverage"]
        assert (cluster["rated"], cluster["liked"], cluster["hit_rate"]) == (2, 2, 1.0)
        report = discovery_report(db, passed_over=True)
        cluster = report["explore_hit_rate"]["coverage"]
        assert (cluster["rated"], cluster["liked"], cluster["hit_rate"]) == (3, 2, 2 / 3)
        assert cluster["core"]["rated"] + cluster["adjacent"]["rated"] + cluster["far"]["rated"] == 3
        assert sum(entry["rated"] for entry in cluster["tier"].values()) == 3
        assert report["liked_cards"] == report["liked_clusters"] == 2


def _largest(db, papers):
    return max(_clusters_of(db, papers), key=lambda cluster: (_size(db, cluster), -cluster))


def _members(db, cluster):
    return [row[0] for row in db.conn.execute(
        "SELECT paper_id FROM paper_clusters WHERE cluster_id = ? ORDER BY paper_id", (cluster,))]


def test_discover_reports_topics_whose_liked_cards_spread_across_areas(mapped, monkeypatch, tmp_path):
    db, settings, profile, groups, _ = mapped
    earlier = DAY - timedelta(days=2)
    numbers = iter(range(1, 100))

    def rate(paper_id, interest, topic_id=None):
        _card(db, paper_id, card_no=next(numbers), interest=interest, run_date=earlier, topic_id=topic_id)

    for group in ("a2", "b1"):
        for paper_id in _members(db, _largest(db, groups[group]))[:2]:
            rate(paper_id, 5, topic_id="t_alpha")
    rate(_members(db, _largest(db, groups["b3"]))[0], 5, topic_id="t_alpha")

    client = FakeLLM(["Transformer circuits", "Protein folding", "Molecular graphs"])
    settings = replace(settings, llm=replace(settings.llm, model="offline-model"), env={"LLM_API_KEY": "offline"})
    client.install(monkeypatch)
    report = discover(db, settings, profile, today=DAY, gate_dir=tmp_path / "gate",
                      themes_path=tmp_path / "themes.json")

    # Every liked card sits under an active topic, so none is a candidate and no theme is drafted.
    assert report["emerging"] == [] and report["other_liked"] == []
    assert report["drafts"]["source"] is None and report["drafts"]["calls"] == 0
    (spread,) = report["topic_spread"]
    assert spread["topic_id"] == "t_alpha" and spread["areas"] == 2
    assert [cluster["liked"] for cluster in spread["clusters"]] == [2, 2, 1]
    assert [len(cluster["cards"]) for cluster in spread["clusters"]] == [2, 2, 1]
    # Only the spread topic's clusters are named; no request drafts themes.
    assert report["labels"] == {"labeled": 3, "failed": 0}
    assert all(cluster["label"] for cluster in spread["clusters"])
    assert {request["text"]["format"]["name"] for request in client.requests} == {"cluster_label"}


def test_discover_without_a_map(tmp_path):
    settings = _settings()
    profile = load_profile(ROOT / "tests/fixtures/gate/profile.yaml", settings.gate)
    with Database(":memory:") as db:
        report = discover(db, settings, profile, gate_dir=tmp_path / "gate", themes_path=tmp_path / "themes.json")
        assert report == {
            "map": None, "emerging": [], "topic_spread": [], "other_liked": [], "topic_health": [], "labels": None,
            "drafts": None,
        }
        assert emerging_summary(db, profile, tmp_path / "themes.json") == {"map": None, "emerging": []}
    assert not (tmp_path / "themes.json").exists()


def test_provider_outages_leave_papers_eligible_and_fail_the_run(monkeypatch, tmp_path):
    from paperglean.screen.llm import ScreeningError

    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = _settings(papers_per_cluster=1000)
    loaded = load_profile(ROOT / "tests/fixtures/profile_with_seeds.yaml", settings.gate)
    profile = replace(
        loaded, topics=(), paths={"interest": False, "explore": True}, quotas={"explore": {"iclr": 5}},
    )
    calls = []

    def screen(paper, _extraction, _profile, _settings):
        calls.append(paper.id)
        raise ScreeningError(f"Paper {paper.id} screening failed: APIConnectionError", calls=1, transient=True)

    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    monkeypatch.setattr(
        "paperglean.daily.extract_paper",
        lambda _db, _client, _settings, paper_id, **_: Extraction(paper_id=paper_id, method=ExtractionMethod.HTML),
    )
    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    with Database(":memory:") as db:
        _pool(db, settings, per_group=3)
        with pytest.raises(RuntimeError, match="failed 3 times in a row"):
            run_daily(db, settings, profile, None, DAY, gate_dir=tmp_path / "gate")
        assert len(calls) == 3
        assert db.conn.execute("SELECT COUNT(*) FROM papers WHERE status = 'screen_failed'").fetchone()[0] == 0
        run = db.conn.execute("SELECT status, error, stats_json FROM runs").fetchone()
        assert run["status"] == "failed" and "paperglean check" in run["error"]
        stats = json.loads(run["stats_json"])
        assert stats["llm_unavailable"] == 3 and stats["queues"]["explore.iclr"]["screen_failed"] == 0
