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

from paperglean.cards import print_cards, read_cards, why_line
from paperglean.config import ConfigError, load_settings
from paperglean.daily import run_daily
from paperglean.discovery import (
    _LABEL_INSTRUCTIONS,
    _LABEL_SCHEMA,
    AREA_MAX_EVIDENCE,
    AREA_SHARE,
    PASSED_OVER_WEIGHT,
    PRIORS,
    ExploreSelector,
    cluster_states,
    discover,
    discovery_report,
    emerging,
    emerging_summary,
    ensure_map,
    label_clusters,
    print_discover,
)
from paperglean.feedback import write_feedback
from paperglean.gate import GateModels, _TopicModel, load_models
from paperglean.models import Bucket, DecisionType, Extraction, ExtractionMethod, Screening, SourceRecord, Status
from paperglean.paths import RESOURCES
from paperglean.profile import load_profile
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


class MeanSampler:
    """Replace Thompson draws with posterior means and fix the adjacent-or-far coin."""

    def __init__(self, coin):
        self.coin = coin

    def betavariate(self, alpha, beta):
        return alpha / (alpha + beta)

    def random(self):
        return self.coin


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
    bundled = (RESOURCES / "settings.yaml").read_text()
    path = tmp_path / "settings.yaml"
    path.write_text(bundled.replace("adjacent_share: 0.7", "adjacent_share: 1.5"))
    with pytest.raises(ConfigError, match="adjacent_share"):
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
    return GateModels(model_version="v", embedding_model=settings.embedding.space, topics={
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


def test_posteriors_count_engaged_disliked_and_passed_over_cards_and_share_them_across_an_area():
    settings = _settings()
    profile = load_profile(ROOT / "tests/fixtures/gate/profile.yaml", settings.gate)
    gates = _gates(settings, t_alpha=2, t_beta=3)
    with Database(":memory:") as db:
        members = _hand_map(db, settings, _hand_layout())
        numbers = iter(range(1, 100))

        def card(paper_id, **feedback):
            _card(db, paper_id, card_no=next(numbers), run_date=DAY - timedelta(days=1), **feedback)

        # Core cluster 1: two liked (one by a deep mark alone), one disliked though deep-marked, two passed over.
        card(members[1][0], interest=5)
        card(members[1][1], deep=True)
        card(members[1][2], interest=2, deep=True)
        card(members[1][3], read=True)
        card(members[1][4], interest=3, read=True)
        # Not passed over: rated 3 but never marked read, and a card with no feedback.
        card(members[1][5], interest=3)
        card(members[1][6])
        # Adjacent cluster 2: one liked, one passed over.
        card(members[2][0], interest=4, read=True)
        card(members[2][1], read=True)
        # Far cluster 3, in the other area: 10 liked, 2 disliked, 4 passed over.
        for index in range(16):
            card(members[3][index], interest=5 if index < 10 else 1 if index < 12 else None, read=True)
        assert db.cluster_ratings() == {1: (2, 1, 2), 2: (1, 0, 1), 3: (10, 2, 4)}

        # With the Interest path on, Explore does not sample core cluster 1, so its cards stay out of the area.
        interest_on = replace(profile, paths={"interest": True, "explore": True})
        states = cluster_states(db, interest_on, gates)
        adjacent = states[2]
        assert (adjacent.liked, adjacent.disliked, adjacent.passed_over) == (1, 0, 1)
        assert (adjacent.area_liked, adjacent.area_disliked, adjacent.area_passed_over) == (0, 0, 0)
        assert adjacent.posterior("adjacent") == pytest.approx((2 + 1, 2 + PASSED_OVER_WEIGHT))
        # The core cluster sees the adjacent one's cards, which do not change what Explore samples.
        assert (states[1].area_liked, states[1].area_passed_over) == (1, 1)

        # With it off, Explore samples core clusters too, and cluster 1 shares its cards at full AREA_SHARE:
        # n = 2 + 1 + 0.5 * 2 = 4 observations, AREA_SHARE * n = 2 is within AREA_MAX_EVIDENCE.
        interest_off = replace(profile, paths={"interest": False, "explore": True})
        adjacent = cluster_states(db, interest_off, gates)[2]
        assert (adjacent.area_liked, adjacent.area_disliked, adjacent.area_passed_over) == (2, 1, 2)
        alpha, beta = PRIORS["adjacent"]
        assert adjacent.posterior("adjacent") == pytest.approx((
            alpha + 1 + AREA_SHARE * 2,
            beta + PASSED_OVER_WEIGHT * 1 + AREA_SHARE * (1 + PASSED_OVER_WEIGHT * 2),
        ))
        assert adjacent.posterior("adjacent") == pytest.approx((4.0, 3.5))

        # The cap binds in area 1: n = 10 + 2 + 0.5 * 4 = 14 and AREA_SHARE * n = 7, so the weight drops to
        # AREA_MAX_EVIDENCE / n and the area adds exactly AREA_MAX_EVIDENCE observations to cluster 4.
        far, busy = states[4], states[3]
        weight = AREA_MAX_EVIDENCE / 14
        assert far.posterior("far") == pytest.approx((1 + 10 * weight, 2 + 4 * weight))
        assert sum(far.posterior("far")) == pytest.approx(sum(PRIORS["far"]) + AREA_MAX_EVIDENCE)
        # A cluster's own cards always count in full.
        assert busy.posterior("far") == pytest.approx((1 + 10, 2 + 2 + PASSED_OVER_WEIGHT * 4))

        selector = ExploreSelector(db, settings, interest_on, DAY, models=gates)
        selector.rng = MeanSampler(0.0)
        papers = [db.get_paper(paper_id) for cluster in (2, 4) for paper_id in members[cluster][2:]]
        (_, info), *_ = selector.picks(papers, 1, lambda _paper: ())
        assert info == {
            "id": 2, "kind": "adjacent", "near_topics": ["t_alpha"], "liked": 1, "disliked": 0, "passed_over": 1,
            "interest_share": 0.1, "keywords": [],
        }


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


@pytest.mark.parametrize(("coin", "share", "kinds"), [(0.0, 1.0, {"adjacent"}), (0.99, 0.0, {"far"})])
def test_explore_takes_one_paper_per_cluster_and_skips_core(mapped, coin, share, kinds):
    db, settings, profile, groups, _ = mapped
    settings = replace(settings, discovery=replace(settings.discovery, adjacent_share=share))
    papers = [db.get_paper(paper_id) for ids in groups.values() for paper_id in ids]
    selector = ExploreSelector(db, settings, profile, DAY)
    selector.rng = MeanSampler(coin)
    picks = selector.picks(papers, 3, lambda _paper: ())
    assert len(picks) == 3
    assert {info["kind"] for _, info in picks} == kinds
    assert len({info["id"] for _, info in picks}) == 3
    core = {cluster for cluster, state in cluster_states(db, profile).items() if state.kind == "core"}
    outside_core = [paper for paper in papers if not _clusters_of(db, [paper.id]) & core]
    everything = ExploreSelector(db, settings, profile, DAY).picks(papers, len(papers), lambda _paper: ())
    assert 0 < len(everything) == len(outside_core) < len(papers)
    assert not {info["id"] for _, info in everything} & core


def test_explore_prefers_clusters_you_rated_highly_and_avoids_todays_clusters(mapped):
    db, settings, profile, groups, _ = mapped
    settings = replace(settings, discovery=replace(settings.discovery, adjacent_share=0.0))
    liked_cluster = max(_clusters_of(db, groups["b2"]), key=lambda cluster: (_size(db, cluster), -cluster))
    members = [row[0] for row in db.conn.execute(
        "SELECT paper_id FROM paper_clusters WHERE cluster_id = ? ORDER BY paper_id", (liked_cluster,))]
    for card_no, paper_id in enumerate(members[:3], start=1):
        _card(db, paper_id, card_no=card_no, interest=5, run_date=DAY - timedelta(days=3))
    rated = set(members[:3])
    papers = [db.get_paper(paper_id) for ids in groups.values() for paper_id in ids if paper_id not in rated]

    selector = ExploreSelector(db, settings, profile, DAY)
    selector.rng = MeanSampler(0.99)
    (first, info), *_ = selector.picks(papers, 1, lambda _paper: ())
    assert info["id"] == liked_cluster and info["liked"] == 3 and info["kind"] == "far"
    assert first.id in members

    # Once screened today, a later round starts with other clusters.
    assert liked_cluster not in selector.used - {info["id"]}
    _card(db, first.id, card_no=1)
    later = ExploreSelector(db, settings, profile, DAY)
    assert liked_cluster in later.used
    later.rng = MeanSampler(0.99)
    assert later.picks(papers, 1, lambda _paper: ())[0][1]["id"] != liked_cluster


def test_explore_orders_papers_within_a_cluster_by_tier_then_centrality(mapped):
    db, settings, profile, groups, _ = mapped
    rng = np.random.default_rng(3)
    poster = _add(db, settings, "Central poster", _vector("b3", rng) * 0 + np.eye(DIM)[1] + 0.35 * np.eye(DIM)[7],
                  tier=DecisionType.POSTER)
    ensure_map(db, settings, DAY)
    cluster = next(iter(_clusters_of(db, [poster])))
    members = [db.get_paper(row[0]) for row in db.conn.execute(
        "SELECT paper_id FROM paper_clusters WHERE cluster_id = ?", (cluster,))]
    selector = ExploreSelector(db, settings, profile, DAY)
    tiers = {DecisionType.ORAL: 0, DecisionType.POSTER: 1}
    ranked = selector._rank(cluster, members, lambda paper: (tiers[paper.decision_type],))
    assert ranked[-1].id == poster
    similarity = selector._centroid_similarity(cluster)
    orals = [paper.id for paper in ranked[:-1]]
    assert orals == sorted(orals, key=lambda paper_id: (-similarity[paper_id], paper_id))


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
        "adjacent": True, "queue_topic_id": "t_alpha", "queue_topic": "Topic Alpha",
    }
    assert not legacy["recorded"] and legacy["method"] == "interest"
    assert legacy["screening"]["matches"] is True and legacy["screening"]["adjacent"] is False
    assert legacy["neighbors"] and {neighbor["kind"] for neighbor in legacy["neighbors"]} == {"seed"}
    assert explore["cluster"]["label"] == "Protein folding" and explore["cluster"]["keywords"] == ["protein structure"]
    assert explore["screening"]["matches"] is None and explore["screening"]["adjacent"] is False
    assert explore["screening"]["queue_topic_id"] is None and explore["screening"]["queue_topic"] is None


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
                    "passed_over": 2, "interest_share": 0.083, "keywords": ["transformer expressivity"]},
    })
    cards = read_cards(db, profile, DAY)
    Draft202012Validator(json.loads((RESOURCES / "cards.schema.json").read_text())).validate(cards)
    old, new = (card["why"] for card in cards["cards"])
    assert (old["cluster"]["interest_share"], old["cluster"]["passed_over"]) == (None, None)
    assert (new["cluster"]["interest_share"], new["cluster"]["passed_over"]) == (0.083, 2)
    assert why_line(old) == f'Explore far cluster "{", ".join(old["cluster"]["keywords"][:3])}"'
    assert why_line(new) == (
        'Explore adjacent cluster "transformer expressivity" near Topic Alpha (8% of its papers fit your topics)'
    )


def test_why_line_names_the_queue_and_where_screening_placed_an_adjacent_card():
    why = {
        "method": "interest", "pool": 98, "neighbors": [], "cluster": None,
        "topics": [{"id": "t_alpha", "name": "Topic Alpha", "score": 0.9, "rank": 2}],
        "screening": {"topic_id": "t_alpha", "topic": "Topic Alpha", "matches": True, "reason": "Fits.",
                      "adjacent": False, "queue_topic_id": "t_alpha", "queue_topic": "Topic Alpha"},
    }
    assert why_line(why) == "Topic Alpha #2 of 98"
    placed = {**why["screening"], "topic_id": "t_beta", "topic": "Topic Beta", "matches": False, "adjacent": True}
    assert why_line({**why, "screening": placed}) == (
        "Topic Alpha #2 of 98; adjacent: from Topic Alpha's queue, screening placed it under Topic Beta"
    )
    outside = {**placed, "topic_id": None, "topic": "Other"}
    assert why_line({**why, "screening": outside}).endswith(
        "adjacent: from Topic Alpha's queue, screening placed it outside your topics"
    )


def test_daily_records_selections_and_reports_explore_hit_rates(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = _settings()
    loaded = load_profile(ROOT / "tests/fixtures/profile_with_seeds.yaml", settings.gate)
    profile = replace(
        loaded, topics=(loaded.active_topics[0],), paths={"interest": True, "explore": True},
        quotas={"interest": {"iclr": 1}, "explore": {"iclr": 3}},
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
        lambda _db, _client, _settings, paper_id: Extraction(paper_id=paper_id, method=ExtractionMethod.HTML),
    )
    monkeypatch.setattr("paperglean.daily.screen_paper", screen)
    with Database(":memory:") as db:
        _pool(db, settings)
        stats = run_daily(db, settings, profile, Embeddings(), DAY, gate_dir=tmp_path / "gate", seed_resolver=resolve)
        assert stats["discovery"]["map"]["status"] == "rebuilt"
        assert stats["discovery"]["labels"] == {"labeled": 0, "failed": 3}

        cards = read_cards(db, profile, DAY)["cards"]
        Draft202012Validator(json.loads((RESOURCES / "cards.schema.json").read_text())).validate(
            {"date": DAY.isoformat(), "status": "done", "cards": cards})
        interest = [card["why"] for card in cards if card["path"] == "interest"]
        explore = [card["why"] for card in cards if card["path"] == "explore"]
        # Screening places every paper outside the topics, so the Interest card is adjacent: it does not fill the
        # slot, which stops at its adjacent cap (the quota, 1) with try budget left.
        assert len(interest) == 1 and len(explore) == 3
        assert interest[0]["screening"]["adjacent"] and interest[0]["screening"]["queue_topic_id"] == "t_icl"
        assert stats["queues"]["interest.iclr/t_icl"]["adjacent"] == 1
        assert interest[0]["recorded"] and interest[0]["topics"][0]["id"] == "t_icl"
        assert interest[0]["topics"][0]["rank"] == 1 and interest[0]["pool"] == 120
        assert interest[0]["neighbors"] and interest[0]["neighbors"][0]["kind"] == "seed"
        assert all(why["method"] == "cluster" for why in explore)
        assert len({why["cluster"]["id"] for why in explore}) == 3
        # The run sorted clusters with the gates it trained, so their kinds come from interest shares.
        states = cluster_states(db, profile, load_models(tmp_path / "gate"))
        assert all(state.interest_share is not None for state in states.values())
        assert all(states[why["cluster"]["id"]].kind != "core" for why in explore)
        assert all(why["cluster"]["interest_share"] == round(states[why["cluster"]["id"]].interest_share, 3)
                   and why["cluster"]["passed_over"] == 0 for why in explore)

        print_cards(cards)
        printed = capsys.readouterr().out
        assert "Why: In-Context Learning #1 of 120" in printed
        assert printed.count("Adjacent · ") == 1
        assert printed.count("adjacent: from In-Context Learning's queue, screening placed it outside your topics") == 1

        liked_ref, deep_ref, read_ref = (card["ref"] for card in cards if card["path"] == "explore")
        write_feedback(db, liked_ref, interest=5)
        report = discovery_report(db)
        assert report["map"]["papers"] >= 120 and report["map"]["clusters"] >= 6
        assert report["explore_hit_rate"]["cluster"]["rated"] == 1
        assert report["explore_hit_rate"]["cluster"]["hit_rate"] == 1.0
        assert report["explore_hit_rate"]["random"] == {"rated": 0, "liked": 0, "hit_rate": None}
        assert report["liked_cards"] == report["liked_clusters"] == 1

        # A deep mark alone is engagement, and a card only marked read is a miss; both count as responses.
        write_feedback(db, deep_ref, deep=True)
        write_feedback(db, read_ref, read=True)
        report = discovery_report(db)
        cluster = report["explore_hit_rate"]["cluster"]
        assert (cluster["rated"], cluster["liked"], cluster["hit_rate"]) == (3, 2, 2 / 3)
        assert cluster["adjacent"]["rated"] + cluster["far"]["rated"] == 3
        assert report["liked_cards"] == report["liked_clusters"] == 2


def _largest(db, papers):
    return max(_clusters_of(db, papers), key=lambda cluster: (_size(db, cluster), -cluster))


def _members(db, cluster):
    return [row[0] for row in db.conn.execute(
        "SELECT paper_id FROM paper_clusters WHERE cluster_id = ? ORDER BY paper_id", (cluster,))]


def test_emerging_needs_two_likes_a_strong_posterior_and_no_topic_seeds(mapped):
    db, _, profile, groups, seeds = mapped
    earlier = DAY - timedelta(days=2)
    far, adjacent, core = _largest(db, groups["b2"]), _largest(db, groups["a2"]), next(iter(_clusters_of(db, seeds)))
    numbers = iter(range(1, 100))
    rate = lambda paper_id, interest: _card(db, paper_id, card_no=next(numbers), interest=interest, run_date=earlier)  # noqa: E731
    rate(_members(db, far)[0], 5)
    assert emerging(cluster_states(db, profile)) == []
    rate(_members(db, far)[1], 4)
    for paper_id in _members(db, adjacent)[:2]:
        rate(paper_id, 1)
    for paper_id in _members(db, adjacent)[2:4]:
        rate(paper_id, 5)
    core_papers = [paper_id for paper_id in _members(db, core) if paper_id not in seeds]
    for paper_id in core_papers[:3]:
        rate(paper_id, 5)
    found = {state.id: round(mean, 3) for state, mean in emerging(cluster_states(db, profile))}
    # Far: Beta(1 + 2, 2) has mean 0.6. Adjacent with two dislikes: Beta(2 + 2, 2 + 2) has mean 0.5.
    assert found == {far: 0.6}


def test_discover_reports_emerging_spread_and_other_liked(mapped, monkeypatch):
    db, settings, profile, groups, _ = mapped
    earlier = DAY - timedelta(days=2)
    far = _largest(db, groups["b2"])
    numbers = iter(range(1, 100))

    def rate(paper_id, interest, topic_id=None):
        _card(db, paper_id, card_no=next(numbers), interest=interest, run_date=earlier, topic_id=topic_id)

    for paper_id in _members(db, far)[:2]:
        rate(paper_id, 5)
    lonely = _largest(db, groups["b3"])
    rate(_members(db, lonely)[0], 4)
    core = next(iter(_clusters_of(db, mapped[4])))
    rate(next(paper for paper in _members(db, core) if paper not in mapped[4]), 5)
    for group in ("a2", "b1"):
        for paper_id in _members(db, _largest(db, groups[group]))[:2]:
            rate(paper_id, 5, topic_id="t_alpha")
    db.conn.execute("UPDATE clusters SET label = 'Perturbation response' WHERE id = ?", (far,))

    client = FakeLLM(["Graph property prediction", "Transformer circuits", "Protein folding"])
    settings = replace(settings, llm=replace(settings.llm, model="offline-model"), env={"LLM_API_KEY": "offline"})
    client.install(monkeypatch)
    report = discover(db, settings, profile)

    entries = {item["cluster_id"]: item for item in report["emerging"]}
    spread_clusters = {_largest(db, groups["a2"]), _largest(db, groups["b1"])}
    assert set(entries) == {far} | spread_clusters
    entry = entries[far]
    assert entry["label"] == "Perturbation response" and entry["kind"] == "far"
    # Far prior Beta(1, 2), its own 2 likes, and half the 3 likes elsewhere in its area: Beta(4.5, 2).
    assert (entry["liked"], entry["disliked"], entry["posterior_mean"]) == (2, 0, 0.692)
    assert entry["screened_topics"] == {"Other": 2}
    assert all(entries[cluster]["screened_topics"] == {"Topic Alpha": 2} for cluster in spread_clusters)
    assert [card["interest"] for card in entry["rated_cards"]] == [5, 5]
    rated_titles = {card["title"] for card in entry["rated_cards"]}
    central = entry["central_papers"]
    assert 0 < len(central) <= 8 and not {paper["title"] for paper in central} & rated_titles
    assert all(paper["seed_ref"] == f"title: {paper['title']}" for paper in central)
    assert [paper["similarity"] for paper in central] == sorted((paper["similarity"] for paper in central), reverse=True)

    (spread,) = report["topic_spread"]
    assert spread["topic_id"] == "t_alpha" and spread["areas"] == 2
    assert [cluster["liked"] for cluster in spread["clusters"]] == [2, 2]
    assert all(len(cluster["cards"]) == 2 for cluster in spread["clusters"])
    (other,) = report["other_liked"]
    assert other["cluster_id"] == lonely and other["liked"] == 1
    assert report["labels"] == {"labeled": 3, "failed": 0}
    assert all(cluster["label"] for cluster in spread["clusters"]) and other["label"]

    summary = emerging_summary(db, profile)
    assert summary["map"] == {"built_on": DAY.isoformat()}
    within = {item["cluster_id"]: item["within_topic"] for item in summary["emerging"]}
    assert within == {far: None, **dict.fromkeys(spread_clusters, "Topic Alpha")}
    assert next(item for item in summary["emerging"] if item["cluster_id"] == far)["label"] == "Perturbation response"


def test_discover_without_a_map(capsys):
    settings = _settings()
    profile = load_profile(ROOT / "tests/fixtures/gate/profile.yaml", settings.gate)
    with Database(":memory:") as db:
        report = discover(db, settings, profile)
        assert report == {"map": None, "emerging": [], "topic_spread": [], "other_liked": [], "labels": None}
        assert emerging_summary(db, profile) == {"map": None, "emerging": []}
        print_discover(report)
    assert "No research map yet" in capsys.readouterr().out


def test_discover_prints_a_text_summary(mapped, capsys):
    db, settings, profile, groups, _ = mapped
    for card_no, paper_id in enumerate(_members(db, _largest(db, groups["b2"]))[:2], start=1):
        _card(db, paper_id, card_no=card_no, interest=5, run_date=DAY - timedelta(days=1))
    report = discover(db, settings, profile, label=False)
    print_discover(report)
    text = capsys.readouterr().out
    assert text.startswith("Emerging: ") and "[2 liked, 0 disliked; screened as Other 2]" in text
    assert "central  title: " in text


def test_provider_outages_leave_papers_eligible_and_fail_the_run(monkeypatch, tmp_path):
    from paperglean.screen.llm import ScreeningError

    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = _settings(papers_per_cluster=1000)
    loaded = load_profile(ROOT / "tests/fixtures/profile_with_seeds.yaml", settings.gate)
    profile = replace(
        loaded, topics=(), paths={"interest": False, "explore": True}, quotas={"interest": {}, "explore": {"iclr": 5}},
    )
    calls = []

    def screen(paper, _extraction, _profile, _settings):
        calls.append(paper.id)
        raise ScreeningError(f"Paper {paper.id} screening failed: APIConnectionError", calls=1, transient=True)

    monkeypatch.setattr("paperglean.daily.collect_feed", lambda *_: None)
    monkeypatch.setattr(
        "paperglean.daily.extract_paper",
        lambda _db, _client, _settings, paper_id: Extraction(paper_id=paper_id, method=ExtractionMethod.HTML),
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
