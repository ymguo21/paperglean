import json
from collections import Counter
from dataclasses import replace
from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path
from random import Random
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import yaml
from jsonschema import Draft202012Validator
from openai import APIConnectionError

from paperglean.cards import read_cards
from paperglean.config import ConfigError, load_settings
from paperglean.daily import run_daily
from paperglean.discovery import (
    _LABEL_INSTRUCTIONS,
    _LABEL_SCHEMA,
    AREA_MAX_EVIDENCE,
    AREA_SHARE,
    FALLBACK,
    INTEREST_PATH_MAX_EVIDENCE,
    PRIORS,
    TIERS,
    ExploreSelector,
    cluster_states,
    discover,
    discovery_report,
    emerging_summary,
    ensure_map,
    label_clusters,
    tier_chances,
    tier_sizes,
)
from paperglean.discovery_settings import _load as load_discovery
from paperglean.feedback import write_feedback
from paperglean.membership import MembershipModels, _TopicModel, load_models, profile_seed_ids
from paperglean.membership import members as membership_members
from paperglean.models import Bucket, DecisionType, Extraction, ExtractionMethod, Screening, SourceRecord, Status
from paperglean.paths import RESOURCES
from paperglean.profile import load_profile
from paperglean.select import select_candidates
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


class FixedDraws:
    """Stand in for the selector's `Random`: every draw is `value`.

    The selector first draws one tie-breaker per cluster (all equal here, so ties go to the lower id), then per pick
    the tier (`value` below 0.5 is high with the default shares) and the cluster within it (0 takes the first
    untried cluster in rank order).
    """

    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value


class ScriptedDraws(FixedDraws):
    """The given draws in turn after `ties` tie-breakers of 0, then 0 for every further draw."""

    def __init__(self, draws, *, ties):
        super().__init__(0.0)
        self.draws = iter([0.0] * ties + list(draws))

    def random(self):
        return next(self.draws, 0.0)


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
    defaults = load_settings().discovery
    assert defaults.tier_sizes == (0.1, 0.2) and defaults.tier_fractions == pytest.approx((0.1, 0.2, 0.7))
    assert defaults.tier_shares == (0.5, 0.3, 0.2)
    assert (defaults.recency_discount, defaults.recency_days) == (0.5, 14)

    def load(old, new):
        assert old in bundled
        path.write_text(bundled.replace(old, new, 1))
        return load_settings(path).discovery

    # Tier sizes: both above zero, and together below 1 so that the low tier holds the rest.
    assert load("    high: 0.1 ", "    high: 0.05 ").tier_fractions == pytest.approx((0.05, 0.2, 0.75))
    for old, new in (("    high: 0.1 ", "    high: 0 "), ("    medium: 0.2 ", "    medium: 0.9 "),
                     ("    high: 0.1 ", "    high: -0.1 "), ("    high: 0.1 ", "    high: 1.5 ")):
        with pytest.raises(ConfigError, match=r"discovery\.tier_sizes"):
            load(old, new)
    # The low tier is the rest: it is not a size of its own.
    with pytest.raises(ConfigError, match="low"):
        load("    medium: 0.2 ", "    medium: 0.2\n    low: 0.7 ")
    # Tier shares add up to 1 and give a higher tier a higher chance per cluster.
    assert load("    high: 0.5\n    medium: 0.3\n    low: 0.2", "    high: 0.4\n    medium: 0.3\n    low: 0.3").tier_shares == (0.4, 0.3, 0.3)
    with pytest.raises(ConfigError, match=r"discovery\.tier_shares must add up to 1, not 1\.1"):
        load("    high: 0.5\n", "    high: 0.6\n")
    # 0.1 / 0.1 = 1 for high against 0.3 / 0.2 = 1.5 for medium: a medium cluster would be likelier than a high one.
    with pytest.raises(ConfigError, match=r"must fall from high to medium to low, but it is 1 / 1\.5 / 0\.857"):
        load("    high: 0.5\n    medium: 0.3\n    low: 0.2", "    high: 0.1\n    medium: 0.3\n    low: 0.6")
    # Equal chances in two tiers are rejected too: 0.2 / 0.2 for medium against 0.7 / 0.7 for low.
    with pytest.raises(ConfigError, match="tier_shares must give"):
        load("    high: 0.5\n    medium: 0.3\n    low: 0.2", "    high: 0.1\n    medium: 0.2\n    low: 0.7")
    # The low tier may have no share of its own; it is then drawn only when the other tiers are empty.
    assert load("    medium: 0.3\n    low: 0.2", "    medium: 0.5\n    low: 0").tier_shares == (0.5, 0.5, 0.0)
    # The recency discount is a factor from 0 to 1 (1 turns it off) over a whole number of days (0 counts only the
    # run's own picks).
    assert load("recency_discount: 0.5", "recency_discount: 1").recency_discount == 1
    assert load("recency_days: 14", "recency_days: 0").recency_days == 0
    with pytest.raises(ConfigError, match=r"discovery\.recency_discount must be between 0 and 1"):
        load("recency_discount: 0.5", "recency_discount: 1.5")
    with pytest.raises(ConfigError, match=r"discovery\.recency_days must be an integer"):
        load("recency_days: 14", "recency_days: 2.5")
    # Reading a card without marking it is not counted against its cluster unless the user turns that on.
    assert defaults.passed_over_weight == 0
    path.write_text(bundled.replace("passed_over_weight: 0 ", "passed_over_weight: 0.5 "))
    assert load_settings(path).discovery.passed_over_weight == 0.5
    path.write_text(bundled.replace("passed_over_weight: 0 ", "passed_over_weight: 1.5 "))
    with pytest.raises(ConfigError, match="passed_over_weight"):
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


# What a tester who marks everything they like might set `discovery.passed_over_weight` to; the default is 0.
PASSED_OVER_WEIGHT = 0.5


def test_posteriors_count_engaged_disliked_and_passed_over_cards_and_share_them_across_an_area():
    settings = _settings()
    counting = replace(settings, discovery=replace(settings.discovery, passed_over_weight=PASSED_OVER_WEIGHT))
    profile = load_profile(ROOT / "tests/fixtures/gate/profile.yaml", settings.gate)
    gates = _gates(settings, t_alpha=2, t_beta=3)
    with Database(":memory:") as db:
        members = _hand_map(db, settings, _hand_layout())
        numbers = iter(range(1, 100))

        def card(paper_id, **feedback):
            _card(db, paper_id, card_no=next(numbers), run_date=DAY - timedelta(days=1), **feedback)

        # Core cluster 1: two liked (one by a deep mark alone), one disliked though deep-marked, two passed over.
        # One liked card is an Explore card, the others Interest cards.
        card(members[1][0], interest=5)
        card(members[1][1], path="interest", deep=True)
        card(members[1][2], path="interest", interest=2, deep=True)
        card(members[1][3], path="interest", read=True)
        card(members[1][4], path="interest", interest=3, read=True)
        # Not passed over: rated 3 but never marked read, and a card with no feedback.
        card(members[1][5], path="interest", interest=3)
        card(members[1][6], path="interest")
        # Adjacent cluster 2: one liked, one passed over.
        card(members[2][0], interest=4, read=True)
        card(members[2][1], read=True)
        # Far cluster 3, in the other area: 10 liked, 2 disliked, 4 passed over.
        for index in range(16):
            card(members[3][index], interest=5 if index < 10 else 1 if index < 12 else None, read=True)
        assert db.cluster_ratings() == {1: (2, 1, 2), 2: (1, 0, 1), 3: (10, 2, 4)}
        assert db.cluster_ratings(path="explore") == {1: (1, 0, 0), 2: (1, 0, 1), 3: (10, 2, 4)}

        # With the Interest path on, core cluster 1's own counts are its Explore card, and its Interest cards count
        # apart, with bounded strength; only the Explore card reaches its area.
        interest_on = replace(profile, paths={"interest": True, "explore": True})
        # By default a card that is only marked read is counted but weighs nothing, here or through the area.
        default = cluster_states(db, interest_on, gates)
        assert (default[1].liked, default[1].disliked, default[1].passed_over) == (1, 0, 0)
        assert (default[1].path_liked, default[1].path_disliked, default[1].path_passed_over) == (1, 1, 2)
        # Two Interest cards count (the passed-over ones weigh nothing): within INTEREST_PATH_MAX_EVIDENCE, in full.
        assert default[1].posterior("adjacent") == pytest.approx((2 + 1 + 1 + AREA_SHARE * 1, 2 + 1))
        # The adjacent and far clusters here have no Interest cards.
        assert all(default[cluster].path_liked == default[cluster].path_disliked == 0 for cluster in (2, 3, 4))
        assert default[2].passed_over == 1 and default[2].posterior("adjacent") == pytest.approx(
            (2 + 1 + AREA_SHARE * 1, 2))
        assert default[3].posterior("far") == pytest.approx((1 + 10, 2 + 2))
        # n = 10 + 2 = 12 and AREA_SHARE * n = 6 is over the cap, so the area still adds AREA_MAX_EVIDENCE in all.
        assert default[4].posterior("far") == pytest.approx(
            (1 + 10 * AREA_MAX_EVIDENCE / 12, 2 + 2 * AREA_MAX_EVIDENCE / 12))
        selector = ExploreSelector(db, settings, interest_on, DAY, models=gates)
        selector.rng = FixedDraws(0.0)
        papers = [db.get_paper(paper_id) for cluster in (2, 4) for paper_id in members[cluster][2:]]
        (_, info), *_ = selector.picks(papers, 1, lambda _paper: ())
        assert info["passed_over"] is None and (info["liked"], info["disliked"]) == (1, 0)
        # Explore draws the core cluster as an adjacent one and records that it is core.
        core_paper = db.get_paper(members[1][7])
        selector = ExploreSelector(db, settings, interest_on, DAY, models=gates)
        selector.rng = FixedDraws(0.0)
        [(paper, info)] = selector.picks([core_paper], 1, lambda _paper: ())
        assert paper.id == core_paper.id
        assert (info["id"], info["kind"], info["map_kind"], info["liked"]) == (1, "adjacent", "core", 1)

        # With `discovery.passed_over_weight` set, it is that much of a failure.
        states = cluster_states(db, interest_on, gates, passed_over_weight=PASSED_OVER_WEIGHT)
        adjacent = states[2]
        assert (adjacent.liked, adjacent.disliked, adjacent.passed_over) == (1, 0, 1)
        assert (adjacent.area_liked, adjacent.area_disliked, adjacent.area_passed_over) == (1, 0, 0)
        assert adjacent.posterior("adjacent") == pytest.approx((2 + 1 + AREA_SHARE * 1, 2 + PASSED_OVER_WEIGHT))
        # The core cluster sees the adjacent one's cards, and its passed-over Interest cards now count a little.
        assert (states[1].area_liked, states[1].area_passed_over) == (1, 1)
        assert states[1].posterior("adjacent") == pytest.approx(
            (2 + 1 + 1 + AREA_SHARE * 1, 2 + 1 + PASSED_OVER_WEIGHT * 2 + AREA_SHARE * PASSED_OVER_WEIGHT * 1))

        # With it off, there are no Members, and cluster 1 counts all its cards in full and shares them at AREA_SHARE:
        # n = 2 + 1 + 0.5 * 2 = 4 observations, AREA_SHARE * n = 2 is within AREA_MAX_EVIDENCE.
        interest_off = replace(profile, paths={"interest": False, "explore": True})
        off = cluster_states(db, interest_off, gates, passed_over_weight=PASSED_OVER_WEIGHT)
        adjacent = off[2]
        assert (off[1].liked, off[1].disliked, off[1].passed_over, off[1].path_liked) == (2, 1, 2, 0)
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

        selector = ExploreSelector(db, counting, interest_on, DAY, models=gates)
        selector.rng = FixedDraws(0.0)
        (_, info), *_ = selector.picks(papers, 1, lambda _paper: ())
        # Cluster 2's interest, (2 + 1 + 0.5) / (2 + 1 + 0.5 + 2 + 0.5), is above far cluster 4's (3.86 / 7), so of
        # the two clusters it is the high tier.
        assert info == {
            "id": 2, "kind": "adjacent", "map_kind": "adjacent", "near_topics": ["t_alpha"], "tier": "high",
            "interest": 0.583, "recent_cards": 2, "recent_days": 14, "run_picks": 0, "liked": 1, "disliked": 0,
            "passed_over": 1,
            "interest_share": 0.1, "keywords": [],
        }
        assert selector.states[2].interest == pytest.approx(3.5 / 6)


def test_interest_path_cards_count_with_a_cap_in_every_cluster():
    settings = _settings()
    loaded = load_profile(ROOT / "tests/fixtures/gate/profile.yaml", settings.gate)
    profile = replace(loaded, paths={"interest": True, "explore": True})
    gates = _gates(settings, t_alpha=2)
    background, alpha, edge = np.eye(DIM)[0], np.eye(DIM)[2], 0.5 * np.eye(DIM)[2]
    # Core 1: 10 of 30 papers fit. Adjacent 2: one paper at exactly 0.5. Far: the rest. Each cluster has its own
    # area, except far clusters 3 and 4, which share one.
    layout = {1: (1, [alpha] * 10 + [background] * 20), 2: (2, [edge] + [background] * 9)}
    layout.update({cluster: (cluster, [background] * 20) for cluster in range(3, 11)})
    layout[4] = (3, [background] * 20)
    with Database(":memory:") as db:
        members = _hand_map(db, settings, layout)
        numbers = iter(range(1, 100))

        def card(paper_id, **kwargs):
            _card(db, paper_id, card_no=next(numbers), run_date=DAY - timedelta(days=20), **kwargs)

        # Ten liked Interest cards (Members of the core cluster), and one liked Explore card from the adjacent one.
        for paper_id in members[1][:10]:
            card(paper_id, path="interest", interest=5)
        card(members[2][1], interest=5)
        # A far cluster's Interest cards (a topic's Members can sit in a far cluster): six liked and two rated 2.
        for index, paper_id in enumerate(members[3][:8]):
            card(paper_id, path="interest", interest=5 if index < 6 else 2)
        papers = [db.get_paper(paper_id) for cluster, ids in members.items()
                  for paper_id in ids[(13 if cluster == 1 else 8 if cluster == 3 else 2):]]

        def high_cluster():
            selector = ExploreSelector(db, settings, profile, DAY, models=gates)
            selector.rng = FixedDraws(0.0)
            [(_, info)] = selector.picks(papers, 1, lambda _paper: ())
            assert info["tier"] == "high"
            return info["id"], selector.states

        # The ten Interest cards count for INTEREST_PATH_MAX_EVIDENCE: (2 + 4) / (2 + 4 + 2) = 0.75, above the
        # adjacent cluster's (2 + 1) / 5 = 0.6, so the core cluster is the high tier.
        top, states = high_cluster()
        assert states[1].kind == "core" and states[1].path_liked == 10 and states[1].liked == 0
        assert states[1].interest == pytest.approx((2 + INTEREST_PATH_MAX_EVIDENCE) / (4 + INTEREST_PATH_MAX_EVIDENCE))
        assert top == 1
        # The far cluster's eight Interest cards count for four, (1 + 3) / (1 + 3 + 2 + 1) = 0.571, below the
        # adjacent cluster; in full they would give (1 + 6) / 11 = 0.636.
        assert (states[3].path_liked, states[3].path_disliked, states[3].liked) == (6, 2, 0)
        assert states[3].interest == pytest.approx(4 / 7)
        # Only Explore cards reach an area: neither far cluster 4, which shares cluster 3's area, nor any other
        # cluster sees an Interest card.
        assert all(state.area_liked == state.area_disliked == 0 for state in states.values())

        # Three of its Explore cards rated 1 count in full: (2 + 4) / (2 + 4 + 2 + 3) = 0.545 drops it below the
        # adjacent cluster. Uncapped, the ten Interest cards would have kept it at (2 + 10) / 17 = 0.71, and the far
        # cluster's would have put that one first.
        for paper_id in members[1][10:13]:
            card(paper_id, interest=1)
        top, states = high_cluster()
        assert states[1].interest == pytest.approx(6 / 11) and states[2].interest == pytest.approx(0.6)
        assert top == 2

        # With the Interest path off, nothing changes: every card of the cluster counts in full, as before.
        off = cluster_states(db, replace(profile, paths={"interest": False, "explore": True}), gates)
        assert (off[1].liked, off[1].disliked, off[1].path_liked) == (10, 3, 0)
        assert (off[3].liked, off[3].disliked, off[3].path_liked) == (6, 2, 0)
        assert (off[4].area_liked, off[4].area_disliked) == (6, 2)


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


def test_explore_may_draw_a_cluster_again_and_draws_core_as_adjacent(mapped):
    db, settings, profile, groups, _ = mapped
    papers = [db.get_paper(paper_id) for ids in groups.values() for paper_id in ids]
    states = cluster_states(db, profile)
    # Every draw high and first in the tier: the high tier's one cluster gives paper after paper, in its order.
    selector = ExploreSelector(db, settings, profile, DAY)
    selector.rng = FixedDraws(0.0)
    order = lambda paper: (paper.id,)  # noqa: E731
    picks = selector.picks(papers, 3, order)
    top = picks[0][1]["id"]
    assert [info["id"] for _, info in picks] == [top] * 3 and {info["tier"] for _, info in picks} == {"high"}
    assert [info["run_picks"] for _, info in picks] == [0, 1, 2]
    from_top = [paper.id for paper in papers if db.paper_clusters([paper.id])[paper.id] == top]
    assert [paper.id for paper, _ in picks] == sorted(from_top)[:3]
    assert all(info["kind"] == states[info["id"]].prior_kind for _, info in picks)
    # Core clusters take part as adjacent ones; the papers handed in (no Members here) are all eligible.
    core = {cluster for cluster, state in states.items() if state.kind == "core"}
    everything = ExploreSelector(db, settings, profile, DAY).picks(papers, len(papers) + 5, lambda _paper: ())
    # Every paper is offered once, and a queue asking for more than there is stays short.
    assert sorted(paper.id for paper, _ in everything) == sorted(paper.id for paper in papers)
    from_core = [info for _, info in everything if info["id"] in core]
    assert from_core and {(info["kind"], info["map_kind"]) for info in from_core} == {("adjacent", "core")}


def _core_layout_run(db, settings, **kwargs):
    """The hand map with trained gates, the Interest path on and Explore at ICLR: (profile, gates, members)."""
    loaded = load_profile(ROOT / "tests/fixtures/gate/profile.yaml", settings.gate)
    profile = replace(
        loaded, paths={"interest": True, "explore": True}, quotas={"interest": {"iclr": 1}, "explore": {"iclr": 1}},
    )
    return profile, _gates(settings, t_alpha=2, t_beta=3), _hand_map(db, settings, _hand_layout(), **kwargs)


def test_explore_offers_non_members_of_core_clusters_but_never_their_members():
    settings = _settings()
    with Database(":memory:") as db:
        profile, gates, members = _core_layout_run(db, settings)
        assert cluster_states(db, profile, gates)[1].kind == "core"
        topic_members = membership_members(db, settings, gates)
        member_ids = frozenset(paper_id for papers in topic_members.values() for paper_id in papers)
        # Cluster 1's three alpha and one beta papers are Members; its six others are not.
        core_members = set(members[1][:4])
        assert core_members <= member_ids and not set(members[1][4:]) & member_ids
        eligible = sum(len(ids) for ids in members.values()) - len(member_ids)

        candidates = select_candidates(
            db, settings, profile, DAY, models=gates, members=member_ids, remaining={"explore.iclr": eligible},
        )
        assert len(candidates) == eligible
        from_core = [candidate for candidate in candidates if candidate.selection["cluster"]["id"] == 1]
        assert {candidate.paper_id for candidate in from_core} == set(members[1][4:])
        assert all(
            (candidate.selection["cluster"]["kind"], candidate.selection["cluster"]["map_kind"]) == ("adjacent", "core")
            for candidate in from_core
        )
        assert not core_members & {candidate.paper_id for candidate in candidates}


def test_a_core_cluster_with_nothing_left_offers_no_candidate_and_uses_no_pick():
    settings = _settings()
    with Database(":memory:") as db:
        # Cluster 1's papers: four Members, one Seed and five read on an earlier day.
        profile, gates, members = _core_layout_run(db, settings, titles={(1, 4): "Alpha seed 2"})
        assert members[1][4] in profile_seed_ids(db, profile)
        for card_no, paper_id in enumerate(members[1][5:], start=1):
            _card(db, paper_id, card_no=card_no, run_date=DAY - timedelta(days=1))
        member_ids = frozenset(members[1][:4])

        # Cluster 1 is not ranked: the three other clusters fill the tiers and take the picks.
        picks = select_candidates(
            db, settings, profile, DAY, models=gates, members=member_ids, remaining={"explore.iclr": 3},
        )
        assert len(picks) == 3 and {candidate.selection["cluster"]["id"] for candidate in picks} <= {2, 3, 4}
        # Every other paper is still offered, and none from cluster 1.
        everything = select_candidates(
            db, settings, profile, DAY, models=gates, members=member_ids, remaining={"explore.iclr": 1000},
        )
        assert len(everything) == len(members[2]) + len(members[3]) + len(members[4])
        assert all(candidate.selection["cluster"]["id"] != 1 for candidate in everything)


def _arms_layout():
    """Two core, two adjacent and two far clusters for t_alpha (axis 2), in one area.

    Core: 2 of 10 papers fit (share 0.2). Adjacent: 1 of 10 sits at probability 0.5 (0.1, above the map's 6 / 120).
    Far: none of 40 fit.
    """
    background, alpha, edge = np.eye(DIM)[0], np.eye(DIM)[2], 0.5 * np.eye(DIM)[2]
    return {
        1: (0, [alpha] * 2 + [background] * 8), 2: (0, [alpha] * 2 + [background] * 8),
        3: (0, [edge] + [background] * 9), 4: (0, [edge] + [background] * 9),
        5: (0, [background] * 40), 6: (0, [background] * 40),
    }


# Valid tier settings (sizes of high and medium, shares of high, medium and low), the defaults first.
TIER_SETTINGS = [
    ((0.1, 0.2), (0.4, 0.3, 0.3)),
    ((0.05, 0.2), (0.5, 0.3, 0.2)),
    ((0.2, 0.3), (0.5, 0.35, 0.15)),
    ((0.3, 0.3), (0.34, 0.33, 0.33)),
    ((0.1, 0.2), (0.4, 0.6, 0.0)),
    ((0.01, 0.01), (0.02, 0.0101, 0.9699)),
]


@pytest.mark.parametrize(("sizes", "shares"), TIER_SETTINGS)
def test_a_cluster_in_a_higher_tier_is_always_likelier_whatever_the_number_of_clusters(sizes, shares):
    raw = yaml.safe_load((RESOURCES / "settings.yaml").read_text())["discovery"]
    raw["tier_sizes"] = dict(zip(("high", "medium"), sizes, strict=True))
    raw["tier_shares"] = dict(zip(TIERS, shares, strict=True))
    discovery = load_discovery(raw)
    for count in range(301):
        tiers = tier_sizes(count, discovery.tier_fractions, discovery.tier_shares)
        chances = tier_chances(tiers, discovery.tier_shares)
        assert sum(tiers) == count and min(tiers) >= 0
        present = [chance for chance, size in zip(chances, tiers, strict=True) if size]
        # Strictly falling from tier to tier, and every share reaches some cluster.
        assert all(above > below for above, below in pairwise(present)), (count, tiers, chances)
        if count:
            assert sum(chance * size for chance, size in zip(chances, tiers, strict=True) if size) == pytest.approx(1)
    if (sizes, shares) == TIER_SETTINGS[0]:
        assert [tier_sizes(count, discovery.tier_fractions, shares) for count in (1, 2, 3, 5, 10, 145)] == [
            (1, 0, 0), (1, 0, 1), (1, 0, 2), (1, 1, 3), (1, 2, 7), (15, 29, 101),
        ]


def test_rounding_that_would_tie_two_tiers_moves_a_cluster_down():
    # Three clusters split 1 / 1 / 1 would give medium and low 30% each; medium's cluster moves to low, and the
    # empty medium tier passes its share to high: 70% against 15% each.
    assert tier_chances((1, 1, 1), (0.4, 0.3, 0.3)) == (0.4, 0.3, 0.3)
    assert tier_sizes(3, (0.3, 0.3, 0.4), (0.4, 0.3, 0.3)) == (1, 0, 2)
    assert tier_chances((1, 0, 2), (0.4, 0.3, 0.3)) == pytest.approx((0.7, None, 0.15))


def _ranked_map(db, settings, count, *, extra=2):
    """`count` clusters, each alone in its area, where cluster i has i engaged Explore cards from long ago.

    Higher ids are thus more interesting. Returns the papers still eligible (`extra` per cluster) by cluster.
    """
    rng = np.random.default_rng(count)
    layout = {
        cluster: (cluster, [np.eye(DIM)[cluster % DIM] + rng.normal(0, 0.01, DIM) for _ in range(cluster + extra)])
        for cluster in range(1, count + 1)
    }
    members = _hand_map(db, settings, layout)
    numbers = iter(range(1, 10_000))
    for cluster, ids in members.items():
        for paper_id in ids[:cluster]:
            _card(db, paper_id, card_no=next(numbers), interest=5, run_date=DAY - timedelta(days=60))
    return {cluster: [db.get_paper(paper_id) for paper_id in ids[cluster:]] for cluster, ids in members.items()}


@pytest.mark.parametrize("count", [3, 5, 12, 30])
def test_picks_per_cluster_fall_from_the_high_to_the_low_tier(count):
    settings = _settings()
    profile = load_profile(ROOT / "tests/fixtures/gate/profile.yaml", settings.gate)
    with Database(":memory:") as db:
        eligible = _ranked_map(db, settings, count)
        papers = [paper for ids in eligible.values() for paper in ids]
        sizes = tier_sizes(count, settings.discovery.tier_fractions, settings.discovery.tier_shares)
        days = 300
        tiers, per_cluster = Counter(), Counter()
        for day in range(days):
            selector = ExploreSelector(db, settings, profile, DAY + timedelta(days=day))
            [(_, info)] = selector.picks(papers, 1, lambda _paper: ())
            tiers[info["tier"]] += 1
            per_cluster[info["id"]] += 1
            # The tiers follow the interest ranking: the most-liked clusters are high.
            rank = count - info["id"]
            assert info["tier"] == ("high" if rank < sizes[0] else "medium" if rank < sizes[0] + sizes[1] else "low")
        rates = [tiers[tier] / (days * size) for tier, size in zip(TIERS, sizes, strict=True) if size]
        assert all(above > below for above, below in pairwise(rates)), rates
        expected = [chance for chance in tier_chances(sizes, settings.discovery.tier_shares) if chance is not None]
        assert rates == pytest.approx(expected, abs=0.06)
        # Every cluster gets a turn now and then, the low tier too.
        if count <= 12:
            assert set(per_cluster) == set(eligible)


def test_a_day_keeps_the_order_across_its_picks():
    settings = _settings()
    profile = load_profile(ROOT / "tests/fixtures/gate/profile.yaml", settings.gate)
    with Database(":memory:") as db:
        eligible = _ranked_map(db, settings, 30, extra=4)
        papers = [paper for ids in eligible.values() for paper in ids]
        sizes = tier_sizes(30, settings.discovery.tier_fractions, settings.discovery.tier_shares)
        tiers, days, repeats = Counter(), 200, 0
        for day in range(days):
            picks = ExploreSelector(db, settings, profile, DAY + timedelta(days=day)).picks(papers, 6, lambda _p: ())
            assert len(picks) == 6
            tiers.update(info["tier"] for _, info in picks)
            repeats += len(picks) - len({info["id"] for _, info in picks})
        per_cluster_day = [tiers[tier] / (days * size) for tier, size in zip(TIERS, sizes, strict=True)]
        assert per_cluster_day[0] > per_cluster_day[1] > per_cluster_day[2]
        # Without a daily cap a cluster sometimes gives two cards a day: the high tier's three clusters share 3
        # picks a day.
        assert repeats > 0


def test_a_pick_falls_back_to_the_nearest_tier_with_a_cluster_left():
    settings = _settings()
    profile = load_profile(ROOT / "tests/fixtures/gate/profile.yaml", settings.gate)
    assert FALLBACK == {
        "high": ("high", "medium", "low"), "medium": ("medium", "high", "low"), "low": ("low", "medium", "high"),
    }
    with Database(":memory:") as db:
        # Ten clusters with one eligible paper each: 10 is high, 9 and 8 medium, 7 to 1 low.
        eligible = _ranked_map(db, settings, 10, extra=1)
        papers = [paper for ids in eligible.values() for paper in ids]
        selector = ExploreSelector(db, settings, profile, DAY)
        # High (0.1) takes cluster 10's only paper; high again is empty, so medium; medium (0.5); medium again, now
        # empty, and high too: low; then low (0.9).
        selector.rng = ScriptedDraws([0.1, 0.0, 0.1, 0.0, 0.5, 0.0, 0.5, 0.0, 0.9, 0.0], ties=10)
        picks = selector.picks(papers, 5, lambda _paper: ())
        assert [(info["id"], info["tier"]) for _, info in picks] == [
            (10, "high"), (9, "medium"), (8, "medium"), (7, "low"), (6, "low"),
        ]

        # An empty low tier passes its picks to medium first, then high.
        selector = ExploreSelector(db, settings, profile, DAY)
        low = [paper for cluster in range(1, 8) for paper in eligible[cluster]]
        selector.rng = ScriptedDraws([0.9, 0.0] * 10, ties=10)
        picks = selector.picks(papers, 12, lambda _paper: ())
        assert [(info["id"], info["tier"]) for _, info in picks][7:] == [(9, "medium"), (8, "medium"), (10, "high")]
        assert {paper.id for paper, _ in picks[:7]} == {paper.id for paper in low}
        # Once nothing is left the queue stays short.
        assert len(picks) == 10

    with Database(":memory:") as db:
        # Three clusters: 3 is high, medium is empty, 2 and 1 are low. A medium draw goes to high first.
        eligible = _ranked_map(db, settings, 3)
        papers = [paper for ids in eligible.values() for paper in ids]
        selector = ExploreSelector(db, settings, profile, DAY)
        selector.rng = ScriptedDraws([0.5, 0.0, 0.5, 0.0], ties=3)
        picks = selector.picks(papers, 2, lambda _paper: ())
        assert [(info["id"], info["tier"]) for _, info in picks] == [(3, "high"), (3, "high")]


def test_a_cluster_shown_in_the_window_is_drawn_less_within_its_tier():
    settings = _settings()
    profile = load_profile(ROOT / "tests/fixtures/gate/profile.yaml", settings.gate)
    with Database(":memory:") as db:
        # Twelve clusters of equal interest: no feedback on any card.
        layout = {cluster: (cluster, [np.eye(DIM)[cluster % DIM]] * 6) for cluster in range(1, 13)}
        members = _hand_map(db, settings, layout)
        numbers = iter(range(1, 100))

        def card(cluster, index, days_before, **kwargs):
            _card(db, members[cluster][index], card_no=next(numbers), run_date=DAY - timedelta(days=days_before),
                  **kwargs)

        # Cluster 1: one Explore card 13 days before (the window's first day). Cluster 2: two, one of them from an
        # earlier round on the run date.
        card(1, 0, 13)
        card(2, 0, 0)
        card(2, 1, 3)
        # Not counted: 14 days before, an Interest card, and a paper screened but not published.
        card(3, 0, 14)
        card(4, 0, 2, path="interest")
        _card(db, members[5][0], card_no=None, run_date=DAY - timedelta(days=2))
        selector = ExploreSelector(db, settings, profile, DAY)
        assert selector.recent == {1: 1, 2: 2}
        # Feedback-free cards leave the clusters' interest equal.
        assert len({round(state.interest, 9) for state in selector.states.values()}) == 1

        # Within a tier the weights are 0.5 ** n: 0.5, 0.25 and 1 for an unshown cluster.
        draws = [(index + 0.5) / 1000 for index in range(1000)]

        def shares(candidates):
            chosen = Counter()
            for draw in draws:
                selector.rng = FixedDraws(draw)
                chosen[selector._draw_cluster(candidates)] += 1
            return [chosen[cluster] / len(draws) for cluster in candidates]

        assert shares([1, 2, 6]) == pytest.approx([0.5 / 1.75, 0.25 / 1.75, 1 / 1.75], abs=0.002)
        # A pick earlier in this run counts like a card: cluster 6 drawn once weighs 0.5, cluster 1 now 0.25.
        selector.run_picks.update([6, 1])
        assert [selector.shown(cluster) for cluster in (1, 2, 6)] == [2, 2, 1]
        assert shares([1, 2, 6]) == pytest.approx([0.25, 0.25, 0.5], abs=0.002)

        # Over many draws of a first pick, the shown clusters come up less often. Not half and a quarter as often:
        # with twelve clusters the high tier holds one, and a cluster alone in its tier is not discounted.
        papers = [db.get_paper(paper_id) for ids in members.values() for paper_id in ids[2:]]

        def first_picks(settings):
            counts = Counter()
            for seed in range(3000):
                selector = ExploreSelector(db, settings, profile, DAY)
                selector.rng = Random(seed)
                [(_, info)] = selector.picks(papers, 1, lambda _paper: ())
                counts[info["id"]] += 1
                if info["id"] in (1, 2):
                    assert info["recent_cards"] == info["id"] and info["recent_days"] == 14
            return counts

        counts = first_picks(settings)
        unshown = sum(counts[cluster] for cluster in range(3, 13)) / 10
        assert counts[2] < counts[1] < 0.85 * unshown
        # Without the discount they come up as often as the others.
        counts = first_picks(replace(settings, discovery=replace(settings.discovery, recency_discount=1.0)))
        unshown = sum(counts[cluster] for cluster in range(3, 13)) / 10
        assert 0.8 < counts[1] / unshown < 1.2 and 0.8 < counts[2] / unshown < 1.2
        # The window can be shortened: 7 days leaves only cluster 2's cards, and 0 counts no card.
        short = ExploreSelector(db, replace(settings, discovery=replace(settings.discovery, recency_days=7)), profile, DAY)
        assert short.recent == {2: 2}
        none = ExploreSelector(db, replace(settings, discovery=replace(settings.discovery, recency_days=0)), profile, DAY)
        assert none.recent == {}


def test_picks_earlier_in_a_run_discount_a_cluster_for_later_queues():
    settings = _settings()
    profile = load_profile(ROOT / "tests/fixtures/gate/profile.yaml", settings.gate)
    with Database(":memory:") as db:
        # Twelve clusters of equal interest with eight papers each, handed to two queues in turn.
        layout = {cluster: (cluster, [np.eye(DIM)[cluster % DIM]] * 8) for cluster in range(1, 13)}
        members = _hand_map(db, settings, layout)
        first = [db.get_paper(paper_id) for ids in members.values() for paper_id in ids[:4]]
        second = [db.get_paper(paper_id) for ids in members.values() for paper_id in ids[4:]]
        selector = ExploreSelector(db, settings, profile, DAY)
        earlier = selector.picks(first, 6, lambda _paper: ())
        later = selector.picks(second, 6, lambda _paper: ())
        counts = Counter(info["id"] for _, info in earlier)
        # The second queue sees the first queue's picks: `run_picks` counts every earlier pick of the run.
        seen = Counter()
        for _, info in earlier + later:
            assert info["run_picks"] == seen[info["id"]]
            seen[info["id"]] += 1
        assert sum(selector.run_picks.values()) == 12 and selector.run_picks == seen
        assert all(selector.shown(cluster) == count for cluster, count in seen.items())
        assert sum(counts.values()) == 6

        # Over many seeds, a cluster's second draw in a run is discounted: in a tier of eight equal clusters, the
        # cluster just drawn comes up again with weight 0.5 against 1 for each other cluster.
        again = 0
        for seed in range(2000):
            selector = ExploreSelector(db, settings, profile, DAY)
            selector.rng = Random(seed)
            low = sorted(cluster for cluster in members)[:8]
            one = selector._draw_cluster(low)
            selector.run_picks[one] += 1
            again += selector._draw_cluster(low) == one
        assert again / 2000 == pytest.approx(0.5 / 7.5, abs=0.02)


def test_explore_draws_are_reproducible_for_a_run_date():
    settings = _settings()
    profile = load_profile(ROOT / "tests/fixtures/gate/profile.yaml", settings.gate)
    with Database(":memory:") as db:
        eligible = _ranked_map(db, settings, 12)
        papers = [paper for ids in eligible.values() for paper in ids]

        def run(day):
            return [(paper.id, info["tier"]) for paper, info in
                    ExploreSelector(db, settings, profile, day).picks(papers, 5, lambda _paper: ())]

        assert run(DAY) == run(DAY)
        assert any(run(DAY) != run(DAY + timedelta(days=day)) for day in range(1, 5))


def test_explore_hit_rates_report_core_clusters_and_keep_older_cards_by_their_draw():
    settings = _settings()
    with Database(":memory:") as db:
        members = _hand_map(db, settings, _arms_layout())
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


def test_explore_prefers_clusters_you_rated_highly_and_discounts_todays_cards(mapped):
    db, settings, profile, groups, _ = mapped
    liked_cluster = max(_clusters_of(db, groups["b2"]), key=lambda cluster: (_size(db, cluster), -cluster))
    members = [row[0] for row in db.conn.execute(
        "SELECT paper_id FROM paper_clusters WHERE cluster_id = ? ORDER BY paper_id", (liked_cluster,))]
    for card_no, paper_id in enumerate(members[:3], start=1):
        _card(db, paper_id, card_no=card_no, interest=5, run_date=DAY - timedelta(days=3))
    rated = set(members[:3])
    papers = [db.get_paper(paper_id) for ids in groups.values() for paper_id in ids if paper_id not in rated]

    # The liked cluster has the highest interest, so it is the high tier, and a high draw takes it.
    selector = ExploreSelector(db, settings, profile, DAY)
    selector.rng = FixedDraws(0.0)
    (first, info), *_ = selector.picks(papers, 1, lambda _paper: ())
    assert info["id"] == liked_cluster and info["liked"] == 3 and info["kind"] == "far" and info["tier"] == "high"
    assert info["interest"] == round(selector.states[liked_cluster].interest, 3) and info["recent_cards"] == 3
    assert first.id in members

    # A card from an earlier round today counts toward `n` in a later round, and the cluster may be drawn again.
    _card(db, first.id, card_no=4)
    later = ExploreSelector(db, settings, profile, DAY)
    assert later.recent[liked_cluster] == 4
    later.rng = FixedDraws(0.0)
    [(paper, again)] = later.picks([paper for paper in papers if paper.id != first.id], 1, lambda _paper: ())
    assert again["id"] == liked_cluster and again["recent_cards"] == 4 and paper.id != first.id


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
        assert stats["discovery"]["labels"]["labeled"] == 0

        cards = read_cards(db, profile, DAY)["cards"]
        Draft202012Validator(json.loads((RESOURCES / "cards.schema.json").read_text())).validate(
            {"date": DAY.isoformat(), "status": "done", "cards": cards})
        interest = [card["why"] for card in cards if card["path"] == "interest"]
        explore = [card["why"] for card in cards if card["path"] == "explore"]
        # Screening places every paper outside the topics; Membership decides, so the Interest card fills its slot.
        assert len(interest) == 1 and len(explore) == 3
        assert not interest[0]["screening"]["adjacent"] and interest[0]["screening"]["queue_topic_id"] == "t_icl"
        assert stats["queues"]["interest.iclr/t_icl"]["cards"] == 1
        assert interest[0]["recorded"] and interest[0]["method"] == "coverage" and interest[0]["topics"][0]["id"] == "t_icl"
        assert interest[0]["coverage"]["tier"] is None and interest[0]["coverage"]["nearest_covered"] is None
        assert interest[0]["topics"][0]["score"] >= 0.5 and interest[0]["pool"] >= 1
        assert interest[0]["neighbors"] and interest[0]["neighbors"][0]["kind"] == "seed"
        assert all(why["method"] == "cluster" for why in explore)
        # A cluster may give more than one card; every cluster behind a card was offered for a label.
        assert stats["discovery"]["labels"]["failed"] == len({why["cluster"]["id"] for why in explore})
        # The run sorted clusters with the gates it trained, so their kinds come from interest shares.
        states = cluster_states(db, profile, load_models(tmp_path / "gate"))
        assert all(state.interest_share is not None for state in states.values())
        assert all(why["cluster"]["map_kind"] == states[why["cluster"]["id"]].kind for why in explore)
        assert all(why["cluster"]["interest_share"] == round(states[why["cluster"]["id"]].interest_share, 3)
                   and why["cluster"]["passed_over"] is None for why in explore)
        assert all(why["cluster"]["tier"] in TIERS for why in explore)
        assert all(why["cluster"]["interest"] == round(states[why["cluster"]["id"]].interest, 3) for why in explore)
        assert all((why["cluster"]["recent_cards"], why["cluster"]["recent_days"]) == (0, 14) for why in explore)
        # Each card counts the run's earlier picks (candidates, not only cards) from its cluster.
        assert all(why["cluster"]["run_picks"] >= sum(
            other["cluster"]["id"] == why["cluster"]["id"] for other in explore[:index]
        ) for index, why in enumerate(explore))

        liked_ref, deep_ref, read_ref = (card["ref"] for card in cards if card["path"] == "explore")
        write_feedback(db, liked_ref, interest=5)
        report = discovery_report(db)
        assert report["map"]["papers"] >= 120 and report["map"]["clusters"] >= 6
        assert report["explore_hit_rate"]["cluster"]["rated"] == 1
        assert report["explore_hit_rate"]["cluster"]["hit_rate"] == 1.0
        assert report["explore_hit_rate"]["random"] == {"rated": 0, "liked": 0, "hit_rate": None}
        assert report["liked_cards"] == report["liked_clusters"] == 1

        # A deep mark alone is engagement. A card only marked read is no response by default, and a miss once
        # `discovery.passed_over_weight` is on.
        write_feedback(db, deep_ref, deep=True)
        write_feedback(db, read_ref, read=True)
        cluster = discovery_report(db)["explore_hit_rate"]["cluster"]
        assert (cluster["rated"], cluster["liked"], cluster["hit_rate"]) == (2, 2, 1.0)
        report = discovery_report(db, passed_over=True)
        cluster = report["explore_hit_rate"]["cluster"]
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
