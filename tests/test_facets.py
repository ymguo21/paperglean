"""Topic facets: building and matching them, the allocation that spreads Interest picks over them, and their use
in selection, the daily stages and the status report."""

from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from paperglean.config import ConfigError, load_settings
from paperglean.facets import TopicFacets, collapsed, coverage, recent_cards, update_facets
from paperglean.gate import GateModels, _cap_feedback, _Example, _TopicModel
from paperglean.gate_settings import gate_settings
from paperglean.models import Bucket, PoolScore, SourceRecord, Status
from paperglean.pipeline import facets as pure
from paperglean.profile import load_profile
from paperglean.review import status_report
from paperglean.select import select_candidates
from paperglean.store.db import Database, encode_vector
from paperglean.store.facets import FacetRow

TODAY = date(2026, 11, 21)
DIRECTIONS = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def _blobs(sizes, seed=0, spread=0.05):
    """Unit vectors in tight groups around the axes, `sizes[k]` around axis k, in that order."""
    rng = np.random.default_rng(seed)
    return np.concatenate([
        DIRECTIONS[axis] + rng.normal(0, spread, size=(size, 3)) for axis, size in enumerate(sizes)
    ])


# Pure functions.

def test_facet_count_bounds_facets_by_size():
    assert pure.facet_count(200, 8, 15) == 8
    assert pure.facet_count(50, 8, 15) == 3
    assert pure.facet_count(5, 8, 15) == 1


def test_cluster_members_finds_groups_deterministically():
    vectors = _blobs([30, 20, 10])
    centroids, labels = pure.cluster_members(vectors, 3)
    again = pure.cluster_members(vectors, 3)
    assert np.array_equal(labels, again[1]) and np.allclose(centroids, again[0])
    groups = [set(labels[start:stop].tolist()) for start, stop in ((0, 30), (30, 50), (50, 60))]
    assert all(len(group) == 1 for group in groups) and len(set().union(*groups)) == 3
    assert np.allclose(np.linalg.norm(centroids, axis=1), 1)
    assert np.array_equal(pure.assign(vectors, centroids), labels)


def test_cluster_members_with_one_facet_or_too_few_members():
    centroids, labels = pure.cluster_members(_blobs([4]), 8)
    assert centroids.shape == (1, 3) and set(labels.tolist()) == {0}


def test_match_facets_keeps_ids_through_relabeling_and_retires_split_facets():
    # Same members, facet indices permuted: every facet keeps its old id.
    old = np.array([0] * 10 + [1] * 10 + [2] * 10)
    new = np.array([2] * 10 + [0] * 10 + [1] * 10)
    assert pure.match_facets(new, old, 3, [7, 8, 9]) == [8, 9, 7]
    # Old facet 9 split in two halves: the larger part continues it only if it holds half of the smaller facet.
    new = np.array([0] * 10 + [1] * 10 + [2] * 5 + [3] * 5)
    matched = pure.match_facets(new, old, 4, [7, 8, 9])
    assert matched[:2] == [7, 8] and sorted(matched[2:], key=str) == [9, None]
    # Nothing in common: every facet is new.
    assert pure.match_facets(np.array([0, 0]), np.array([0, 0]), 1, []) == [None]


def test_allocator_follows_mass_and_saturates_on_recent_cards():
    allocator = pure.FacetAllocator({1: 3, 2: 1}, {}, 0.0)
    order = []
    for _ in range(8):
        facet, explore = allocator.choose([1, 2])
        assert not explore
        allocator.record(facet, explore)
        order.append(facet)
    # Sainte-Laguë: 3:1 mass gives three picks from facet 1 for each from facet 2, not a strict rotation.
    assert order.count(1) == 6 and order.count(2) == 2 and order[:2] == [1, 1]
    # A facet that already had many recent cards waits.
    saturated = pure.FacetAllocator({1: 3, 2: 1}, {1: 10}, 0.0)
    assert saturated.choose([1, 2]) == (2, False)


def test_allocator_explores_its_share_and_only_among_available_facets():
    allocator = pure.FacetAllocator({1: 10, 2: 5, 3: 1}, {1: 2, 2: 1, 3: 0}, 0.2, picked=3, explored=0)
    # Exploration is short of 20% of the facet picks, so this pick explores the facet with the fewest cards.
    assert allocator.choose([1, 2, 3]) == (3, True)
    allocator.record(3, True)
    assert not allocator.choose([1, 2, 3])[1]
    # Only available facets take part, and None when none is.
    assert allocator.choose([2])[0] == 2
    assert allocator.choose([]) is None and allocator.choose([99]) is None
    # Over many picks exploration settles at its share.
    run = pure.FacetAllocator({1: 10, 2: 5, 3: 1}, {}, 0.2)
    flags = []
    for _ in range(50):
        facet, explore = run.choose([1, 2, 3])
        run.record(facet, explore)
        flags.append(explore)
    assert sum(flags) == 10


def test_an_owed_exploration_pick_waits_for_its_target_and_skips_unreachable_facets():
    allocator = pure.FacetAllocator({1: 3, 2: 2, 3: 1}, {1: 2, 2: 1, 3: 0}, 0.2)
    assert allocator.target() == 3
    # The target is not in this venue: a proportional pick, and exploration stays owed.
    facet, explore = allocator.choose([1, 2])
    assert not explore
    allocator.record(facet, explore)
    assert allocator.choose([1, 3]) == (3, True)
    # A facet with no paper in any venue of the run is never the target.
    unreachable = pure.FacetAllocator({1: 3, 2: 2, 3: 1}, {1: 2, 2: 1, 3: 0}, 0.2, reachable=frozenset({1, 2}))
    assert unreachable.target() == 2 and unreachable.choose([1, 2]) == (2, True)
    assert pure.FacetAllocator({1: 1}, {}, 0.2, reachable=frozenset()).target() is None


def test_allocator_copy_is_independent():
    allocator = pure.FacetAllocator({1: 1, 2: 1}, {}, 0.0)
    shadow = allocator.copy()
    shadow.record(1, False)
    assert allocator.shown == {1: 0, 2: 0} and shadow.shown == {1: 1, 2: 0}


def test_coverage_reports_the_largest_facet_against_its_mass():
    assert pure.coverage([3, 3, 3, 4], {3: 1, 4: 3}) == {
        "cards": 4, "largest_facet": 3, "largest_share": 0.75, "largest_mass_share": 0.25, "facets_covered": 2,
    }
    assert pure.coverage([], {})["largest_share"] is None
    assert collapsed({"cards": 20, "largest_share": 0.5, "largest_mass_share": 0.2})
    # A large facet getting its share is not collapse, and too few cards say nothing.
    assert not collapsed({"cards": 20, "largest_share": 0.45, "largest_mass_share": 0.34})
    assert not collapsed({"cards": 5, "largest_share": 1.0, "largest_mass_share": 0.1})
    assert not collapsed(None)


# The gate's feedback cap.

def test_feedback_positives_are_capped_relative_to_the_seeds():
    gate = gate_settings({"C": 1, "n_background": 10, "w_seed": 1, "w_pos": {4: 1, 5: 2}, "w_neg": {1: 2, 2: 1},
                          "w_deep": 1, "w_mismatch": 0, "feedback_cap": 1.0}, "gate")
    seeds = [_Example(paper_id, 1, 1.0) for paper_id in range(3)]
    rated = [_Example(10 + index, 1, 2.0) for index in range(3)]
    deep = [_Example(20, 1, 1.0)]
    positives, deep_positives, scale = _cap_feedback(seeds, rated, deep, gate)
    assert scale == pytest.approx(3 / 7)
    assert sum(example.weight for example in positives + deep_positives) == pytest.approx(3.0)
    assert _cap_feedback(seeds, rated[:1], [], gate) == (rated[:1], [], 1.0)
    assert _cap_feedback(seeds, rated, deep, replace(gate, feedback_cap=0.0)) == ([], [], 0.0)


def test_feedback_cap_is_validated():
    with pytest.raises(ConfigError, match=r"gate\.feedback_cap must be a finite nonnegative number"):
        gate_settings({"feedback_cap": -1}, "gate", load_settings(credentials=False).gate)


def test_facet_settings_are_validated(tmp_path, isolated_home):
    (isolated_home / "alice" / "settings.yaml").write_text("facets: {explore_share: 1.5}\n")
    with pytest.raises(ConfigError, match=r"facets\.explore_share must be between 0 and 1"):
        load_settings(credentials=False)
    (isolated_home / "alice" / "settings.yaml").write_text("facets: {max_facets: 0}\n")
    with pytest.raises(ConfigError, match=r"facets\.max_facets"):
        load_settings(credentials=False)


# Storage, building and matching across rebuilds.

def _settings():
    settings = load_settings(credentials=False)
    return replace(settings, embedding=replace(settings.embedding, dimensions=3))


def _profile(settings):
    loaded = load_profile("tests/fixtures/profile_with_seeds.yaml", settings.gate)
    return replace(loaded, topics=(loaded.active_topics[0],), paths={"interest": True, "explore": False},
                   quotas={"interest": {"iclr": 1}, "explore": {}})


def _paper(db, settings, title, vector, *, bucket=Bucket.CONFERENCE, status=Status.EMBEDDED, venue="ICLR"):
    paper_id = db.upsert_paper(SourceRecord(
        title=title, abstract="Abstract", authors=(),
        paper_date=TODAY - timedelta(days=1 if bucket == Bucket.ARXIV else 30),
        bucket=bucket, source="fixture", source_id=title, url="https://example.test/paper",
        venue=None if bucket == Bucket.ARXIV else venue, venue_year=2026,
    ))
    db.save_embedding(paper_id, settings.embedding.space, np.asarray(vector, dtype=np.float32))
    if status != Status.INGESTED:
        db.set_status(paper_id, status)
    return paper_id


def _models(settings, topic_id, coefficients=(1.0, 1.0, 1.0), intercept=-0.5):
    """A membership model that accepts every paper near the positive octant."""
    model = _TopicModel(np.array(coefficients), intercept)
    return GateModels(model_version="v", embedding_model=settings.embedding.space, topics={topic_id: model},
                      membership={topic_id: model})


def _pool(db, settings, sizes, seed=0):
    return [_paper(db, settings, f"Paper {seed}-{index}", vector) for index, vector in enumerate(_blobs(sizes, seed))]


def test_store_keeps_continued_facet_ids_and_retires_the_rest():
    with Database(":memory:") as db:
        centroid = encode_vector(np.ones(3, dtype=np.float32))
        first = db.replace_topic_facets("t", [FacetRow(None, centroid, 5, ["a"]), FacetRow(None, centroid, 3, ["b"])],
                                        built_on=TODAY, embedding_model="m", dim=3, members=8)
        assert first == [1, 2]
        db.conn.execute("UPDATE topic_facets SET label = 'Named' WHERE id = 1")
        second = db.replace_topic_facets("t", [FacetRow(1, centroid, 6, ["a2"]), FacetRow(None, centroid, 4, [])],
                                         built_on=TODAY + timedelta(days=7), embedding_model="m", dim=3, members=10)
        assert second == [1, 3]
        facets = db.topic_facets("t")
        assert [(facet.id, facet.members, facet.label, facet.created_on) for facet in facets] == [
            (1, 6, "Named", TODAY.isoformat()), (3, 4, None, (TODAY + timedelta(days=7)).isoformat()),
        ]
        assert db.conn.execute("SELECT retired_on FROM topic_facets WHERE id = 2").fetchone()[0] == "2026-11-28"
        build = db.facet_build("t")
        assert (build.built_on, build.members, build.dim) == ("2026-11-28", 10, 3)
        assert db.topic_facets("other") == [] and db.facet_build("other") is None


def test_update_facets_builds_then_reuses_and_keeps_ids_across_a_rebuild():
    settings = _settings()
    profile = _profile(settings)
    topic_id = profile.active_topics[0].id
    with Database(":memory:") as db:
        _pool(db, settings, [60, 40, 20])
        # A paper the membership model rejects is no member.
        outsider = _paper(db, settings, "Outsider", [-1.0, -1.0, -1.0])
        models = _models(settings, topic_id)
        facets, stats = update_facets(db, settings, profile, models, TODAY)
        built = facets[topic_id]
        assert stats[topic_id] == {"status": "rebuilt", "facets": len(built.ids), "members": 120}
        assert outsider not in built.facet_of and sum(built.mass.values()) == 120
        assert 3 <= len(built.ids) <= settings.facets.max_facets
        assert all(facet.keywords is not None for facet in db.topic_facets(topic_id))

        again, stats = update_facets(db, settings, profile, models, TODAY + timedelta(days=1))
        assert stats[topic_id]["status"] == "current"
        assert again[topic_id].ids == built.ids and again[topic_id].facet_of == built.facet_of

        rebuilt, stats = update_facets(db, settings, profile, models, TODAY + timedelta(days=2), rebuild=True)
        assert stats[topic_id]["status"] == "rebuilt"
        # The same members cluster the same way, so every facet keeps its id.
        assert rebuilt[topic_id].ids == built.ids and rebuilt[topic_id].facet_of == built.facet_of


def test_update_facets_rebuilds_when_membership_grows_and_skips_topics_without_members():
    settings = _settings()
    profile = _profile(settings)
    topic_id = profile.active_topics[0].id
    with Database(":memory:") as db:
        _pool(db, settings, [30, 0, 0])
        models = _models(settings, topic_id)
        first, _ = update_facets(db, settings, profile, models, TODAY)
        _pool(db, settings, [0, 30, 0], seed=1)
        grown, stats = update_facets(db, settings, profile, models, TODAY + timedelta(days=1))
        assert stats[topic_id]["status"] == "rebuilt" and stats[topic_id]["members"] == 60
        # The old group keeps its facet id; the new group gets a new one.
        old_ids = set(first[topic_id].ids)
        assert old_ids & set(grown[topic_id].ids) and set(grown[topic_id].ids) - old_ids

        constant = _models(settings, topic_id, coefficients=(0.0, 0.0, 0.0), intercept=0.0)
        assert update_facets(db, settings, profile, constant, TODAY)[1][topic_id]["status"] == "no_members"
        fewer = replace(settings, facets=replace(settings.facets, max_facets=1))
        _, stats = update_facets(db, settings, profile, models, TODAY + timedelta(days=1))
        assert stats[topic_id]["status"] == "current"
        _, stats = update_facets(db, fewer, profile, models, TODAY + timedelta(days=1))
        assert (stats[topic_id]["status"], stats[topic_id]["facets"]) == ("rebuilt", 1)
        nobody = _models(settings, topic_id, intercept=-100.0)
        facets, stats = update_facets(db, settings, profile, nobody, TODAY + timedelta(days=2))
        assert facets == {} and stats[topic_id] == {"status": "no_members", "facets": 0, "members": 0}
        assert update_facets(db, settings, profile, None, TODAY) == ({}, {})


# Selection.

def _scores(db, settings, topic_id, paper_ids, score):
    return [
        PoolScore(paper_id=paper_id, gate_score=score(paper_id), topic_scores={topic_id: score(paper_id)},
                  gate_model_version="v")
        for paper_id in paper_ids
    ]


def _screen(db, paper_id, day, topic_id, selection=None, *, placed="queue"):
    """A passed screening picked by `topic_id`'s queue; `placed` is the topic screening put it under ("queue": the
    same topic)."""
    db.insert_screening(
        paper_id=paper_id, run_date=day, path="interest", queue="interest.iclr", queue_topic=topic_id, queue_pos=1,
        gate_score=0.9, gate_topic_id=topic_id, llm_model="offline", profile_hash="hash", output={}, quality=4,
        score_capped=False, topic_id=topic_id if placed == "queue" else placed, suggested_topic=None, passed=True, reject_reason=None, tokens_in=0,
        tokens_cached=0, tokens_out=0, selection=selection,
    )
    db.set_status(paper_id, Status.CARDED)


def test_interest_picks_spread_over_facets_in_proportion_instead_of_following_the_score():
    settings = replace(_settings(), try_factor=3)
    settings = replace(settings, facets=replace(settings.facets, explore_share=0.0, max_facets=3))
    profile = _profile(settings)
    topic_id = profile.active_topics[0].id
    with Database(":memory:") as db:
        ids = _pool(db, settings, [60, 40, 20])
        dense, middle = ids[:60], ids[60:100]
        models = _models(settings, topic_id)
        facets, _ = update_facets(db, settings, profile, models, TODAY)
        # The score prefers the dense group: plain score order would take three papers from it.
        score = lambda paper_id: 0.9 if paper_id in dense else 0.6 if paper_id in middle else 0.5  # noqa: E731
        scores = _scores(db, settings, topic_id, ids, score)
        plain = select_candidates(db, settings, profile, scores, TODAY)
        assert all(candidate.paper_id in dense for candidate in plain)

        candidates = select_candidates(db, settings, profile, scores, TODAY, facets=facets)
        again = select_candidates(db, settings, profile, scores, TODAY, facets=facets)
        assert [c.paper_id for c in candidates] == [c.paper_id for c in again]
        first, *spares = candidates
        assert first.paper_id in dense
        # The spares follow the allocation too: the middle facet next, then a tie between the dense facet (one pick)
        # and the small one (none), which goes to the larger mass. The spares do not count as shown.
        assert spares[0].paper_id in middle and spares[1].paper_id in dense
        assert spares[1].selection["facet"]["recent"] == 1
        facet = first.selection["facet"]
        assert facet == {"id": facets[topic_id].facet_of[first.paper_id], "member": True, "share": 0.5,
                         "recent": 0, "explore": False}

        # Once the dense facet has had recent cards, the first pick moves to the next facet.
        for paper_id in dense[:3]:
            _screen(db, paper_id, TODAY - timedelta(days=1), topic_id)
        recent = recent_cards(db, settings, facets[topic_id], TODAY)
        assert sum(recent.shown.values()) == 3 and recent.picked == 0
        later = select_candidates(db, settings, profile, scores, TODAY, facets=facets)
        assert later[0].paper_id in middle


def test_an_exploration_pick_waits_for_a_venue_that_has_its_starved_facet():
    """Five venues a day; the starved facet has papers only in the fourth, so the first venues pay no exploration."""
    settings = replace(_settings(), try_factor=1)
    settings = replace(settings, facets=replace(settings.facets, explore_share=0.2, max_facets=3))
    profile = _profile(settings)
    topic_id = profile.active_topics[0].id
    profile = replace(profile, quotas={"interest": {"arxiv": 1, "iclr": 1, "icml": 1, "neurips": 1, "jmlr": 1},
                                       "explore": {}})
    venues = {
        # (bucket, venue): papers per facet direction (dense, middle, starved)
        (Bucket.ARXIV, None): (6, 0, 0), (Bucket.CONFERENCE, "ICLR"): (6, 6, 0),
        (Bucket.CONFERENCE, "NeurIPS"): (6, 6, 8), (Bucket.CONFERENCE, "ICML"): (6, 6, 0),
        (Bucket.JOURNAL, "JMLR"): (16, 8, 8),
    }
    with Database(":memory:") as db:
        by_facet = {0: [], 1: [], 2: []}
        rng = np.random.default_rng(1)
        for (bucket, venue), counts in venues.items():
            for axis, count in enumerate(counts):
                for index in range(count):
                    vector = DIRECTIONS[axis] + rng.normal(0, 0.05, 3)
                    title = f"{venue or 'arXiv'} {axis} {index}"
                    by_facet[axis].append(_paper(db, settings, title, vector, bucket=bucket, venue=venue))
        facets = update_facets(db, settings, profile, _models(settings, topic_id), TODAY)[0][topic_id]
        assert len(facets.ids) == 3
        facet = {axis: facets.facet_of[papers[0]] for axis, papers in by_facet.items()}
        # Recent cards: the dense facet had two, the middle one one, the starved one none.
        for paper_id in (*by_facet[0][:2], by_facet[1][0]):
            _screen(db, paper_id, TODAY - timedelta(days=1), topic_id)
        ids = [paper_id for papers in by_facet.values() for paper_id in papers]
        scores = _scores(db, settings, topic_id, ids, lambda paper_id: 0.9 if paper_id in by_facet[0] else 0.5)
        candidates = select_candidates(db, settings, profile, scores, TODAY, facets={topic_id: facets})
        picks = {candidate.queue: candidate.selection["facet"] for candidate in candidates}
        assert list(picks) == ["interest.arxiv", "interest.iclr", "interest.icml", "interest.neurips",
                               "interest.jmlr"]
        # Exploration is owed from the first pick, but the starved facet first appears at NeurIPS.
        assert [picks[queue]["explore"] for queue in picks] == [False, False, False, True, False]
        assert picks["interest.neurips"]["id"] == facet[2]
        assert picks["interest.arxiv"]["id"] == facet[0]


def test_a_slot_without_member_papers_stays_empty_and_is_reported():
    settings = replace(_settings(), try_factor=3)
    profile = _profile(settings)
    topic_id = profile.active_topics[0].id
    with Database(":memory:") as db:
        ids = _pool(db, settings, [30, 0, 0])
        facets, _ = update_facets(db, settings, profile, _models(settings, topic_id), TODAY)
        for paper_id in ids[1:]:
            _screen(db, paper_id, TODAY - timedelta(days=60), topic_id)
        outsider = _paper(db, settings, "Outsider", [-1.0, -1.0, -1.0])
        scores = _scores(db, settings, topic_id, [ids[0], outsider], lambda paper_id: 0.9 if paper_id == outsider else 0.4)
        exhausted: set[str] = set()
        candidates = select_candidates(db, settings, profile, scores, TODAY, facets=facets, exhausted=exhausted)
        # The one member left is the only candidate, though the outsider scores higher and the slot may try three.
        assert [candidate.paper_id for candidate in candidates] == [ids[0]]
        assert exhausted == {f"interest.iclr/{topic_id}"}
        # Without facets (no usable membership boundary) the topic keeps its score order, outsider first.
        plain = select_candidates(db, settings, profile, scores, TODAY, exhausted=(none := set()))
        assert [candidate.paper_id for candidate in plain] == [outsider, ids[0]] and none == set()


def test_status_lists_a_slot_that_ran_out_of_member_papers():
    from paperglean.review import _queue_fill

    item = {"cards": 1, "quota": 2, "adjacent": 0}
    assert _queue_fill(item) == {"cards": 1, "quota": 2, "adjacent": 0, "filled": False}
    assert _queue_fill({**item, "out_of_members": True})["out_of_members"] is True
    assert "out_of_members" not in _queue_fill({**item, "out_of_members": False})


def test_an_out_of_members_mark_carries_over_but_does_not_end_a_slot():
    from paperglean.pipeline.queues import plan_queues
    from paperglean.pipeline.state import QueueStats

    entry = QueueStats.open(2, {"screen_failed": 0, "permanent_extract_failed": 0, "out_of_members": True})
    assert entry.out_of_members and entry.to_json()["out_of_members"] is True
    for extra in (False, True):
        plan = plan_queues({"s": entry}, 3, extra=extra)
        assert not plan.done("s", entry) and plan.remaining["s"] == 6
    # Older runs stored no such key: nothing carries over.
    assert not QueueStats.open(2, {"screen_failed": 0, "permanent_extract_failed": 0}).out_of_members


def test_recent_cards_count_exploration_from_stored_evidence():
    settings = _settings()
    profile = _profile(settings)
    topic_id = profile.active_topics[0].id
    with Database(":memory:") as db:
        ids = _pool(db, settings, [30, 20, 0])
        facets = update_facets(db, settings, profile, _models(settings, topic_id), TODAY)[0][topic_id]
        _screen(db, ids[0], TODAY, topic_id, {"facet": {"id": 1, "member": True, "explore": True}})
        _screen(db, ids[1], TODAY - timedelta(days=1), topic_id, {"facet": {"id": 1, "member": True, "explore": False}})
        _screen(db, ids[2], TODAY - timedelta(days=2), topic_id, {"facet": {"id": 1, "member": False}})
        _screen(db, ids[3], TODAY - timedelta(days=settings.facets.recent_days), topic_id)
        recent = recent_cards(db, settings, facets, TODAY)
        assert (sum(recent.shown.values()), recent.picked, recent.explored) == (3, 2, 1)


def test_only_cards_that_belong_to_the_topic_count_as_shown():
    settings = _settings()
    profile = _profile(settings)
    topic_id = profile.active_topics[0].id
    with Database(":memory:") as db:
        ids = _pool(db, settings, [30, 0, 0])
        facets = update_facets(db, settings, profile, _models(settings, topic_id), TODAY)[0][topic_id]
        outsiders = [_paper(db, settings, f"Outsider {index}", [-1.0, -1.0, -1.0]) for index in range(3)]
        # A member that screening placed elsewhere still belongs to the topic.
        _screen(db, ids[0], TODAY, topic_id, placed=None)
        # A fallback pick that is no member, placed outside the topic: not charged to any facet.
        _screen(db, outsiders[0], TODAY, topic_id, {"facet": {"id": facets.ids[0], "member": False}}, placed=None)
        _screen(db, outsiders[1], TODAY, topic_id, placed="t_other")
        # A non-member that screening placed under the topic belongs to it.
        _screen(db, outsiders[2], TODAY, topic_id, placed=topic_id)
        recent = recent_cards(db, settings, facets, TODAY)
        assert sum(recent.shown.values()) == 2


# The collapse indicator in the status report.

def test_status_report_flags_a_topic_whose_cards_crowd_into_one_facet(tmp_path):
    settings = _settings()
    profile = _profile(settings)
    topic_id = profile.active_topics[0].id
    with Database(":memory:") as db:
        ids = _pool(db, settings, [20, 20, 20])
        facets = update_facets(db, settings, profile, _models(settings, topic_id), TODAY)[0][topic_id]
        for paper_id in ids[:12]:
            _screen(db, paper_id, TODAY, topic_id)
        recent = coverage(db, settings, facets)
        assert recent["cards"] == 12 and recent["largest_share"] == 1.0 and recent["facets_covered"] == 1
        run_id = db.start_run("daily")
        db.finish_run(run_id, stats={"run_date": TODAY.isoformat(), "queues": {}, "facets": {
            topic_id: {"status": "current", "facets": len(facets.ids), "members": 60, "picks": {}, "recent": recent},
        }})
        report = status_report(db, TODAY, tmp_path, profile=profile)["topic_facets"]
        assert report[topic_id]["attention"] == ["facet_collapse"]
        assert report[topic_id]["recent_cards"] == recent
        # Runs stored before facets existed report nothing.
        older = db.start_run("daily")
        db.finish_run(older, stats={"run_date": TODAY.isoformat(), "queues": {}})
        assert status_report(db, TODAY, tmp_path, profile=profile)["topic_facets"] == report


def test_topic_facets_record_fields():
    facets = TopicFacets("t", [5, 6], pure.normalize(DIRECTIONS[:2]), {1: 5, 2: 5, 3: 6}, "current")
    assert facets.mass == {5: 2, 6: 1}
    assert facets.nearest(np.array([[0.1, 1.0, 0.0]])) == [6]


def _stage_inputs(monkeypatch):
    """Settings, profile (one topic, one ICLR Interest slot with the default try budget) and fake extraction and
    screening for running the daily stages on a small pool."""
    import json
    from pathlib import Path

    from paperglean.models import Extraction, ExtractionMethod, Screening

    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=3))
    profile = _profile(settings)
    output = json.loads((Path(__file__).parent / "fixtures/screen/matched.json").read_text())
    output["topic"]["topic_id"] = profile.active_topics[0].id
    monkeypatch.setattr("paperglean.daily.extract_paper", lambda _db, _http, _settings, paper_id: Extraction(
        paper_id=paper_id, method=ExtractionMethod.HTML))
    monkeypatch.setattr("paperglean.daily.screen_paper", lambda paper, *_args, **_kwargs: Screening(
        paper_id=paper.id, llm_model="offline", profile_hash=profile.hash, output=output))
    return settings, profile


def test_a_slot_that_runs_out_of_member_papers_still_screens_the_ones_it_picked(monkeypatch):
    from paperglean.daily import open_run, pick_candidates, plan_round, screen_candidates

    settings, profile = _stage_inputs(monkeypatch)
    topic_id = profile.active_topics[0].id
    slot = f"interest.iclr/{topic_id}"
    with Database(":memory:") as db:
        member = _paper(db, settings, "Member", [1.0, 0.0, 0.0])
        outsiders = [_paper(db, settings, f"Outsider {index}", [-1.0, -1.0, -0.5 * index]) for index in range(3)]
        facets, facet_stats = update_facets(db, settings, profile, _models(settings, topic_id), TODAY)
        assert list(facets[topic_id].facet_of) == [member]
        scores = _scores(db, settings, topic_id, [member, *outsiders], lambda _: 0.5)
        run = open_run(db, settings, profile, TODAY, force=False, extra=False)
        run.stats.facets = facet_stats
        plan = plan_round(run)
        assert plan.remaining[slot] == settings.try_factor
        candidates = pick_candidates(run, scores, plan, facets=facets)
        assert [candidate.paper_id for candidate in candidates] == [member]
        screen_candidates(run, candidates, plan)
        entry = run.stats.queues[slot]
        assert (entry.screened, entry.cards, entry.out_of_members) == (1, 1, True)


def test_later_runs_of_the_day_check_the_venue_again(monkeypatch, caplog):
    from paperglean.daily import FILLED_NOTICE, open_run, pick_candidates, plan_round, publish_cards, screen_candidates

    settings, profile = _stage_inputs(monkeypatch)
    topic_id = profile.active_topics[0].id
    slot = f"interest.iclr/{topic_id}"
    models = _models(settings, topic_id)

    def run_once(db, ids, *, force=False, extra=False):
        facets, facet_stats = update_facets(db, settings, profile, models, TODAY)
        run = open_run(db, settings, profile, TODAY, force=force, extra=extra)
        run.stats.facets = facet_stats
        plan = plan_round(run)
        candidates = pick_candidates(run, _scores(db, settings, topic_id, ids, lambda _: 0.5), plan, facets=facets)
        screen_candidates(run, candidates, plan)
        publish_cards(run, facets)
        return run.stats.queues[slot], candidates

    with Database(":memory:") as db:
        member = _paper(db, settings, "Member", [1.0, 0.0, 0.0])
        outsider = _paper(db, settings, "Outsider", [-1.0, -1.0, -1.0])
        entry, _ = run_once(db, [member, outsider])
        assert (entry.cards, entry.out_of_members) == (1, True)
        # A forced run finds the venue still without papers of the topic: nothing to screen, and it says so.
        entry, candidates = run_once(db, [outsider], force=True)
        assert candidates == [] and entry.out_of_members
        assert any(record.getMessage() == FILLED_NOTICE for record in caplog.records)
        # The venue gains a member paper (a new ingest): an extra round picks and screens it.
        caplog.clear()
        added = _paper(db, settings, "New member", [0.9, 0.1, 0.0])
        entry, candidates = run_once(db, [outsider, added], extra=True)
        assert [candidate.paper_id for candidate in candidates] == [added]
        assert entry.cards == 2 and not any(record.getMessage() == FILLED_NOTICE for record in caplog.records)
