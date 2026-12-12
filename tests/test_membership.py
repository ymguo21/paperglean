import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import yaml

from paperglean.config import ConfigError, load_settings
from paperglean.membership import (
    MembershipTrainingError,
    assign_members,
    explore_auc,
    load_models,
    members,
    membership_status,
    train_membership,
)
from paperglean.models import Bucket, SourceRecord, Status
from paperglean.profile import load_profile
from paperglean.review import status_report
from paperglean.select import explore_candidates
from paperglean.membership import profile_seed_ids, resolve_profile_seeds
from paperglean.sources.ingest import ingest_list
from paperglean.paths import user_paths
from paperglean.store.db import Database, utc_now

TODAY = date(2026, 11, 21)
PROFILE_FILE = Path(__file__).parent / "fixtures/gate/profile.yaml"


def _record(title, *, arxiv_id=None):
    return SourceRecord(
        title=title, abstract="Abstract", authors=(), paper_date=TODAY,
        bucket=Bucket.ARXIV, source="arxiv", source_id=arxiv_id or title,
        url="https://example.org/paper", arxiv_id=arxiv_id,
    )


def _paper(db, title, model, vector, **metadata):
    paper_id = db.upsert_paper(replace(_record(title), **metadata))
    db.save_embedding(paper_id, model, np.array(vector, dtype=np.float32))
    db.set_status(paper_id, Status.EMBEDDED)
    return paper_id


def _feedback(db, paper_id, interest, llm_topic, queue_topic, *, queue="interest.arxiv"):
    db.set_status(paper_id, Status.CARDED)
    db.conn.execute("INSERT INTO feedback (paper_id, interest, deep_marked_at, updated_at) VALUES (?, ?, ?, ?)",
                    (paper_id, interest, utc_now(), utc_now()))
    db.conn.execute(
        """
        INSERT INTO screenings (paper_id, run_date, path, queue, queue_topic, gate_score, gate_topic_id,
                                llm_model, profile_hash, output_json, quality, topic_id, passed, card_no)
        VALUES (?, ?, ?, ?, ?, 0.8, ?, 'model', 'hash', '{}', 4, ?, 1, ?)
        """,
        (paper_id, TODAY.isoformat(), queue.split(".")[0], queue, queue_topic, queue_topic, llm_topic, paper_id),
    )


def _beta_only(settings, **gate):
    profile = load_profile(PROFILE_FILE, settings.gate)
    beta = profile.topics[1]
    return replace(profile, topics=(replace(beta, gate=replace(beta.gate, **gate)),))


class SeedEmbedder:
    def __init__(self):
        self.texts = []

    def embed(self, texts):
        self.texts.extend(texts)
        return np.repeat([[1.0, 0.0]], len(texts), axis=0)


def _two_dimensions():
    defaults = load_settings()
    return replace(defaults, embedding=replace(defaults.embedding, dimensions=2))


def test_membership_learns_from_seeds_only_and_reports(tmp_path):
    settings = _two_dimensions()
    profile = load_profile(PROFILE_FILE, settings.gate)
    model_name = settings.embedding.model
    resolved_refs = []

    def resolve(ref):
        resolved_refs.append(ref)
        if ref == "arxiv:2611.00001v2":
            return _record("Alpha seed 1", arxiv_id="2611.00001")
        return None

    with Database(":memory:") as db:
        for index in range(2, 6):
            _paper(db, f"Alpha seed {index}", model_name, [1, 0])
        for index in range(1, 6):
            _paper(db, f"Beta seed {index}", model_name, [-1, 0])
        alpha = _paper(db, "Alpha paper", model_name, [1, 0.1])
        beta = _paper(db, "Beta paper", model_name, [-1, 0.1])
        middle = _paper(db, "Unrelated paper", model_name, [0, 1])
        liked = [_paper(db, f"Liked {index}", model_name, [0.2, 1]) for index in range(5)]
        disliked = [_paper(db, f"Disliked {index}", model_name, [1, 0.2]) for index in range(5)]
        client = SeedEmbedder()
        models = train_membership(db, settings, profile, client, resolve, tmp_path / "without")
        # Feedback of any kind leaves the models exactly as they were.
        for paper_id in liked:
            _feedback(db, paper_id, 5, "t_alpha", "t_alpha")
        for paper_id in disliked:
            _feedback(db, paper_id, 1, "t_alpha", "t_alpha")
        again = train_membership(db, settings, profile, client, resolve, tmp_path)
        for topic_id, model in models.topics.items():
            assert np.allclose(again.topics[topic_id].coefficients, model.coefficients)
        found = members(db, settings, again)

        assert resolved_refs[:2] == ["arxiv:2611.00001v2", "title: Missing seed"]
        assert client.texts[0] == "Alpha seed 1\nAbstract"
        seed_id = db.find_paper_by_title("Alpha seed 1").id
        assert alpha in found["t_alpha"] and beta in found["t_beta"]
        assert middle not in found["t_alpha"] and middle not in found["t_beta"]
        # Seeds are nobody's Members; a paper belongs to one topic only.
        assert seed_id not in found["t_alpha"] and not set(found["t_alpha"]) & set(found["t_beta"])
        assert found["t_alpha"][alpha] >= 0.5

        report = yaml.safe_load((tmp_path / "t_alpha.yaml").read_text())
        assert set(report) == {
            "topic_id", "name", "model_version", "hyperparameters", "seeds", "positives", "negatives", "metrics",
            "members",
        }
        assert report["members"] == len(found["t_alpha"])
        assert report["seeds"][0] == {"ref": "arxiv:2611.00001v2", "paper_id": seed_id, "title": "Alpha seed 1",
                                      "status": "ok"}
        assert report["seeds"][-1] == {"ref": "title: Missing seed", "status": "not_found"}
        assert report["hyperparameters"] == {
            "C": 2.0, "penalty": "l2", "n_background": 100, "w_seed": 1.5, "w_background": 7.5 / 18,
        }
        assert report["positives"] == {"seeds": 5, "total_weight": 7.5}
        assert report["negatives"] == {"background": 18, "background_total_weight": 7.5}
        assert report["metrics"]["pool_top10"][0].startswith("Alpha")
        assert membership_status(tmp_path)[0]["seeds_missing"] == 1
        assert membership_status(tmp_path)[0]["members"] == len(found["t_alpha"])
        model_file = tmp_path / "models" / f"{again.model_version}.json"
        parameters = json.loads(model_file.read_text())["topics"]
        assert parameters.keys() == {"t_alpha", "t_beta"}

        loaded = load_models(tmp_path)
        assert (loaded.model_version, loaded.embedding_model) == (again.model_version, again.embedding_model)
        assert loaded.seed_ids == frozenset()
        for topic_id, model in again.topics.items():
            assert np.allclose(loaded.topics[topic_id].coefficients, model.coefficients)
        (tmp_path / "models" / "2000-01-01T00:00:00.000000Z.json").write_text(json.dumps(
            {"model_version": "old", "embedding_model": "old", "topics": {}}
        ))
        (tmp_path / "t_beta.yaml").unlink()
        assert load_models(tmp_path).topics.keys() == {"t_alpha"}
        (tmp_path / "t_alpha.yaml").unlink()
        assert load_models(tmp_path) is None


def test_load_models_without_trained_models(tmp_path):
    assert load_models(tmp_path) is None


def test_a_paper_belongs_to_the_topic_that_gives_it_the_highest_probability():
    from paperglean.membership import _TopicModel

    models = {"t_a": _TopicModel(np.array([4.0, 0.0]), 0.0), "t_b": _TopicModel(np.array([0.0, 4.0]), 0.0),
              "t_c": _TopicModel(np.zeros(2), 0.0)}
    ids = np.array([1, 2, 3, 4])
    matrix = np.array([[1.0, 0.2], [0.2, 1.0], [-1.0, -1.0], [1.0, 1.0]])
    found = assign_members(ids, matrix, models, exclude=frozenset({4}))
    # Paper 4 would belong to both, but it is a Seed; t_c separates nothing, so it has no Members.
    assert found == {"t_a": {1: pytest.approx(float(1 / (1 + np.exp(-4))))},
                     "t_b": {2: pytest.approx(float(1 / (1 + np.exp(-4))))}, "t_c": {}}


def test_membership_rejects_aliases_for_same_seed_and_reports_missing_refs(tmp_path):
    settings = load_settings()
    profile = load_profile(PROFILE_FILE, settings.gate)
    alpha = replace(
        profile.topics[0],
        seeds=(
            "arxiv:2611.00001", "title: Same seed", "title: Third seed",
            "title: Fourth seed", "title: Fifth seed", "title: Missing seed",
        ),
    )
    profile = replace(profile, topics=(alpha,))
    with Database(":memory:") as db:
        db.upsert_paper(_record("Same seed", arxiv_id="2611.00001v2"))
        for title in ("Third seed", "Fourth seed", "Fifth seed"):
            db.upsert_paper(_record(title))

        def resolve(ref):
            assert ref == "title: Missing seed"
            return None

        with pytest.raises(MembershipTrainingError, match=r"found 4.*Missing seed"):
            train_membership(db, settings, profile, SeedEmbedder(), resolve, tmp_path)
        assert not membership_status(tmp_path)
        assert not (tmp_path / "models").exists()


def test_doi_seeds_are_found_in_the_pool_by_doi_whatever_its_case(tmp_path):
    settings = load_settings()
    profile = load_profile(PROFILE_FILE, settings.gate)
    alpha = replace(profile.topics[0], seeds=(
        "doi:10.1038/S41592-024-02523-Z", "title: Third seed", "title: Fourth seed", "title: Fifth seed",
        "doi:10.1101/2024.12.16.628673",
    ))
    profile = replace(profile, topics=(alpha,))
    with Database(":memory:") as db:
        db.upsert_paper(replace(_record("Journal seed"), doi="10.1038/s41592-024-02523-z"))
        for title in ("Third seed", "Fourth seed", "Fifth seed"):
            db.upsert_paper(_record(title))
        asked = []

        def resolve(ref):
            asked.append(ref)
            return replace(_record("Preprint seed"), doi="10.1101/2024.12.16.628673")

        seeds = resolve_profile_seeds(db, profile, resolve)["t_alpha" if alpha.id == "t_alpha" else alpha.id]
        assert asked == ["doi:10.1101/2024.12.16.628673"]
        assert seeds["doi:10.1038/S41592-024-02523-Z"].title == "Journal seed"
        assert seeds["doi:10.1101/2024.12.16.628673"].doi == "10.1101/2024.12.16.628673"
        assert db.find_paper_id_by_doi("10.1101/2024.12.16.628673") == seeds["doi:10.1101/2024.12.16.628673"].id


def test_a_model_without_background_has_no_members(tmp_path):
    settings = _two_dimensions()
    profile = _beta_only(settings, n_background=0)
    with Database(":memory:") as db:
        for index in range(1, 6):
            _paper(db, f"Beta seed {index}", settings.embedding.model, [-1, 0])
        _paper(db, "Candidate", settings.embedding.model, [-1, 0])
        models = train_membership(db, settings, profile, SeedEmbedder(), lambda ref: None, tmp_path)
        assert members(db, settings, models) == {"t_beta": {}}
        assert yaml.safe_load((tmp_path / "t_beta.yaml").read_text())["metrics"]["seed_loo"] is None


def test_resolved_journal_seeds_are_never_members_or_candidates(tmp_path):
    settings = _two_dimensions()
    profile = load_profile(PROFILE_FILE, settings.gate)
    _, active = profile.topics
    inactive = replace(profile.topics[0], active=False, seeds=("title: Inactive seed",))
    profile = replace(profile, topics=(active, inactive))

    def resolve(ref):
        if ref == "title: Beta seed 1":
            return replace(_record("Beta seed 1"), bucket=Bucket.JOURNAL, source="pubmed", venue="JMLR")
        return None

    with Database(":memory:") as db:
        for index in range(2, 6):
            _paper(db, f"Beta seed {index}", settings.embedding.model, [-1, 0])
        inactive_id = _paper(db, "Inactive seed", settings.embedding.model, [-1, 0])
        seed = replace(_record("Beta seed 1"), bucket=Bucket.JOURNAL, source="jmlr", venue="JMLR")
        actual = db.upsert_paper(replace(seed, title="Real ingestion"))
        db.save_embedding(actual, settings.embedding.model, np.array([1.0, 0.0]))
        db.set_status(actual, Status.EMBEDDED)
        db.finish_run(db.start_run("ingest:jmlr"))
        models = train_membership(db, settings, profile, SeedEmbedder(), resolve, tmp_path)
        seed_id = db.find_paper_by_title(seed.title).id
        assert {seed_id, inactive_id} <= models.seed_ids
        assert membership_status(tmp_path)[0]["seeds_ok"] == 5
        assert not {seed_id, inactive_id} & set(members(db, settings, models)["t_beta"])
        explore_only = replace(profile, paths={**profile.paths, "interest": False})
        candidates = explore_candidates(db, {"jmlr"}, excluded=profile_seed_ids(db, explore_only), min_percentile=0.9)
        assert candidates == {"jmlr": [actual]}
        assert ingest_list(db)[0]["papers"] == 1
        assert status_report(db, TODAY, tmp_path, profile=profile)["pool"] == {"journal": 1}
        assert db.upsert_paper(seed) == seed_id
        assert ingest_list(db)[0]["papers"] == 2


def test_explore_auc_ignores_unscored_feedback():
    with Database(":memory:") as db:
        for title, score, interest in (
            ("Scored positive", 0.8, 5),
            ("Scored negative", 0.2, 1),
            ("Unscored positive", None, 4),
            ("Unscored negative", None, 2),
        ):
            paper_id = db.upsert_paper(_record(title))
            db.conn.execute("""
                INSERT INTO screenings (paper_id, run_date, path, queue, queue_topic, gate_score,
                                        llm_model, profile_hash, output_json, quality, passed)
                VALUES (?, ?, 'explore', 'explore.jmlr', NULL, ?, 'model', 'hash', '{}', 4, 1)
            """, (paper_id, TODAY.isoformat(), score))
            db.conn.execute("INSERT INTO feedback (paper_id, interest, updated_at) VALUES (?, ?, ?)",
                            (paper_id, interest, utc_now()))

        assert explore_auc(db) == {"auc": 1.0, "positive": 1, "negative": 1}


def test_explore_auc_counts_engaged_cards_against_disliked_and_passed_over_ones():
    cases = {
        # title: (gate score, interest, read, deep marked)
        "Deep, unrated": (0.9, None, 0, True),
        "Rated 4": (0.7, 4, 0, False),
        "Rated 1": (0.1, 1, 1, False),
        "Read only": (0.3, None, 1, False),
        "Rated 3, read": (0.8, 3, 1, False),
        "Rated 3, unread": (0.95, 3, 0, False),
        "Deep, rated 3, unread": (0.95, 3, 0, True),
    }
    with Database(":memory:") as db:
        for card_no, (title, (score, interest, read, deep)) in enumerate(cases.items(), start=1):
            paper_id = db.upsert_paper(_record(title))
            db.conn.execute("""
                INSERT INTO screenings (paper_id, run_date, path, queue, queue_topic, gate_score,
                                        llm_model, profile_hash, output_json, quality, passed, card_no)
                VALUES (?, ?, 'explore', 'explore.jmlr', NULL, ?, 'model', 'hash', '{}', 4, 1, ?)
            """, (paper_id, TODAY.isoformat(), score, card_no))
            db.conn.execute(
                "INSERT INTO feedback (paper_id, interest, read, deep_marked_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (paper_id, interest, read, utc_now() if deep else None, utc_now()),
            )

        # By default only a 1-2 rating is a negative: cards read without a rating or mark are left out.
        assert sorted(db.explore_gate_observations()) == [(0, 0.1), (1, 0.7), (1, 0.9)]
        assert explore_auc(db) == {"auc": 1.0, "positive": 2, "negative": 1}
        # With `discovery.passed_over_weight` on, the two cards that were read and passed over join them.
        assert sorted(db.explore_gate_observations(passed_over=True)) == [
            (0, 0.1), (0, 0.3), (0, 0.8), (1, 0.7), (1, 0.9)]
        # Positives 0.9 and 0.7 against negatives 0.1, 0.3 and 0.8: 5 of 6 pairs ordered.
        assert explore_auc(db, passed_over=True) == {"auc": 5 / 6, "positive": 2, "negative": 3}


def test_seed_loo_ranks_an_outlying_seed_low(tmp_path):
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))
    model_name = settings.embedding.model
    with Database(":memory:") as db:
        for index in range(1, 5):
            _paper(db, f"Beta seed {index}", model_name, [-1, 0.05 * index])
        _paper(db, "Beta seed 5", model_name, [1, 0])
        for index in range(60):
            _paper(db, f"Candidate {index}", model_name, [np.cos(index / 10), np.sin(index / 10)])
        train_membership(db, settings, _beta_only(settings), SeedEmbedder(), lambda ref: None, tmp_path)
        seed_loo = yaml.safe_load((tmp_path / "t_beta.yaml").read_text())["metrics"]["seed_loo"]

    ranks = seed_loo["ranks"]
    assert seed_loo["pool"] == 60
    assert ranks["title: Beta seed 5"] > 50
    assert max(rank for ref, rank in ranks.items() if ref != "title: Beta seed 5") <= 10
    assert seed_loo["median_rank"] == sorted(ranks.values())[2]
    assert seed_loo["recall_at_50"] == 0.8


def test_seed_loo_counts_carded_rivals_and_the_preview_stays_on_unscreened_members(tmp_path):
    settings = _two_dimensions()
    model_name = settings.embedding.model
    with Database(":memory:") as db:
        for index in range(1, 6):
            _paper(db, f"Beta seed {index}", model_name, [-1, 0.05 * index])
        rival = _paper(db, "Carded rival", model_name, [-2, 0])
        _feedback(db, rival, 5, "t_beta", "t_beta")
        for index in range(15):
            _paper(db, f"Candidate {index}", model_name, [1, (index - 7) / 7] if index < 10 else [0, index - 12])
        train_membership(db, settings, _beta_only(settings), SeedEmbedder(), lambda ref: None, tmp_path)
        report = yaml.safe_load((tmp_path / "t_beta.yaml").read_text())

    seed_loo = report["metrics"]["seed_loo"]
    # The carded rival outranks every held-out seed and counts among the rivals, liked or not.
    assert set(seed_loo["ranks"].values()) == {2}
    assert seed_loo["pool"] == 15 + 1
    # The preview lists unscreened Members only.
    assert "Carded rival" not in report["metrics"]["pool_top10"]


def _report(topic_id, **metrics):
    return {
        "topic_id": topic_id, "name": topic_id, "model_version": "v",
        "seeds": [{"ref": "title: Seed", "paper_id": 1, "title": "Seed", "status": "ok"}],
        "positives": {"seeds": 1, "feedback": 0}, "negatives": {"explicit": 0, "background": 0},
        "metrics": {"explicit_auc": None, "pool_top10": [], **metrics},
    }


def test_membership_status_flags_topics_and_loads_older_reports(tmp_path):
    def screening(screened, mismatched):
        return {"screened": screened, "mismatched": mismatched, "mismatch_rate": mismatched / screened}

    def seed_loo(median_rank):
        return {"ranks": {"title: Seed": median_rank}, "median_rank": median_rank, "recall_at_50": 0.5, "pool": 99}

    reports = {
        "a_old": _report("a_old"),
        "b_both": _report("b_both", seed_loo=seed_loo(50.5), screening=screening(10, 3)),
        "c_none": _report("c_none", seed_loo=seed_loo(50), screening=screening(9, 9)),
        "d_untrained": {**_report("d_untrained", seed_loo=None, screening={
            "screened": 0, "mismatched": 0, "mismatch_rate": None,
        }), "members": 12},
    }
    for topic_id, report in reports.items():
        (tmp_path / f"{topic_id}.yaml").write_text(yaml.safe_dump(report))

    rows = {row["topic_id"]: row for row in membership_status(tmp_path)}
    new_keys = ("members", "seed_median_rank", "seed_recall_at_50", "screened", "mismatch_rate")
    # Reports written by the ranking gate load with None for what they lack.
    assert {key: rows["a_old"][key] for key in new_keys} == dict.fromkeys(new_keys)
    assert rows["a_old"]["attention"] == []
    assert rows["b_both"]["attention"] == ["seeds_poorly_recovered", "screening_often_disagrees"]
    assert rows["b_both"]["seed_recall_at_50"] == 0.5
    assert rows["c_none"]["attention"] == []
    assert (rows["d_untrained"]["seed_median_rank"], rows["d_untrained"]["members"]) == (None, 12)


def test_gate_settings_drop_the_feedback_weights(tmp_path):
    user_paths().user_settings.write_text("gate:\n  C: 10\n  w_neg: {1: 3.0, 2: 1.0}\n")
    with pytest.raises(ConfigError, match=r"gate contains removed parameters: w_neg .*Interest attribute"):
        load_settings()
    user_paths().user_settings.write_text("gate:\n  C: 10\n")
    settings = load_settings()
    assert settings.gate.C == 10.0

    profile_text = PROFILE_FILE.read_text().replace("      n_background: 100\n", "      w_deep: 0\n")
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(profile_text)
    with pytest.raises(ConfigError, match=r"t_alpha\.gate contains removed parameters: w_deep"):
        load_profile(profile_file, settings.gate)
    profile_file.write_text(PROFILE_FILE.read_text().replace("n_background: 100", "n_background: -1"))
    with pytest.raises(ConfigError, match=r"t_alpha\.gate\.n_background"):
        load_profile(profile_file, settings.gate)
