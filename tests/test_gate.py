import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import yaml

from paperglean.config import ConfigError, load_settings
from paperglean.gate import (
    GateTrainingError,
    _feedback as gate_feedback,
    explore_auc,
    gate_status,
    load_models,
    score_pool,
    train_gate,
)
from paperglean.models import Bucket, PoolScore, SourceRecord, Status
from paperglean.profile import load_profile
from paperglean.review import status_report
from paperglean.select import select_candidates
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


def _feedback(db, paper_id, interest, llm_topic, queue_topic, best_topic, *, queue="interest.arxiv"):
    db.set_status(paper_id, Status.CARDED)
    db.conn.execute("INSERT INTO feedback (paper_id, interest, updated_at) VALUES (?, ?, ?)",
                    (paper_id, interest, utc_now()))
    db.conn.execute(
        """
        INSERT INTO screenings (paper_id, run_date, path, queue, queue_topic, gate_score, gate_topic_id,
                                llm_model, profile_hash, output_json, quality, topic_id, passed, card_no)
        VALUES (?, ?, ?, ?, ?, 0.8, ?, 'model', 'hash', '{}', 4, ?, 1, ?)
        """,
        (paper_id, TODAY.isoformat(), queue.split(".")[0], queue, queue_topic, best_topic, llm_topic, paper_id),
    )


def _screened(db, paper_id, llm_topic, queue_topic, *, interest=None, deep=False, feedback=True, path="interest",
              gate_topic=None):
    """A screening on either path, with an optional feedback row (Interest and a deep mark)."""
    if feedback:
        db.set_status(paper_id, Status.CARDED)
        db.conn.execute(
            "INSERT INTO feedback (paper_id, interest, deep_marked_at, updated_at) VALUES (?, ?, ?, ?)",
            (paper_id, interest, utc_now() if deep else None, utc_now()),
        )
    queue = "interest.arxiv" if path == "interest" else "explore.jmlr"
    db.conn.execute(
        """
        INSERT INTO screenings (paper_id, run_date, path, queue, queue_topic, gate_score, gate_topic_id,
                                llm_model, profile_hash, output_json, quality, topic_id, passed, card_no)
        VALUES (?, ?, ?, ?, ?, 0.8, ?, 'model', 'hash', '{}', 4, ?, ?, ?)
        """,
        (paper_id, TODAY.isoformat(), path, queue, queue_topic, gate_topic or queue_topic, llm_topic,
         int(feedback), paper_id if feedback else None),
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


def test_train_gate_ranks_seed_clusters_and_records_feedback(tmp_path):
    defaults = load_settings()
    settings = replace(defaults, embedding=replace(defaults.embedding, dimensions=2))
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
        alpha = _paper(db, "Alpha paper", model_name, [1, 0])
        beta = _paper(db, "Beta paper", model_name, [-1, 0])
        middle = _paper(db, "Unrelated paper", model_name, [0, 1])
        positive_ids, negative_ids = [], []
        for index in range(5):
            positive = _paper(db, f"Feedback positive {index}", model_name, [1, 0])
            negative = _paper(db, f"Feedback negative {index}", model_name, [-1, 0])
            positive_ids.append(positive)
            negative_ids.append(negative)
            _feedback(db, positive, 5, "t_alpha", "t_beta", "t_beta")
            _feedback(db, negative, 1, "t_beta", "t_alpha", "t_beta")
        neutral = _paper(db, "Neutral feedback", model_name, [0, 1])
        unknown = _paper(db, "Feedback with a suggested topic", model_name, [0, 1])
        _feedback(db, neutral, 3, "t_alpha", "t_alpha", "t_alpha")
        _feedback(db, unknown, 5, None, "t_alpha", "t_alpha")
        explore_negative = _paper(
            db, "Explore negative feedback", model_name, [1, 0],
            bucket=Bucket.JOURNAL, venue="JMLR", source="jmlr",
        )
        _feedback(db, explore_negative, 2, "t_alpha", None, "t_beta", queue="explore.jmlr")

        client = SeedEmbedder()
        models = train_gate(db, settings, profile, client, resolve, tmp_path)
        scores = {score.paper_id: score for score in score_pool(db, settings, models, TODAY)}

        assert resolved_refs == ["arxiv:2611.00001v2", "title: Missing seed"]
        assert client.texts == ["Alpha seed 1\nAbstract"]
        seed_id = db.find_paper_by_title("Alpha seed 1").id
        assert db.get_paper(seed_id).status == Status.EMBEDDED
        assert scores[alpha].topic_scores["t_alpha"] > scores[beta].topic_scores["t_alpha"]
        assert scores[beta].topic_scores["t_beta"] > scores[alpha].topic_scores["t_beta"]
        for paper_id in (alpha, beta):
            assert scores[paper_id].gate_score > scores[middle].gate_score
            assert scores[paper_id].gate_score == max(scores[paper_id].topic_scores.values())
            assert scores[paper_id].gate_model_version == models.model_version

        report = yaml.safe_load((tmp_path / "t_alpha.yaml").read_text())
        assert set(report) == {
            "topic_id", "name", "model_version", "hyperparameters", "seeds",
            "positives", "negatives", "metrics",
        }
        assert report["model_version"] == models.model_version
        assert report["seeds"][0] == {
            "ref": "arxiv:2611.00001v2", "paper_id": seed_id,
            "title": "Alpha seed 1", "status": "ok",
        }
        assert report["seeds"][-1] == {"ref": "title: Missing seed", "status": "not_found"}
        assert report["hyperparameters"] == {
            "C": 2.0, "penalty": "l2", "n_background": 100, "w_seed": 1.5,
            "w_pos": {4: 1.0, 5: 3.0}, "w_neg": {1: 2.0, 2: 1.0}, "w_deep": 1.0, "w_mismatch": 0.0,
            "feedback_cap": 1.0, "w_background": 15.0 / 8,
        }
        assert [paper["paper_id"] for paper in report["positives"]["feedback_papers"]] == positive_ids
        assert [paper["paper_id"] for paper in report["negatives"]["explicit_papers"]] == negative_ids
        assert report["negatives"]["background"] == 8
        # The seeds weigh 7.5 and the feedback 15, so the feedback is scaled to half and the positives weigh 15.
        assert report["positives"]["feedback_scale"] == 0.5
        assert report["negatives"]["background_total_weight"] == report["positives"]["total_weight"] == 15.0
        assert report["metrics"]["explicit_auc"] == 1.0
        assert report["metrics"]["pool_top10"][0].startswith("Alpha")
        beta_report = yaml.safe_load((tmp_path / "t_beta.yaml").read_text())
        assert beta_report["metrics"]["pool_top10"][0].startswith("Beta")
        assert beta_report["negatives"]["explicit"] == 1
        assert beta_report["negatives"]["explicit_papers"] == [
            {"paper_id": explore_negative, "title": "Explore negative feedback", "interest": 2},
        ]
        assert gate_status(tmp_path)[0]["seeds_missing"] == 1
        assert gate_status(tmp_path)[1]["explicit_auc"] is None
        model_file = tmp_path / "models" / f"{models.model_version}.json"
        stored = json.loads(model_file.read_text())
        parameters = stored["topics"]
        assert parameters.keys() == stored["membership"].keys() == {"t_alpha", "t_beta"}
        assert all(model.keys() == {"coefficients", "intercept"} for model in parameters.values())
        assert models.membership.keys() == {"t_alpha", "t_beta"}

        loaded = load_models(tmp_path)
        assert (loaded.model_version, loaded.embedding_model) == (models.model_version, models.embedding_model)
        assert loaded.seed_ids == frozenset()
        for topic_id, model in models.topics.items():
            assert np.allclose(loaded.topics[topic_id].coefficients, model.coefficients)
            assert loaded.topics[topic_id].intercept == model.intercept
        loaded_scores = {score.paper_id: score for score in score_pool(db, settings, loaded, TODAY)}
        assert loaded_scores[alpha].topic_scores == pytest.approx(scores[alpha].topic_scores)
        assert seed_id in loaded_scores  # seed ids are not stored with the models
        (tmp_path / "models" / "2000-01-01T00:00:00.000000Z.json").write_text(json.dumps(
            {"model_version": "old", "embedding_model": "old", "topics": {}}
        ))
        (tmp_path / "t_beta.yaml").unlink()
        assert load_models(tmp_path).topics.keys() == {"t_alpha"}
        (tmp_path / "t_alpha.yaml").unlink()
        assert load_models(tmp_path) is None


def test_load_models_without_trained_models(tmp_path):
    assert load_models(tmp_path) is None


def test_gate_rejects_aliases_for_same_seed_and_reports_missing_refs(tmp_path):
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

        with pytest.raises(GateTrainingError, match=r"found 4.*Missing seed"):
            train_gate(db, settings, profile, SeedEmbedder(), resolve, tmp_path)
        assert not gate_status(tmp_path)
        assert not (tmp_path / "models").exists()


def test_gate_scores_use_topic_probabilities(tmp_path):
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))
    profile = load_profile(PROFILE_FILE, settings.gate)
    beta = profile.topics[1]
    beta = replace(beta, gate=replace(beta.gate, n_background=0))
    profile = replace(profile, topics=(beta,))
    with Database(":memory:") as db:
        for index in range(1, 6):
            _paper(db, f"Beta seed {index}", settings.embedding.model, [-1, 0])
        _paper(db, "Unrated candidate", settings.embedding.model, [-1, 0])
        models = train_gate(db, settings, profile, SeedEmbedder(), lambda ref: None, tmp_path)
        scores = score_pool(db, settings, models, TODAY)

        assert scores[0].topic_scores == {"t_beta": 0.5}
        assert scores[0].gate_score == 0.5
        assert yaml.safe_load((tmp_path / "t_beta.yaml").read_text())["metrics"]["seed_loo"] is None


def test_resolved_journal_seeds_are_positive_examples_and_never_candidates(tmp_path):
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))
    profile = load_profile(PROFILE_FILE, settings.gate)
    _, active = profile.topics
    inactive = replace(profile.topics[0], active=False, seeds=("title: Inactive seed",))
    profile = replace(profile, topics=(active, inactive))

    def resolve(ref):
        if ref == "title: Beta seed 1":
            return replace(_record("Beta seed 1"), bucket=Bucket.JOURNAL,
                           source="pubmed", venue="JMLR")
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
        models = train_gate(db, settings, profile, SeedEmbedder(), resolve, tmp_path)
        seed_id = db.find_paper_by_title(seed.title).id
        assert {seed_id, inactive_id} <= models.seed_ids
        assert gate_status(tmp_path)[0]["seeds_ok"] == 5
        scores = score_pool(db, settings, models, TODAY)
        assert [score.paper_id for score in scores] == [actual]
        stale_scores = [
            PoolScore(paper_id=paper_id, gate_score=1.0, topic_scores={}, gate_model_version="fixture")
            for paper_id in (seed_id, inactive_id)
        ]
        assert [candidate.paper_id for candidate in select_candidates(
            db, settings, profile, scores + stale_scores, TODAY
        )] == [actual]
        explore_only = replace(profile, paths={**profile.paths, "interest": False})
        candidates = select_candidates(db, settings, explore_only, scores + stale_scores, TODAY)
        assert [(candidate.paper_id, candidate.queue) for candidate in candidates] == [(actual, "explore.jmlr")]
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


def test_feedback_engagement_follows_the_shared_rule():
    cases = {
        "Rated 5": {"interest": 5}, "Rated 4": {"interest": 4},
        "Deep, rated 3": {"interest": 3, "deep": True}, "Deep, rated 2": {"interest": 2, "deep": True},
        "Deep, unrated": {"deep": True}, "Read only": {}, "No feedback": {"feedback": False},
    }
    with Database(":memory:") as db:
        ids = {}
        for title, options in cases.items():
            ids[title] = _paper(db, title, "model", [1, 0])
            _screened(db, ids[title], "t_beta", "t_beta", **options)
        entries = {entry.paper_id: entry for entry in gate_feedback(db)}

    assert {title: entries[paper_id].engaged for title, paper_id in ids.items()} == {
        "Rated 5": True, "Rated 4": True, "Deep, rated 3": False, "Deep, rated 2": False,
        "Deep, unrated": True, "Read only": False, "No feedback": False,
    }
    assert {title for title, paper_id in ids.items() if entries[paper_id].disliked} == {"Deep, rated 2"}
    assert {title for title, paper_id in ids.items() if not entries[paper_id].has_feedback} == {"No feedback"}


def test_deep_marks_are_positives_and_screening_disagreements_weak_negatives(tmp_path):
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))
    model_name = settings.embedding.model
    with Database(":memory:") as db:
        for index in range(1, 6):
            _paper(db, f"Beta seed {index}", model_name, [-1, 0])
        deep = []
        for index in range(5):
            deep.append(_paper(db, f"Deep {index}", model_name, [-1, 0.1]))
            _screened(db, deep[-1], "t_beta", "t_beta", deep=True)
        disliked = []
        for index in range(5):
            disliked.append(_paper(db, f"Disliked {index}", model_name, [1, 0]))
            _screened(db, disliked[-1], "t_alpha", "t_beta", interest=1)
        cases = {
            "Deep, rated 3": ("t_alpha", {"interest": 3, "deep": True}),
            "Deep, rated 2": ("t_alpha", {"interest": 2, "deep": True}),
            "Liked, unassigned": (None, {"interest": 4}),
            "Deep, other topic": ("t_alpha", {"deep": True}),
            "Unrated, other topic": ("t_alpha", {}),
            "Uncarded, other topic": ("t_alpha", {"feedback": False}),
            "Uncarded, same topic": ("t_beta", {"feedback": False}),
        }
        ids = {}
        for title, (llm_topic, options) in cases.items():
            ids[title] = _paper(db, title, model_name, [0, 1])
            _screened(db, ids[title], llm_topic, "t_beta", **options)
        explore = _paper(db, "Explore, other topic", model_name, [0, 1])
        _screened(db, explore, "t_alpha", None, path="explore", gate_topic="t_beta", feedback=False)
        candidates = [_paper(db, f"Candidate {index}", model_name, [0.5, 0.5]) for index in range(3)]

        train_gate(db, settings, _beta_only(settings, w_mismatch=0.3), SeedEmbedder(), lambda ref: None, tmp_path)
        report = yaml.safe_load((tmp_path / "t_beta.yaml").read_text())
        [status] = gate_status(tmp_path)

        assert report["positives"]["feedback"] == 0
        assert report["positives"]["deep"] == 5
        assert [paper["paper_id"] for paper in report["positives"]["deep_papers"]] == deep
        assert report["positives"]["total_weight"] == 10.0
        assert [paper["paper_id"] for paper in report["negatives"]["explicit_papers"]] == [
            *disliked, ids["Deep, rated 2"],
        ]
        assert report["negatives"]["mismatch"] == 3
        assert report["negatives"]["mismatch_papers"] == [
            {"paper_id": ids["Deep, rated 3"], "title": "Deep, rated 3", "interest": 3, "screened_topic": "t_alpha"},
            {"paper_id": ids["Unrated, other topic"], "title": "Unrated, other topic", "interest": None,
             "screened_topic": "t_alpha"},
            {"paper_id": ids["Uncarded, other topic"], "title": "Uncarded, other topic", "interest": None,
             "screened_topic": "t_alpha"},
        ]
        # Background leaves out the seeds, every card with feedback and the mismatch negatives.
        assert report["negatives"]["background"] == 2 + len(candidates)
        assert report["metrics"]["explicit_auc"] == 1.0
        assert report["metrics"]["screening"] == {"screened": 17, "mismatched": 11, "mismatch_rate": 11 / 17}
        seed_loo = report["metrics"]["seed_loo"]
        assert seed_loo["ranks"].keys() == {f"title: Beta seed {index}" for index in range(1, 6)}
        # Every paper with a vector, carded or not, except the seeds and the five deep positives.
        assert seed_loo["pool"] == 26 - 5 - 5
        assert seed_loo["median_rank"] == 1.0
        assert seed_loo["recall_at_50"] == 1.0
        assert status | {"pool_top10": None} == {
            "topic_id": "t_beta", "name": "Topic Beta", "model_version": report["model_version"],
            "seeds_ok": 5, "seeds_missing": 0, "positive_feedback": 0, "deep_positives": 5,
            "explicit_negatives": 6, "mismatch_negatives": 3, "background": 5, "explicit_auc": 1.0,
            "seed_median_rank": 1.0, "seed_recall_at_50": 1.0, "screened": 17, "mismatch_rate": 11 / 17,
            "attention": ["screening_often_disagrees"], "pool_top10": None,
        }

        train_gate(db, settings, _beta_only(settings, w_mismatch=0, w_deep=0), SeedEmbedder(), lambda ref: None,
                   tmp_path)
        report = yaml.safe_load((tmp_path / "t_beta.yaml").read_text())
        assert (report["positives"]["deep"], report["negatives"]["mismatch"]) == (0, 0)
        assert report["negatives"]["background"] == 3 + len(candidates)
        assert report["metrics"]["screening"]["mismatched"] == 11

        # The bundled default leaves mismatch negatives off and keeps deep positives.
        assert (settings.gate.w_mismatch, settings.gate.w_deep) == (0.0, 1.0)
        train_gate(db, settings, _beta_only(settings), SeedEmbedder(), lambda ref: None, tmp_path)
        report = yaml.safe_load((tmp_path / "t_beta.yaml").read_text())
        assert (report["positives"]["deep"], report["negatives"]["mismatch"]) == (5, 0)
        assert report["negatives"]["mismatch_papers"] == []
        assert gate_status(tmp_path)[0]["mismatch_negatives"] == 0


def test_explicit_auc_ignores_mismatch_negatives(tmp_path):
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))
    model_name = settings.embedding.model
    with Database(":memory:") as db:
        for index in range(1, 6):
            _paper(db, f"Beta seed {index}", model_name, [-1, 0])
        for index in range(5):
            _screened(db, _paper(db, f"Liked {index}", model_name, [-1, 0.1]), "t_beta", "t_beta", interest=5)
            _screened(db, _paper(db, f"Mismatch {index}", model_name, [1, 0]), "t_alpha", "t_beta", interest=3)
        train_gate(db, settings, _beta_only(settings, w_mismatch=0.3), SeedEmbedder(), lambda ref: None, tmp_path)
        report = yaml.safe_load((tmp_path / "t_beta.yaml").read_text())

    assert (report["positives"]["feedback"], report["negatives"]["mismatch"]) == (5, 5)
    assert report["metrics"]["explicit_auc"] is None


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
        train_gate(db, settings, _beta_only(settings), SeedEmbedder(), lambda ref: None, tmp_path)
        seed_loo = yaml.safe_load((tmp_path / "t_beta.yaml").read_text())["metrics"]["seed_loo"]

    ranks = seed_loo["ranks"]
    assert seed_loo["pool"] == 60
    assert ranks["title: Beta seed 5"] > 50
    assert max(rank for ref, rank in ranks.items() if ref != "title: Beta seed 5") <= 10
    assert seed_loo["median_rank"] == sorted(ranks.values())[2]
    assert seed_loo["recall_at_50"] == 0.8


def test_seed_loo_counts_carded_rivals_but_not_positive_examples(tmp_path):
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))
    model_name = settings.embedding.model
    with Database(":memory:") as db:
        for index in range(1, 6):
            _paper(db, f"Beta seed {index}", model_name, [-1, 0.05 * index])
        rival = _paper(db, "Carded rival", model_name, [-2, 0])
        _screened(db, rival, "t_beta", "t_beta", interest=3)
        liked = _paper(db, "Liked positive", model_name, [-2, 0])
        _screened(db, liked, "t_beta", "t_beta", interest=5)
        for index in range(15):
            _paper(db, f"Candidate {index}", model_name, [1, (index - 7) / 7] if index < 10 else [0, index - 12])
        train_gate(db, settings, _beta_only(settings), SeedEmbedder(), lambda ref: None, tmp_path)
        report = yaml.safe_load((tmp_path / "t_beta.yaml").read_text())

    assert report["positives"]["feedback"] == 1
    seed_loo = report["metrics"]["seed_loo"]
    # The carded rival outranks every held-out seed and counts; the liked positive scores as high but does not.
    assert set(seed_loo["ranks"].values()) == {2}
    assert seed_loo["pool"] == 15 + 1
    # The preview of the next run's picks stays on unscreened papers.
    assert "Carded rival" not in report["metrics"]["pool_top10"]
    assert len(report["metrics"]["pool_top10"]) == 10


def _report(topic_id, **metrics):
    return {
        "topic_id": topic_id, "name": topic_id, "model_version": "v",
        "seeds": [{"ref": "title: Seed", "paper_id": 1, "title": "Seed", "status": "ok"}],
        "positives": {"seeds": 1, "feedback": 0}, "negatives": {"explicit": 0, "background": 0},
        "metrics": {"explicit_auc": None, "pool_top10": [], **metrics},
    }


def test_gate_status_flags_topics_and_loads_older_reports(tmp_path):
    def screening(screened, mismatched):
        return {"screened": screened, "mismatched": mismatched, "mismatch_rate": mismatched / screened}

    def seed_loo(median_rank):
        return {"ranks": {"title: Seed": median_rank}, "median_rank": median_rank, "recall_at_50": 0.5, "pool": 99}

    reports = {
        "a_old": _report("a_old"),
        "b_both": _report("b_both", seed_loo=seed_loo(50.5), screening=screening(10, 3)),
        "c_none": _report("c_none", seed_loo=seed_loo(50), screening=screening(9, 9)),
        "d_untrained": _report("d_untrained", seed_loo=None, screening={
            "screened": 0, "mismatched": 0, "mismatch_rate": None,
        }),
    }
    for topic_id, report in reports.items():
        (tmp_path / f"{topic_id}.yaml").write_text(yaml.safe_dump(report))

    rows = {row["topic_id"]: row for row in gate_status(tmp_path)}
    new_keys = ("deep_positives", "mismatch_negatives", "seed_median_rank", "seed_recall_at_50", "screened",
                "mismatch_rate")
    assert {key: rows["a_old"][key] for key in new_keys} == dict.fromkeys(new_keys)
    assert rows["a_old"]["attention"] == []
    assert rows["b_both"]["attention"] == ["seeds_poorly_recovered", "screening_often_disagrees"]
    assert rows["b_both"]["seed_recall_at_50"] == 0.5
    assert rows["c_none"]["attention"] == []
    assert (rows["d_untrained"]["seed_median_rank"], rows["d_untrained"]["attention"]) == (None, [])


def test_gate_settings_add_new_weights_to_older_files(tmp_path):
    user_paths().user_settings.write_text("gate:\n  C: 10\n  w_neg: {1: 3.0, 2: 1.0}\n")
    settings = load_settings()
    assert (settings.gate.C, settings.gate.w_neg[1]) == (10.0, 3.0)
    assert (settings.gate.w_deep, settings.gate.w_mismatch) == (1.0, 0.0)

    profile_text = PROFILE_FILE.read_text().replace("      n_background: 100\n", "      w_mismatch: 0.2\n      w_deep: 0\n")
    profile_file = tmp_path / "profile.yaml"
    profile_file.write_text(profile_text)
    alpha, beta = load_profile(profile_file, settings.gate).topics
    assert (alpha.gate.w_deep, alpha.gate.w_mismatch, alpha.gate.C) == (0.0, 0.2, 2.0)
    assert (beta.gate.w_deep, beta.gate.w_mismatch) == (1.0, 0.0)

    profile_file.write_text(profile_text.replace("w_deep: 0", "w_deep: -1"))
    with pytest.raises(ConfigError, match=r"t_alpha\.gate\.w_deep"):
        load_profile(profile_file, settings.gate)


def test_feedback_moves_the_gate_but_never_the_membership_model(tmp_path):
    settings = load_settings()
    settings = replace(settings, embedding=replace(settings.embedding, dimensions=2))
    model_name = settings.embedding.model
    with Database(":memory:") as db:
        for index in range(1, 6):
            _paper(db, f"Beta seed {index}", model_name, [-1, 0])
        for index in range(5):
            deep = _paper(db, f"Deep {index}", model_name, [-0.2, 1])
            _screened(db, deep, "t_beta", "t_beta", deep=True)
        disliked = _paper(db, "Disliked", model_name, [1, 0])
        _screened(db, disliked, "t_alpha", "t_beta", interest=1)
        for index in range(6):
            _paper(db, f"Background {index}", model_name, [0.5, -0.5 + 0.2 * index])

        with_feedback = train_gate(db, settings, _beta_only(settings, w_deep=1.0, feedback_cap=1.0), SeedEmbedder(),
                                   lambda ref: None, tmp_path)
        without = train_gate(db, settings, _beta_only(settings, w_deep=0), SeedEmbedder(), lambda ref: None, tmp_path)
        capped = train_gate(db, settings, _beta_only(settings, w_deep=1.0, feedback_cap=0.0), SeedEmbedder(),
                            lambda ref: None, tmp_path)
    assert not np.allclose(with_feedback.topics["t_beta"].coefficients, without.topics["t_beta"].coefficients)
    assert np.allclose(capped.topics["t_beta"].coefficients, without.topics["t_beta"].coefficients)
    # The explicit negative still trains the membership model; the deep marks never do.
    for models in (with_feedback, capped):
        assert np.allclose(models.membership["t_beta"].coefficients, without.membership["t_beta"].coefficients)
        assert models.membership["t_beta"].intercept == pytest.approx(without.membership["t_beta"].intercept)
