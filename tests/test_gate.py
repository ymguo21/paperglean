import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import yaml

from paperglean.config import load_settings
from paperglean.gate import GateTrainingError, explore_auc, gate_status, score_pool, train_gate
from paperglean.models import Bucket, PoolScore, SourceRecord, Status
from paperglean.profile import load_profile
from paperglean.review import status_report
from paperglean.select import select_candidates
from paperglean.sources.ingest import ingest_list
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


class SeedEmbedder:
    def __init__(self):
        self.texts = []

    def embed(self, texts):
        self.texts.extend(texts)
        return np.repeat([[1.0, 0.0]], len(texts), axis=0)


def test_train_gate_ranks_seed_clusters_and_records_feedback(tmp_path):
    defaults = load_settings()
    settings = replace(defaults, embedding={**defaults.embedding, "dimensions": 2})
    profile = load_profile(PROFILE_FILE, settings.gate)
    model_name = settings.embedding["model"]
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
            "w_pos": {4: 1.0, 5: 3.0}, "w_neg": {1: 2.0, 2: 1.0},
            "w_background": 22.5 / 8,
        }
        assert [paper["paper_id"] for paper in report["positives"]["feedback_papers"]] == positive_ids
        assert [paper["paper_id"] for paper in report["negatives"]["explicit_papers"]] == negative_ids
        assert report["negatives"]["background"] == 8
        assert report["negatives"]["background_total_weight"] == report["positives"]["total_weight"] == 22.5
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
        parameters = json.loads(model_file.read_text())["topics"]
        assert parameters.keys() == {"t_alpha", "t_beta"}
        assert all(model.keys() == {"coefficients", "intercept"} for model in parameters.values())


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
    settings = replace(settings, embedding={**settings.embedding, "dimensions": 2})
    profile = load_profile(PROFILE_FILE, settings.gate)
    beta = profile.topics[1]
    beta = replace(beta, gate=replace(beta.gate, n_background=0))
    profile = replace(profile, topics=(beta,))
    with Database(":memory:") as db:
        for index in range(1, 6):
            _paper(db, f"Beta seed {index}", settings.embedding["model"], [-1, 0])
        _paper(db, "Unrated candidate", settings.embedding["model"], [-1, 0])
        models = train_gate(db, settings, profile, SeedEmbedder(), lambda ref: None, tmp_path)
        scores = score_pool(db, settings, models, TODAY)

        assert scores[0].topic_scores == {"t_beta": 0.5}
        assert scores[0].gate_score == 0.5


def test_resolved_journal_seeds_are_positive_examples_and_never_candidates(tmp_path):
    settings = load_settings()
    settings = replace(settings, embedding={**settings.embedding, "dimensions": 2})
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
            _paper(db, f"Beta seed {index}", settings.embedding["model"], [-1, 0])
        inactive_id = _paper(db, "Inactive seed", settings.embedding["model"], [-1, 0])
        seed = replace(_record("Beta seed 1"), bucket=Bucket.JOURNAL, source="jmlr", venue="JMLR")
        actual = db.upsert_paper(replace(seed, title="Real ingestion"))
        db.save_embedding(actual, settings.embedding["model"], np.array([1.0, 0.0]))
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
