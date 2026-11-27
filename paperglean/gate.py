"""Train interest models and score the paper pool."""

import json
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import yaml
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from paperglean.config import Settings
from paperglean.embed.base import EmbeddingClient
from paperglean.embed.service import embed_papers
from paperglean.models import Bucket, Paper, PoolScore, SourceRecord, Status
from paperglean.papers.refs import unversioned
from paperglean.paths import user_paths
from paperglean.profile import MIN_TOPIC_SEEDS, Profile, Topic
from paperglean.store.db import Database, decode_vector

logger = logging.getLogger(__name__)


class GateTrainingError(ValueError):
    """A topic lacks the seeds or embeddings needed to train."""


@dataclass(frozen=True)
class _TopicModel:
    coefficients: np.ndarray
    intercept: float

    def probabilities(self, vectors: np.ndarray) -> np.ndarray:
        return expit(vectors @ self.coefficients + self.intercept)


@dataclass(frozen=True)
class GateModels:
    model_version: str
    embedding_model: str
    topics: dict[str, _TopicModel]
    seed_ids: frozenset[int] = frozenset()


@dataclass(frozen=True)
class _Feedback:
    paper_id: int
    interest: int | None
    llm_topic: str | None
    negative_topic: str | None


@dataclass(frozen=True)
class _Example:
    paper_id: int
    label: int
    weight: float


def _cached_seed_paper(db: Database, ref: str) -> Paper | None:
    kind, _, value = ref.partition(":")
    value = value.strip()
    if kind == "arxiv":
        arxiv_id = unversioned(value)
        row = db.conn.execute(
            """SELECT id FROM papers WHERE arxiv_id = ? OR arxiv_id GLOB ?
               ORDER BY arxiv_id = ? DESC, id LIMIT 1""",
            (arxiv_id, f"{arxiv_id}v[0-9]*", arxiv_id),
        ).fetchone()
        return db.get_paper(row["id"]) if row else None
    return db.find_paper_by_title(value)


def profile_seed_ids(db: Database, profile: Profile) -> frozenset[int]:
    """Find papers already resolved for any topic, including inactive topics."""
    refs = {ref for topic in profile.topics for ref in topic.seeds}
    return frozenset(
        paper.id for ref in refs if (paper := _cached_seed_paper(db, ref)) is not None
    )


def topic_seed_ids(db: Database, profile: Profile) -> dict[str, frozenset[int]]:
    """Find the already resolved seeds of each active topic."""
    return {
        topic.id: frozenset(
            paper.id for ref in topic.seeds if (paper := _cached_seed_paper(db, ref)) is not None
        )
        for topic in profile.active_topics
    }


def _seed_paper(
    db: Database, ref: str, resolve_seed: Callable[[str], SourceRecord | None]
) -> Paper | None:
    paper = _cached_seed_paper(db, ref)
    if paper is not None:
        return paper
    record = resolve_seed(ref)
    return db.get_paper(db.upsert_paper(record, seed_only=True)) if record else None


def _feedback(db: Database) -> list[_Feedback]:
    rows = db.conn.execute(
        """
        SELECT f.paper_id, f.interest, s.topic_id, COALESCE(s.queue_topic, s.gate_topic_id) AS negative_topic
        FROM feedback f
        JOIN screenings s ON s.paper_id = f.paper_id
        ORDER BY f.paper_id
        """
    )
    return [_Feedback(row["paper_id"], row["interest"], row["topic_id"], row["negative_topic"])
            for row in rows]


def _fit(
    topic: Topic, examples: list[_Example], vectors: dict[int, np.ndarray]
) -> _TopicModel:
    labels = [example.label for example in examples]
    matrix = np.stack([vectors[example.paper_id] for example in examples])
    if len(set(labels)) == 1:
        return _TopicModel(np.zeros(matrix.shape[1]), 0.0)
    model = LogisticRegression(C=topic.gate.C, max_iter=1000)
    model.fit(matrix, labels, sample_weight=[example.weight for example in examples])
    return _TopicModel(model.coef_[0], float(model.intercept_[0]))


def _explicit_auc(
    topic: Topic,
    explicit: list[_Example],
    baseline: list[_Example],
    vectors: dict[int, np.ndarray],
) -> float | None:
    labels = [example.label for example in explicit]
    if labels.count(1) < 5 or labels.count(0) < 5:
        return None
    ids = np.array([example.paper_id for example in explicit])
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores = []
    for train, test in folds.split(ids, labels):
        held_out = set(ids[test])
        training = [example for example in baseline if example.paper_id not in held_out]
        training.extend(explicit[index] for index in train)
        model = _fit(topic, training, vectors)
        predictions = model.probabilities(np.stack([vectors[paper_id] for paper_id in ids[test]]))
        scores.append(roc_auc_score([labels[index] for index in test], predictions))
    return float(np.mean(scores))


def _train_topic(
    topic: Topic,
    seeds: dict[str, Paper | None],
    feedback: list[_Feedback],
    papers: dict[int, Paper],
    vectors: dict[int, np.ndarray],
    background_candidates: list[int],
    *,
    pool: list[int],
) -> tuple[_TopicModel, dict[str, Any]]:
    gate = topic.gate
    seed_ids = {paper.id for paper in seeds.values() if paper is not None}
    seed_examples = [_Example(paper_id, 1, gate.w_seed) for paper_id in sorted(seed_ids)]
    positives, explicit_negatives = [], []
    positive_records, negative_records = [], []
    for entry in feedback:
        if entry.paper_id not in vectors:
            continue
        record = {
            "paper_id": entry.paper_id,
            "title": papers[entry.paper_id].title,
            "interest": entry.interest,
        }
        if entry.interest in gate.w_pos and entry.llm_topic == topic.id:
            positives.append(_Example(entry.paper_id, 1, gate.w_pos[entry.interest]))
            positive_records.append(record)
        if entry.interest in gate.w_neg and entry.negative_topic == topic.id:
            explicit_negatives.append(_Example(entry.paper_id, 0, gate.w_neg[entry.interest]))
            negative_records.append(record)
    positive_weight = sum(example.weight for example in seed_examples + positives)
    excluded = seed_ids | {entry.paper_id for entry in feedback}
    background_pool = [paper_id for paper_id in background_candidates if paper_id not in excluded]
    background_ids = Random(0).sample(background_pool, min(gate.n_background, len(background_pool)))
    background_weight = positive_weight / len(background_ids) if background_ids else 0.0
    background = [_Example(paper_id, 0, background_weight) for paper_id in background_ids]
    if not background and not explicit_negatives:
        logger.info("Topic %s has no negative examples. Using a constant gate score.", topic.id)
    baseline = seed_examples + background
    explicit = positives + explicit_negatives
    model = _fit(topic, baseline + explicit, vectors)
    top_titles = []
    if pool:
        predictions = model.probabilities(np.stack([vectors[paper_id] for paper_id in pool]))
        order = np.argsort(-predictions, kind="stable")[:10]
        top_titles = [papers[pool[index]].title for index in order]
    report = {
        "topic_id": topic.id,
        "name": topic.name,
        "hyperparameters": {**asdict(gate), "penalty": "l2", "w_background": background_weight},
        "seeds": [
            {"ref": ref, "paper_id": paper.id, "title": paper.title, "status": "ok"}
            if paper is not None else {"ref": ref, "status": "not_found"}
            for ref, paper in seeds.items()
        ],
        "positives": {
            "seeds": len(seed_ids),
            "feedback": len(positives),
            "total_weight": positive_weight,
            "feedback_papers": positive_records,
        },
        "negatives": {
            "explicit": len(explicit_negatives),
            "explicit_papers": negative_records,
            "background": len(background_ids),
            "background_total_weight": positive_weight if background_ids else 0.0,
        },
        "metrics": {
            "explicit_auc": _explicit_auc(topic, explicit, baseline, vectors),
            "pool_top10": top_titles,
        },
    }
    return model, report


def _write_artifact(path: Path, content: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            tmp.write(content)
            tmp.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def resolve_profile_seeds(
    db: Database,
    profile: Profile,
    resolve_seed: Callable[[str], SourceRecord | None],
) -> dict[str, dict[str, Paper | None]]:
    """Resolve each active seed once and enforce the interest path's minimum."""
    resolved = {}
    topic_seeds = {}
    for topic in profile.active_topics:
        seeds = {}
        for ref in topic.seeds:
            if ref not in resolved:
                resolved[ref] = _seed_paper(db, ref, resolve_seed)
            seeds[ref] = resolved[ref]
        topic_seeds[topic.id] = seeds
    if profile.paths["interest"]:
        errors = seed_shortfalls(topic_seeds)
        if errors:
            raise GateTrainingError(" ".join(errors.values()))
    return topic_seeds


def seed_shortfalls(topic_seeds: dict[str, dict[str, Paper | None]]) -> dict[str, str]:
    errors = {}
    for topic_id, seeds in topic_seeds.items():
        seed_count = len({paper.id for paper in seeds.values() if paper is not None})
        if seed_count < MIN_TOPIC_SEEDS:
            missing = ", ".join(ref for ref, paper in seeds.items() if paper is None)
            detail = f" Unavailable seeds: {missing}." if missing else ""
            errors[topic_id] = (
                f"Topic {topic_id} requires {MIN_TOPIC_SEEDS} distinct usable seeds (found {seed_count}).{detail}"
            )
    return errors


def _seed_papers(topic_seeds: dict[str, dict[str, Paper | None]]) -> dict[int, Paper]:
    return {
        paper.id: paper for seeds in topic_seeds.values() for paper in seeds.values() if paper is not None
    }


def _embedded_seeds(
    db: Database, settings: Settings, profile: Profile,
    topic_seeds: dict[str, dict[str, Paper | None]],
) -> dict[str, dict[str, Paper | None]]:
    dimensions = settings.embedding["dimensions"]
    missing = set()
    for paper_id, paper in _seed_papers(topic_seeds).items():
        vector = db.get_embedding(paper_id, settings.embedding["model"])
        if vector is None or vector.shape != (dimensions,):
            if profile.paths["interest"]:
                raise GateTrainingError(f"Could not embed seed paper {paper.title}")
            missing.add(paper_id)
    return {
        topic_id: {ref: paper if paper and paper.id not in missing else None for ref, paper in seeds.items()}
        for topic_id, seeds in topic_seeds.items()
    }


def prepare_seeds(
    db: Database, settings: Settings, profile: Profile, client: EmbeddingClient,
    resolve_seed: Callable[[str], SourceRecord | None],
) -> dict[str, dict[str, Paper | None]]:
    """Resolve and embed the profile's active seeds independently of gate artifacts."""
    topic_seeds = resolve_profile_seeds(db, profile, resolve_seed)
    embed_papers(db, settings, client, _seed_papers(topic_seeds).values())
    return _embedded_seeds(db, settings, profile, topic_seeds)


def train_gate(
    db: Database,
    settings: Settings,
    profile: Profile,
    client: EmbeddingClient,
    resolve_seed: Callable[[str], SourceRecord | None],
    gate_dir: Path,
    *,
    prepared: dict[str, dict[str, Paper | None]] | None = None,
) -> GateModels | None:
    """Train active topic models and write their parameters and diagnostics."""
    if prepared is None:
        topic_seeds = prepare_seeds(db, settings, profile, client, resolve_seed)
    else:
        topic_seeds = _embedded_seeds(db, settings, profile, prepared)
    shortfalls = seed_shortfalls(topic_seeds)
    trainable = [topic for topic in profile.active_topics if topic.id not in shortfalls]
    trainable_ids = {topic.id for topic in trainable}
    for path in gate_dir.glob("*.yaml"):
        if path.stem not in trainable_ids:
            path.unlink()
    if not trainable:
        return None
    model_name = settings.embedding["model"]
    dimensions = settings.embedding["dimensions"]
    papers = {paper.id: paper for paper in db.iter_papers()}
    vectors = {
        row["paper_id"]: decode_vector(row["vector"], dimensions)
        for row in db.conn.execute(
            "SELECT paper_id, vector FROM embeddings WHERE model = ? AND dim = ?",
            (model_name, dimensions),
        )
    }
    feedback = _feedback(db)
    seed_ids = profile_seed_ids(db, profile).union(_seed_papers(topic_seeds))
    pool = [
        paper.id for paper in papers.values()
        if paper.status == Status.EMBEDDED and paper.id in vectors and paper.id not in seed_ids
    ]
    background_pool = sorted(vectors)
    models, reports = {}, {}
    for topic in trainable:
        models[topic.id], reports[topic.id] = _train_topic(
            topic, topic_seeds[topic.id], feedback, papers, vectors, background_pool,
            pool=pool,
        )

    version = datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
    models_dir = gate_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    parameters = {
            "model_version": version,
            "embedding_model": model_name,
            "topics": {
                topic_id: {
                    "coefficients": model.coefficients.tolist(),
                    "intercept": model.intercept,
                }
                for topic_id, model in models.items()
            },
    }
    _write_artifact(models_dir / f"{version}.json", json.dumps(parameters))
    for topic_id, report in reports.items():
        _write_artifact(
            gate_dir / f"{topic_id}.yaml",
            yaml.safe_dump({**report, "model_version": version}, sort_keys=False, allow_unicode=True),
        )
    return GateModels(model_version=version, embedding_model=model_name, topics=models,
                      seed_ids=seed_ids)


def score_pool(
    db: Database, settings: Settings, models: GateModels | None, run_date: date
) -> list[PoolScore]:
    """Score the embedded pool with the trained topics."""
    if models is None:
        return []
    model_name = settings.embedding["model"]
    if models.embedding_model != model_name:
        raise ValueError("Gate models and settings must use the same embedding model")
    cutoff = run_date - timedelta(days=settings.arxiv_window_days)
    rows = [
        row for row in db.conn.execute(
            """
            SELECT p.id, e.dim, e.vector FROM papers p
            JOIN embeddings e ON e.paper_id = p.id AND e.model = ? AND e.dim = ?
            WHERE p.status = ? AND (p.bucket != ? OR p.paper_date BETWEEN ? AND ?)
            ORDER BY p.id
            """,
            (
                model_name, settings.embedding["dimensions"], Status.EMBEDDED,
                Bucket.ARXIV, cutoff.isoformat(), run_date.isoformat(),
            ),
        )
        if row["id"] not in models.seed_ids
    ]
    if not rows:
        return []
    vectors = np.stack([decode_vector(row["vector"], row["dim"]) for row in rows])
    topic_scores = {
        topic_id: model.probabilities(vectors)
        for topic_id, model in models.topics.items()
    }
    scores = []
    for index, row in enumerate(rows):
        per_topic = {topic_id: float(values[index]) for topic_id, values in topic_scores.items()}
        scores.append(PoolScore(
            paper_id=row["id"],
            gate_score=max(per_topic.values()),
            topic_scores=per_topic,
            gate_model_version=models.model_version,
        ))
    return scores


def gate_status(gate_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return one summary row per topic with a published status report."""
    gate_dir = user_paths().gate_dir if gate_dir is None else gate_dir
    rows = []
    for path in sorted(gate_dir.glob("*.yaml")):
        report = yaml.safe_load(path.read_text(encoding="utf-8"))
        rows.append({
            "topic_id": report["topic_id"],
            "name": report["name"],
            "model_version": report["model_version"],
            "seeds_ok": report["positives"]["seeds"],
            "seeds_missing": sum(seed["status"] == "not_found" for seed in report["seeds"]),
            "positive_feedback": report["positives"]["feedback"],
            "explicit_negatives": report["negatives"]["explicit"],
            "background": report["negatives"]["background"],
            "explicit_auc": report["metrics"]["explicit_auc"],
            "pool_top10": report["metrics"]["pool_top10"],
        })
    return rows


def explore_auc(db: Database) -> dict[str, int | float | None]:
    observations = db.conn.execute(
        """
        SELECT f.interest >= 4 AS liked, s.gate_score
        FROM feedback f JOIN screenings s USING (paper_id)
        WHERE s.path = 'explore' AND s.gate_score IS NOT NULL AND f.interest IN (1, 2, 4, 5)
        """
    ).fetchall()
    labels = [row["liked"] for row in observations]
    auc = None
    if len(set(labels)) == 2:
        auc = float(roc_auc_score(labels, [row["gate_score"] for row in observations]))
    return {"auc": auc, "positive": sum(labels), "negative": len(labels) - sum(labels)}
