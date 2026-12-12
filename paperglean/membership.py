"""Each topic's Membership Model: which papers of the pool are the topic's Members.

A topic's Membership Model is a logistic regression on the pool embedding, trained on the topic's Seeds against a
random background of the pool. No reader feedback of any kind enters it: what the reader engages with is the
Interest attribute's business (`paperglean/attributes/`), and letting it narrow the topic is how a topic collapses
onto one kind of paper. A paper is a Member at probability `MEMBER_PROBABILITY` or more; a paper that is a Member of
several topics belongs, once read, to the topic its Screening placed it under, and otherwise to the one that gives it
the highest probability (`choose_topic`).

Explore and `paperglean discover` use the same models to tell which research-map clusters the topics already cover.
"""

import json
import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import yaml
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from paperglean.config import Settings
from paperglean.gate_settings import GateSettings
from paperglean.embed.base import EmbeddingClient
from paperglean.embed.service import embed_papers
from paperglean.models import Paper, SourceRecord, Status
from paperglean.papers.refs import unversioned
from paperglean.paths import user_paths
from paperglean.profile import MIN_TOPIC_SEEDS, Profile, Topic
from paperglean.store.db import Database

logger = logging.getLogger(__name__)

# A paper is a Member of a topic when its Membership Model gives it at least this probability. Measured on a real
# multi-topic profile: at 0.5 about 90% of a topic's Members mention its subject in their title or abstract, at 0.4
# about 80% and at 0.3 about 40%.
MEMBER_PROBABILITY = 0.5
# A model whose scores (logits) over the pool span less than this separates nothing, so its topic has no Members.
SEPARATION = 1e-6

# Leave-one-seed-out ranks each held-out seed among every paper with a vector, screened or not, except
# the seeds; this is the share of seeds ranked within this many papers.
SEED_RECALL_AT = 50
# `membership_status` flags a topic for attention when its held-out seeds rank worse than this median...
SEEDS_POORLY_RECOVERED_RANK = 50
# ...or when screening placed at least this share of its Interest picks in another topic (or none),
# once it has screened at least `SCREENING_DISAGREES_MIN_SCREENED` of them.
SCREENING_DISAGREES_RATE = 0.3
SCREENING_DISAGREES_MIN_SCREENED = 10


class MembershipTrainingError(ValueError):
    """A topic lacks the seeds or embeddings needed to train."""


@dataclass(frozen=True)
class _TopicModel:
    coefficients: np.ndarray
    intercept: float

    def probabilities(self, vectors: np.ndarray) -> np.ndarray:
        return expit(vectors @ self.coefficients + self.intercept)


@dataclass(frozen=True)
class MembershipModels:
    """Each active topic's Membership Model, trained in one embedding space; `seed_ids` are every topic's Seeds."""

    model_version: str
    embedding_model: str
    topics: dict[str, _TopicModel]
    seed_ids: frozenset[int] = frozenset()


@dataclass(frozen=True)
class _Example:
    paper_id: int
    label: int
    weight: float


def _cached_seed_paper(db: Database, ref: str) -> Paper | None:
    kind, _, value = ref.partition(":")
    value = value.strip()
    if kind == "arxiv":
        paper_id = db.find_paper_id_by_arxiv_id(unversioned(value))
        return db.get_paper(paper_id) if paper_id is not None else None
    if kind == "doi":
        paper_id = db.find_paper_id_by_doi(value)
        return db.get_paper(paper_id) if paper_id is not None else None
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


def _fit(
    topic: Topic, examples: list[_Example], vectors: dict[int, np.ndarray],
    *, start: _TopicModel | None = None,
) -> _TopicModel:
    """Fit the topic's classifier; `start` warm-starts the solver from another model's parameters."""
    labels = [example.label for example in examples]
    matrix = np.stack([vectors[example.paper_id] for example in examples])
    if len(set(labels)) == 1:
        return _TopicModel(np.zeros(matrix.shape[1]), 0.0)
    model = LogisticRegression(C=topic.gate.C, max_iter=1000, warm_start=start is not None)
    if start is not None:
        model.coef_ = start.coefficients[np.newaxis, :].copy()
        model.intercept_ = np.array([start.intercept])
    model.fit(matrix, labels, sample_weight=[example.weight for example in examples])
    return _TopicModel(model.coef_[0], float(model.intercept_[0]))


def _is_constant(model: _TopicModel) -> bool:
    return not model.coefficients.any()


@dataclass(frozen=True)
class _Ranking:
    """The papers leave-one-seed-out ranks seeds among: ids and their vectors, row for row."""

    paper_ids: np.ndarray
    matrix: np.ndarray


def _ranking(vectors: dict[int, np.ndarray], exclude: frozenset[int]) -> _Ranking:
    """Every paper with a vector, whatever its status (screened and carded ones too), except `exclude`."""
    paper_ids = np.array([paper_id for paper_id in sorted(vectors) if paper_id not in exclude], dtype=np.int64)
    dimensions = next(iter(vectors.values())).shape[0] if vectors else 0
    matrix = np.stack([vectors[paper_id] for paper_id in paper_ids]) if len(paper_ids) else np.empty((0, dimensions))
    return _Ranking(paper_ids, matrix)


def _seed_loo(
    topic: Topic,
    seeds: dict[str, Paper | None],
    examples: list[_Example],
    model: _TopicModel,
    vectors: dict[int, np.ndarray],
    ranking: _Ranking,
) -> dict[str, Any] | None:
    """Rank each seed by a model trained without it (rank 1 is best).

    A seed is ranked among `ranking` without the topic's positive examples, which score high by
    construction. Every other example keeps its weight, background included. The refit starts from the
    full model's parameters, which it differs from by one example. None when nothing is left to rank
    against or the model is constant.
    """
    positives = [example.paper_id for example in examples if example.label == 1]
    competitors = ranking.matrix[~np.isin(ranking.paper_ids, positives)]
    if not len(competitors) or _is_constant(model):
        return None
    seed_ids = sorted({paper.id for paper in seeds.values() if paper is not None})
    paper_ranks = {}
    for seed_id in seed_ids:
        held_out = _fit(
            topic, [example for example in examples if example.paper_id != seed_id], vectors, start=model,
        )
        scores = competitors @ held_out.coefficients
        seed_score = vectors[seed_id] @ held_out.coefficients
        paper_ranks[seed_id] = 1 + int(np.count_nonzero(scores > seed_score))
    values = list(paper_ranks.values())
    return {
        "ranks": {ref: paper_ranks[paper.id] for ref, paper in seeds.items() if paper is not None},
        "median_rank": float(np.median(values)),
        f"recall_at_{SEED_RECALL_AT}": sum(rank <= SEED_RECALL_AT for rank in values) / len(values),
        "pool": len(competitors),
    }


def _member_rows(model: _TopicModel, matrix: np.ndarray) -> np.ndarray:
    """Row indices of `matrix` the model scores at `MEMBER_PROBABILITY` or more.

    A model that scores every paper alike (trained without background, or on identical vectors) separates nothing,
    so its topic has no Members: comparing such scores with the threshold would depend on rounding.
    """
    if not len(matrix):
        return np.empty(0, dtype=np.int64)
    logits = matrix @ model.coefficients + model.intercept
    if np.ptp(logits) < SEPARATION:
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(logits >= np.log(MEMBER_PROBABILITY / (1 - MEMBER_PROBABILITY)))


def _train_topic(
    topic: Topic,
    seeds: dict[str, Paper | None],
    papers: dict[int, Paper],
    vectors: dict[int, np.ndarray],
    background_candidates: list[int],
    *,
    pool: list[int],
    ranking: _Ranking,
    screening: dict[str, int] | None = None,
) -> tuple[_TopicModel, dict[str, Any]]:
    """Train one topic's Membership Model from its Seeds and a background, and build its report.

    The background is up to `gate.n_background` papers drawn with `Random(0)` from every paper with a vector except
    the Seeds, weighing together as much as the Seeds. `pool` holds the unscreened papers `pool_top10` previews;
    `ranking` is what leave-one-seed-out ranks among.
    """
    gate = topic.gate
    seed_ids = {paper.id for paper in seeds.values() if paper is not None}
    seed_examples = [_Example(paper_id, 1, gate.w_seed) for paper_id in sorted(seed_ids)]
    seed_weight = sum(example.weight for example in seed_examples)
    background_pool = [paper_id for paper_id in background_candidates if paper_id not in seed_ids]
    background_ids = Random(0).sample(background_pool, min(gate.n_background, len(background_pool)))
    background_weight = seed_weight / len(background_ids) if background_ids else 0.0
    background = [_Example(paper_id, 0, background_weight) for paper_id in background_ids]
    if not background:
        logger.info("Topic %s has no background papers, so it has no Members yet.", topic.id)
    examples = seed_examples + background
    model = _fit(topic, examples, vectors)
    top_titles = []
    if pool:
        pool_matrix = np.stack([vectors[paper_id] for paper_id in pool])
        rows = _member_rows(model, pool_matrix)
        predictions = model.probabilities(pool_matrix[rows]) if len(rows) else np.empty(0)
        order = rows[np.argsort(-predictions, kind="stable")[:10]]
        top_titles = [papers[pool[index]].title for index in order]
    screening = screening or {"screened": 0, "mismatched": 0}
    report = {
        "topic_id": topic.id,
        "name": topic.name,
        "hyperparameters": {**asdict(gate), "penalty": "l2", "w_background": background_weight},
        "seeds": [
            {"ref": ref, "paper_id": paper.id, "title": paper.title, "status": "ok"}
            if paper is not None else {"ref": ref, "status": "not_found"}
            for ref, paper in seeds.items()
        ],
        "positives": {"seeds": len(seed_ids), "total_weight": seed_weight},
        "negatives": {"background": len(background_ids), "background_total_weight": seed_weight if background_ids else 0.0},
        "metrics": {
            "pool_top10": top_titles,
            "seed_loo": _seed_loo(topic, seeds, examples, model, vectors, ranking),
            "screening": {
                **screening,
                "mismatch_rate": screening["mismatched"] / screening["screened"] if screening["screened"] else None,
            },
        },
    }
    return model, report


def fit_preview_gate(
    paper_ids: Iterable[int], vectors: dict[int, np.ndarray], gate: GateSettings, *, exclude: Iterable[int] = (),
) -> _TopicModel:
    """Fit a gate for a topic that does not exist yet, with the given papers standing in for its seeds.

    Each paper with a vector is a positive of weight `gate.w_seed`. The background is sampled and weighted as
    `_train_topic` samples it: up to `gate.n_background` papers drawn with `Random(0)` from the other vectors
    (not the positives, not `exclude`), together weighing as much as the positives. Raises MembershipTrainingError
    when none of the papers has a vector.
    """
    positive_ids = sorted({paper_id for paper_id in paper_ids if paper_id in vectors})
    if not positive_ids:
        raise MembershipTrainingError("None of the papers has an embedding")
    positives = [_Example(paper_id, 1, gate.w_seed) for paper_id in positive_ids]
    excluded = set(positive_ids) | set(exclude)
    background_pool = [paper_id for paper_id in sorted(vectors) if paper_id not in excluded]
    background_ids = Random(0).sample(background_pool, min(gate.n_background, len(background_pool)))
    weight = gate.w_seed * len(positives) / len(background_ids) if background_ids else 0.0
    background = [_Example(paper_id, 0, weight) for paper_id in background_ids]
    topic = Topic(id="preview", name="preview", description="", seeds=(), active=True, gate=gate)
    return _fit(topic, positives + background, vectors)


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
            raise MembershipTrainingError(" ".join(errors.values()))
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
    dimensions = settings.embedding.dimensions
    missing = set()
    for paper_id, paper in _seed_papers(topic_seeds).items():
        vector = db.get_embedding(paper_id, settings.embedding.space)
        if vector is None or vector.shape != (dimensions,):
            if profile.paths["interest"]:
                raise MembershipTrainingError(f"Could not embed seed paper {paper.title}")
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


def accepted_topics(
    paper_ids: np.ndarray, matrix: np.ndarray, models: dict[str, _TopicModel], *, exclude: frozenset[int] = frozenset(),
) -> dict[int, dict[str, float]]:
    """For each paper some model accepts (rows of `matrix`, ids in `paper_ids`), the accepting topics and their
    probabilities. Papers in `exclude` (the Seeds) are nobody's Members."""
    accepted: dict[int, dict[str, float]] = {}
    for topic_id in sorted(models):
        model = models[topic_id]
        rows = _member_rows(model, matrix)
        if not len(rows):
            continue
        probabilities = model.probabilities(matrix[rows])
        for paper_id, probability in zip(paper_ids[rows].tolist(), probabilities.tolist(), strict=True):
            if paper_id not in exclude:
                accepted.setdefault(paper_id, {})[topic_id] = probability
    return accepted


def choose_topic(probabilities: Mapping[str, float], preferred: str | None = None) -> str:
    """The topic a paper belongs to among those that accept it (`probabilities`): `preferred` (the topic its Screening
    placed it in, when that may count) if it accepts the paper, otherwise the highest probability (ties to the topic id
    that sorts first)."""
    if preferred is not None and preferred in probabilities:
        return preferred
    return min(probabilities, key=lambda topic_id: (-probabilities[topic_id], topic_id))


def group_members(
    accepted: Mapping[int, Mapping[str, float]], topic_ids: Iterable[str], preferred: Mapping[int, str] | None = None,
) -> dict[str, dict[int, float]]:
    """Each topic's Members and their probabilities for that topic: every accepted paper in the topic `choose_topic`
    gives it, with `preferred` mapping read papers to the topic their Screening placed them in."""
    result: dict[str, dict[int, float]] = {topic_id: {} for topic_id in topic_ids}
    preferred = preferred or {}
    for paper_id, probabilities in accepted.items():
        topic_id = choose_topic(probabilities, preferred.get(paper_id))
        result.setdefault(topic_id, {})[paper_id] = probabilities[topic_id]
    return result


def assign_members(
    paper_ids: np.ndarray, matrix: np.ndarray, models: dict[str, _TopicModel], *, exclude: frozenset[int] = frozenset(),
    preferred: Mapping[int, str] | None = None,
) -> dict[str, dict[int, float]]:
    """Each topic's Members and their membership probabilities, from the rows of `matrix` (ids in `paper_ids`).

    A paper that several models accept belongs to the topic `preferred` names for it when that topic accepts it (the
    topic a read paper's Screening placed it in), otherwise to the one with the highest probability.
    """
    return group_members(accepted_topics(paper_ids, matrix, models, exclude=exclude), models, preferred)


def membership_probabilities(
    db: Database, settings: Settings, models: "MembershipModels | None",
) -> dict[int, dict[str, float]]:
    """Every paper of the pool some topic accepts, with the accepting topics' probabilities; Seeds excluded."""
    if models is None or not models.topics:
        return {}
    if models.embedding_model != settings.embedding.space:
        raise ValueError("Membership models and settings must use the same embedding model")
    vectors = db.embedding_vectors(settings.embedding.space, settings.embedding.dimensions)
    if not vectors:
        return {}
    paper_ids = np.fromiter(vectors, dtype=np.int64, count=len(vectors))
    matrix = np.stack(list(vectors.values()))
    return accepted_topics(paper_ids, matrix, models.topics, exclude=models.seed_ids)


def members(
    db: Database, settings: Settings, models: "MembershipModels | None", *, preferred: Mapping[int, str] | None = None,
) -> dict[str, dict[int, float]]:
    """Each active topic's Members (paper id: membership probability) over the whole pool, Seeds excluded."""
    if models is None or not models.topics:
        return {}
    return group_members(membership_probabilities(db, settings, models), models.topics, preferred)


def topic_probabilities(
    db: Database, settings: Settings, models: "MembershipModels | None", paper_ids: Iterable[int],
) -> dict[int, dict[str, float]]:
    """Each paper's membership probability for every topic (papers without a vector are left out)."""
    ids = list(paper_ids)
    if models is None or not models.topics or not ids or models.embedding_model != settings.embedding.space:
        return {}
    vectors = db.embedding_vectors_for(ids, settings.embedding.space, settings.embedding.dimensions)
    if not vectors:
        return {}
    present = list(vectors)
    matrix = np.stack([vectors[paper_id] for paper_id in present])
    probabilities = {topic_id: model.probabilities(matrix) for topic_id, model in models.topics.items()}
    return {
        paper_id: {topic_id: float(values[row]) for topic_id, values in probabilities.items()}
        for row, paper_id in enumerate(present)
    }


def train_membership(
    db: Database,
    settings: Settings,
    profile: Profile,
    client: EmbeddingClient,
    resolve_seed: Callable[[str], SourceRecord | None],
    gate_dir: Path,
    *,
    prepared: dict[str, dict[str, Paper | None]] | None = None,
) -> MembershipModels | None:
    """Train every active topic's Membership Model and write its parameters and report to `gate_dir`."""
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
    model_name = settings.embedding.space
    dimensions = settings.embedding.dimensions
    papers = {paper.id: paper for paper in db.iter_papers()}
    vectors = db.embedding_vectors(model_name, dimensions)
    screening = db.screening_agreement()
    seed_ids = profile_seed_ids(db, profile).union(_seed_papers(topic_seeds))
    pool = [
        paper.id for paper in papers.values()
        if paper.status == Status.EMBEDDED and paper.id in vectors and paper.id not in seed_ids
    ]
    background_pool = sorted(vectors)
    ranking = _ranking(vectors, seed_ids)
    models, reports = {}, {}
    for topic in trainable:
        models[topic.id], reports[topic.id] = _train_topic(
            topic, topic_seeds[topic.id], papers, vectors, background_pool,
            pool=pool, ranking=ranking, screening=screening.get(topic.id),
        )
    if vectors:
        paper_ids = np.fromiter(vectors, dtype=np.int64, count=len(vectors))
        assigned = assign_members(paper_ids, np.stack(list(vectors.values())), models, exclude=frozenset(seed_ids))
        for topic_id, report in reports.items():
            report["members"] = len(assigned[topic_id])

    version = datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
    models_dir = gate_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    parameters = {
        "model_version": version,
        "embedding_model": model_name,
        "topics": {
            topic_id: {"coefficients": model.coefficients.tolist(), "intercept": model.intercept}
            for topic_id, model in models.items()
        },
    }
    _write_artifact(models_dir / f"{version}.json", json.dumps(parameters))
    for topic_id, report in reports.items():
        _write_artifact(
            gate_dir / f"{topic_id}.yaml",
            yaml.safe_dump({**report, "model_version": version}, sort_keys=False, allow_unicode=True),
        )
    return MembershipModels(model_version=version, embedding_model=model_name, topics=models, seed_ids=seed_ids)


def load_models(gate_dir: Path) -> MembershipModels | None:
    """Load the newest trained models for the topics that still have a report.

    Reads `gate_dir/models/<version>.json`, the parameters `train_membership` writes. `seed_ids` is not stored
    there and is left empty. None when no model file exists or none of its topics has a report.
    """
    files = sorted((gate_dir / "models").glob("*.json"), key=lambda path: path.stem)
    if not files:
        return None
    parameters = json.loads(files[-1].read_text(encoding="utf-8"))
    reported = {path.stem for path in gate_dir.glob("*.yaml")}
    topics = {
        topic_id: _TopicModel(np.array(model["coefficients"], dtype=float), float(model["intercept"]))
        for topic_id, model in parameters["topics"].items()
        if topic_id in reported
    }
    if not topics:
        return None
    return MembershipModels(
        model_version=parameters["model_version"], embedding_model=parameters["embedding_model"], topics=topics,
    )


def _attention(median_rank: float | None, screened: int | None, mismatch_rate: float | None) -> list[str]:
    attention = []
    if median_rank is not None and median_rank > SEEDS_POORLY_RECOVERED_RANK:
        attention.append("seeds_poorly_recovered")
    if (
        screened is not None and mismatch_rate is not None
        and screened >= SCREENING_DISAGREES_MIN_SCREENED and mismatch_rate >= SCREENING_DISAGREES_RATE
    ):
        attention.append("screening_often_disagrees")
    return attention


def membership_status(gate_dir: Path | None = None) -> list[dict[str, Any]]:
    """One summary row per topic with a published report.

    `members` is the topic's Member count when the model was trained (None in reports written before Membership
    Models). `screened` and `mismatch_rate` count the topic's Interest-path screenings and the share that screening
    placed under another topic or none.
    """
    gate_dir = user_paths().gate_dir if gate_dir is None else gate_dir
    rows = []
    for path in sorted(gate_dir.glob("*.yaml")):
        report = yaml.safe_load(path.read_text(encoding="utf-8"))
        metrics = report["metrics"]
        seed_loo = metrics.get("seed_loo") or {}
        screening = metrics.get("screening") or {}
        median_rank = seed_loo.get("median_rank")
        screened = screening.get("screened")
        mismatch_rate = screening.get("mismatch_rate")
        rows.append({
            "topic_id": report["topic_id"],
            "name": report["name"],
            "model_version": report["model_version"],
            "seeds_ok": report["positives"]["seeds"],
            "seeds_missing": sum(seed["status"] == "not_found" for seed in report["seeds"]),
            "background": report["negatives"]["background"],
            "members": report.get("members"),
            "seed_median_rank": median_rank,
            "seed_recall_at_50": seed_loo.get(f"recall_at_{SEED_RECALL_AT}"),
            "screened": screened,
            "mismatch_rate": mismatch_rate,
            "attention": _attention(median_rank, screened, mismatch_rate),
            "pool_top10": metrics["pool_top10"],
        })
    return rows


def explore_auc(db: Database, *, passed_over: bool = False) -> dict[str, int | float | None]:
    """How well membership probabilities (the best topic's) separate engaged Explore cards from disliked ones (and,
    with `passed_over`, from cards only marked read). Explore cards screened before Membership Models carry the old
    gate score."""
    observations = db.explore_gate_observations(passed_over=passed_over)
    labels = [liked for liked, _ in observations]
    auc = None
    if len(set(labels)) == 2:
        auc = float(roc_auc_score(labels, [gate_score for _, gate_score in observations]))
    return {"auc": auc, "positive": sum(labels), "negative": len(labels) - sum(labels)}
