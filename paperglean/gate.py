"""Train interest models and score the paper pool."""

import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, replace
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
from paperglean.gate_settings import GateSettings
from paperglean.embed.base import EmbeddingClient
from paperglean.embed.service import embed_papers
from paperglean.models import Paper, PoolScore, SourceRecord, Status
from paperglean.papers.refs import unversioned
from paperglean.paths import user_paths
from paperglean.pipeline import facets
from paperglean.profile import MIN_TOPIC_SEEDS, Profile, Topic
from paperglean.store.db import Database

logger = logging.getLogger(__name__)

# Leave-one-seed-out ranks each held-out seed among every paper with a vector, screened or not, except
# seeds and the topic's positive examples; this is the share of seeds ranked within this many papers.
SEED_RECALL_AT = 50
# `gate_status` flags a topic for attention when its held-out seeds rank worse than this median...
SEEDS_POORLY_RECOVERED_RANK = 50
# ...or when screening placed at least this share of its Interest picks in another topic (or none),
# once it has screened at least `SCREENING_DISAGREES_MIN_SCREENED` of them.
SCREENING_DISAGREES_RATE = 0.3
SCREENING_DISAGREES_MIN_SCREENED = 10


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
    # Each topic's membership model (`_membership`): what belongs to the topic, which feedback cannot narrow.
    # Models trained before it existed load without it.
    membership: dict[str, _TopicModel] = field(default_factory=dict)


@dataclass(frozen=True)
class _Feedback:
    """A screened paper and the user's feedback on it, if any (see `gate_feedback`)."""

    paper_id: int
    path: str
    has_feedback: bool
    interest: int | None
    deep_marked: bool
    engaged: bool
    disliked: bool
    llm_topic: str | None
    queue_topic: str | None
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
        paper_id = db.find_paper_id_by_arxiv_id(unversioned(value))
        return db.get_paper(paper_id) if paper_id is not None else None
    return db.find_paper_by_title(value)


def resolved_seed_ids(db: Database, refs: Iterable[str]) -> list[int]:
    """The paper ids of the given seed references already in the pool, in order."""
    return [paper.id for ref in refs if (paper := _cached_seed_paper(db, ref)) is not None]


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
    return [_Feedback(**row) for row in db.gate_feedback()]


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
class Ranking:
    """The papers leave-one-seed-out ranks seeds among: ids and their vectors, row for row."""

    paper_ids: np.ndarray
    matrix: np.ndarray


def ranking_pool(vectors: dict[int, np.ndarray], exclude: frozenset[int]) -> Ranking:
    """Every paper with a vector, whatever its status (screened and carded ones too), except `exclude`."""
    paper_ids = np.array([paper_id for paper_id in sorted(vectors) if paper_id not in exclude], dtype=np.int64)
    dimensions = next(iter(vectors.values())).shape[0] if vectors else 0
    matrix = np.stack([vectors[paper_id] for paper_id in paper_ids]) if len(paper_ids) else np.empty((0, dimensions))
    return Ranking(paper_ids, matrix)


def _seed_loo(
    topic: Topic,
    seeds: dict[str, Paper | None],
    examples: list[_Example],
    model: _TopicModel,
    vectors: dict[int, np.ndarray],
    ranking: Ranking,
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


def _cap_feedback(
    seeds: list[_Example], positives: list[_Example], deep: list[_Example], gate: GateSettings,
) -> tuple[list[_Example], list[_Example], float]:
    """Scale feedback positives down so together they weigh at most `gate.feedback_cap` times the seeds.

    Only shown cards can be rated, so uncapped feedback is a closed loop: it pulls the topic toward the part of it
    already shown, and the next cards come from there too. Returns the scaled examples and the factor (1 when the
    feedback is within the cap).
    """
    feedback = sum(example.weight for example in positives + deep)
    limit = gate.feedback_cap * sum(example.weight for example in seeds)
    if feedback <= limit:
        return positives, deep, 1.0
    scale = limit / feedback

    def scaled(examples: list[_Example]) -> list[_Example]:
        # A weight of zero would break the solver's sample weights; such examples are dropped instead.
        return [replace(example, weight=example.weight * scale) for example in examples if scale > 0]

    return scaled(positives), scaled(deep), scale


def _train_topic(
    topic: Topic,
    seeds: dict[str, Paper | None],
    feedback: list[_Feedback],
    papers: dict[int, Paper],
    vectors: dict[int, np.ndarray],
    background_candidates: list[int],
    *,
    pool: list[int],
    ranking: Ranking,
    screening: dict[str, int] | None = None,
) -> tuple[_TopicModel, dict[str, Any]]:
    """Train one topic and build its report.

    `pool` is the unscreened pool `pool_top10` previews; `ranking` is what leave-one-seed-out ranks among.
    """
    gate = topic.gate
    seed_ids = {paper.id for paper in seeds.values() if paper is not None}
    seed_examples = [_Example(paper_id, 1, gate.w_seed) for paper_id in sorted(seed_ids)]
    positives, deep_positives, explicit_negatives, mismatch_negatives = [], [], [], []
    positive_records, deep_records, negative_records, mismatch_records = [], [], [], []
    for entry in feedback:
        if entry.paper_id not in vectors:
            continue
        record = {
            "paper_id": entry.paper_id,
            "title": papers[entry.paper_id].title,
            "interest": entry.interest,
        }
        if entry.llm_topic == topic.id and entry.interest in gate.w_pos:
            positives.append(_Example(entry.paper_id, 1, gate.w_pos[entry.interest]))
            positive_records.append(record)
        elif entry.llm_topic == topic.id and entry.interest is None and entry.deep_marked and gate.w_deep:
            deep_positives.append(_Example(entry.paper_id, 1, gate.w_deep))
            deep_records.append(record)
        if entry.disliked and entry.interest in gate.w_neg and entry.negative_topic == topic.id:
            explicit_negatives.append(_Example(entry.paper_id, 0, gate.w_neg[entry.interest]))
            negative_records.append(record)
        elif (
            entry.path == "interest" and entry.queue_topic == topic.id and entry.llm_topic != topic.id
            and not entry.engaged and gate.w_mismatch
        ):
            mismatch_negatives.append(_Example(entry.paper_id, 0, gate.w_mismatch))
            mismatch_records.append({**record, "screened_topic": entry.llm_topic})
    positives, deep_positives, feedback_scale = _cap_feedback(seed_examples, positives, deep_positives, gate)
    positive_weight = sum(example.weight for example in seed_examples + positives + deep_positives)
    excluded = (
        seed_ids
        | {entry.paper_id for entry in feedback if entry.has_feedback}
        | {example.paper_id for example in mismatch_negatives}
    )
    background_pool = [paper_id for paper_id in background_candidates if paper_id not in excluded]
    background_ids = Random(0).sample(background_pool, min(gate.n_background, len(background_pool)))
    background_weight = positive_weight / len(background_ids) if background_ids else 0.0
    background = [_Example(paper_id, 0, background_weight) for paper_id in background_ids]
    if not background and not explicit_negatives and not mismatch_negatives:
        logger.info("Topic %s has no negative examples. Using a constant gate score.", topic.id)
    # The user's own feedback is what explicit_auc cross-validates; the rest always trains.
    baseline = seed_examples + background + mismatch_negatives
    explicit = positives + deep_positives + explicit_negatives
    model = _fit(topic, baseline + explicit, vectors)
    negatives = mismatch_negatives + explicit_negatives
    membership = _membership(topic, seed_examples, background_ids, negatives, vectors)
    top_titles = []
    pool_matrix = np.stack([vectors[paper_id] for paper_id in pool]) if pool else None
    if pool_matrix is not None:
        predictions = model.probabilities(pool_matrix)
        order = np.argsort(-predictions, kind="stable")[:10]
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
        "positives": {
            "seeds": len(seed_ids),
            "feedback": len(positive_records),
            "deep": len(deep_records),
            "total_weight": positive_weight,
            "feedback_scale": feedback_scale,
            "feedback_papers": positive_records,
            "deep_papers": deep_records,
        },
        "negatives": {
            "explicit": len(explicit_negatives),
            "explicit_papers": negative_records,
            "mismatch": len(mismatch_negatives),
            "mismatch_papers": mismatch_records,
            "background": len(background_ids),
            "background_total_weight": positive_weight if background_ids else 0.0,
        },
        "metrics": {
            "explicit_auc": _explicit_auc(topic, explicit, baseline, vectors),
            "pool_top10": top_titles,
            "seed_loo": _seed_loo(topic, seeds, baseline + explicit, model, vectors, ranking),
            "screening": {
                **screening,
                "mismatch_rate": screening["mismatched"] / screening["screened"] if screening["screened"] else None,
            },
        },
    }
    if topic.facets:
        def refit(without: frozenset[int]) -> _TopicModel:
            kept = [example for example in seed_examples if example.paper_id not in without]
            return _membership(topic, kept, background_ids, negatives, vectors)

        report["facets"] = facet_report(
            topic, seeds, membership, refit, vectors, ranking, set(pool),
            {paper_id: paper.title for paper_id, paper in papers.items()},
        )
    return model, membership, report


def _membership(
    topic: Topic, seeds: list[_Example], background_ids: list[int], negatives: list[_Example],
    vectors: dict[int, np.ndarray],
) -> _TopicModel:
    """The topic's membership model: the gate without feedback positives, which decides what belongs to the topic.

    Seeds alone define the boundary, with the same background (weighing as much as the seeds) and the explicit and
    mismatch negatives, so ratings and deep marks, which only shown cards can get, never narrow it. The gate
    itself, with capped feedback, ranks papers inside a facet (see `paperglean/facets.py`).
    """
    seed_weight = sum(example.weight for example in seeds)
    weight = seed_weight / len(background_ids) if background_ids else 0.0
    background = [_Example(paper_id, 0, weight) for paper_id in background_ids]
    return _fit(topic, seeds + background + negatives, vectors)


# A declared facet's report lists this many of its member papers, best first.
FACET_TOP_TITLES = 5


def facet_report(
    topic: Topic, seeds: dict[str, Paper | None], membership: _TopicModel,
    refit: Callable[[frozenset[int]], _TopicModel], vectors: dict[int, np.ndarray], ranking: Ranking,
    candidates: set[int], titles: dict[int, str],
) -> list[dict[str, Any]]:
    """What seed research needs to judge each declared facet of `topic`.

    - `seeds`, `seeds_missing`: its seeds found with a vector, and the references not found.
    - `members`: member papers beyond the seeds that the facet claims (`pipeline.facets.anchor_facets`), and
      `candidates`, those still unscreened; `top_titles`, its best-scoring members.
    - `own_seed_rank`: each of its seeds ranked, by a membership model trained without the facet's seeds, among
      every paper with a vector but the topic's seeds (rank 1 is best), and their median. Low ranks mean the other
      seeds already reach the facet; high ranks mean the facet depends on its own seeds.
    - `closer_to`: other facets with how many of this facet's seeds sit closer to their anchor than to its own.
    - `attention`: `overlaps` when at least half of its seeds sit closer to one other facet, `no_members` when
      it claims no member paper beyond its seeds, `no_seeds` when none of its seeds was found.

    `refit` trains the membership model without the given seed papers; `ranking` holds the papers to rank among.
    """
    groups = []
    for facet in topic.facets:
        found = [seeds[ref].id for ref in facet.seeds if seeds.get(ref) is not None and seeds[ref].id in vectors]
        groups.append((facet, found, [ref for ref in facet.seeds if seeds.get(ref) is None]))
    usable = [(facet, found) for facet, found, _ in groups if found]
    claims: dict[str, list[int]] = {facet.id: [] for facet, _ in usable}
    closer: dict[str, dict[str, int]] = {}
    if usable and len(ranking.paper_ids):
        logits = ranking.matrix @ membership.coefficients + membership.intercept
        rows = facets.member_rows(logits)
        seed_vectors = [np.stack([vectors[paper_id] for paper_id in found]) for _, found in usable]
        built = facets.anchor_facets(ranking.matrix[rows], seed_vectors, len(usable), 1)
        order = np.argsort(-logits[rows], kind="stable")
        for position in order.tolist():
            if (index := int(built.claimed[position])) >= 0:
                claims[usable[index][0].id].append(int(ranking.paper_ids[rows[position]]))
        for (facet, _), counts in zip(usable, facets.seed_closeness(seed_vectors), strict=True):
            closer[facet.id] = {usable[other][0].id: count for other, count in sorted(counts.items())}
    report = []
    for facet, found, missing in groups:
        entry: dict[str, Any] = {"id": facet.id, "name": facet.name, "seeds": len(found), "seeds_missing": missing}
        if not found:
            report.append({**entry, "attention": ["no_seeds"]})
            continue
        claimed = claims.get(facet.id, [])
        ranks = None
        if len(ranking.paper_ids):
            held_out = refit(frozenset(found))
            scores = ranking.matrix @ held_out.coefficients
            ranks = [
                1 + int(np.count_nonzero(scores > vectors[paper_id] @ held_out.coefficients)) for paper_id in found
            ]
        overlaps = [other for other, count in closer.get(facet.id, {}).items() if len(found) >= 2
                    and count * 2 >= len(found)]
        report.append({
            **entry,
            "members": len(claimed),
            "candidates": sum(paper_id in candidates for paper_id in claimed),
            "own_seed_rank": {"ranks": ranks, "median": float(np.median(ranks))} if ranks else None,
            "closer_to": closer.get(facet.id, {}),
            "top_titles": [titles.get(paper_id, "") for paper_id in claimed[:FACET_TOP_TITLES]],
            "attention": [*(["overlaps"] if overlaps else []), *(["no_members"] if not claimed else [])],
            **({"overlaps_with": overlaps} if overlaps else {}),
        })
    return report


def fit_preview_gate(
    paper_ids: Iterable[int], vectors: dict[int, np.ndarray], gate: GateSettings, *, exclude: Iterable[int] = (),
) -> _TopicModel:
    """Fit a gate for a topic that does not exist yet, with the given papers standing in for its seeds.

    Each paper with a vector is a positive of weight `gate.w_seed`. The background is sampled and weighted as
    `_train_topic` samples it: up to `gate.n_background` papers drawn with `Random(0)` from the other vectors
    (not the positives, not `exclude`), together weighing as much as the positives. Raises GateTrainingError
    when none of the papers has a vector.
    """
    positive_ids = sorted({paper_id for paper_id in paper_ids if paper_id in vectors})
    if not positive_ids:
        raise GateTrainingError("None of the papers has an embedding")
    positives = [_Example(paper_id, 1, gate.w_seed) for paper_id in positive_ids]
    excluded = set(positive_ids) | set(exclude)
    background_pool = [paper_id for paper_id in sorted(vectors) if paper_id not in excluded]
    background_ids = Random(0).sample(background_pool, min(gate.n_background, len(background_pool)))
    weight = gate.w_seed * len(positives) / len(background_ids) if background_ids else 0.0
    background = [_Example(paper_id, 0, weight) for paper_id in background_ids]
    topic = Topic(id="preview", name="preview", description="", seeds=(), quota=None, active=True, gate=gate)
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
    dimensions = settings.embedding.dimensions
    missing = set()
    for paper_id, paper in _seed_papers(topic_seeds).items():
        vector = db.get_embedding(paper_id, settings.embedding.space)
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
    model_name = settings.embedding.space
    dimensions = settings.embedding.dimensions
    papers = {paper.id: paper for paper in db.iter_papers()}
    vectors = db.embedding_vectors(model_name, dimensions)
    feedback = _feedback(db)
    screening = db.screening_agreement()
    seed_ids = profile_seed_ids(db, profile).union(_seed_papers(topic_seeds))
    pool = [
        paper.id for paper in papers.values()
        if paper.status == Status.EMBEDDED and paper.id in vectors and paper.id not in seed_ids
    ]
    background_pool = sorted(vectors)
    ranking = ranking_pool(vectors, seed_ids)
    models, membership, reports = {}, {}, {}
    for topic in trainable:
        models[topic.id], membership[topic.id], reports[topic.id] = _train_topic(
            topic, topic_seeds[topic.id], feedback, papers, vectors, background_pool,
            pool=pool, ranking=ranking, screening=screening.get(topic.id),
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
            "membership": {
                topic_id: {"coefficients": model.coefficients.tolist(), "intercept": model.intercept}
                for topic_id, model in membership.items()
            },
    }
    _write_artifact(models_dir / f"{version}.json", json.dumps(parameters))
    for topic_id, report in reports.items():
        _write_artifact(
            gate_dir / f"{topic_id}.yaml",
            yaml.safe_dump({**report, "model_version": version}, sort_keys=False, allow_unicode=True),
        )
    return GateModels(model_version=version, embedding_model=model_name, topics=models,
                      seed_ids=seed_ids, membership=membership)


def score_pool(
    db: Database, settings: Settings, models: GateModels | None, run_date: date
) -> list[PoolScore]:
    """Score the embedded pool with the trained topics."""
    if models is None:
        return []
    model_name = settings.embedding.space
    if models.embedding_model != model_name:
        raise ValueError("Gate models and settings must use the same embedding model")
    cutoff = run_date - timedelta(days=settings.arxiv_window_days)
    rows = db.candidate_vectors(
        model_name, settings.embedding.dimensions, feed_since=cutoff, feed_until=run_date,
        exclude=models.seed_ids,
    )
    if not rows:
        return []
    vectors = np.stack([vector for _, vector in rows])
    topic_scores = {
        topic_id: model.probabilities(vectors)
        for topic_id, model in models.topics.items()
    }
    scores = []
    for index, (paper_id, _) in enumerate(rows):
        per_topic = {topic_id: float(values[index]) for topic_id, values in topic_scores.items()}
        scores.append(PoolScore(
            paper_id=paper_id,
            gate_score=max(per_topic.values()),
            topic_scores=per_topic,
            gate_model_version=models.model_version,
        ))
    return scores


def load_models(gate_dir: Path) -> GateModels | None:
    """Load the newest trained models for the topics that still have a status report.

    Reads `gate_dir/models/<version>.json`, the parameters `train_gate` writes. `seed_ids` is not stored
    there and is left empty, so `score_pool` with these models does not exclude seeds. None when no
    model file exists or none of its topics has a report.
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
    membership = {
        topic_id: _TopicModel(np.array(model["coefficients"], dtype=float), float(model["intercept"]))
        for topic_id, model in parameters.get("membership", {}).items()
        if topic_id in topics
    }
    return GateModels(
        model_version=parameters["model_version"], embedding_model=parameters["embedding_model"], topics=topics,
        membership=membership,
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


def gate_status(gate_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return one summary row per topic with a published status report.

    Reports written before the deep, mismatch, seed and screening diagnostics existed load with None
    for those values and no attention flags.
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
        declared = [
            {key: facet.get(key) for key in ("id", "seeds", "members", "candidates", "attention")}
            | {"own_seed_median_rank": (facet.get("own_seed_rank") or {}).get("median")}
            for facet in report.get("facets", [])
        ]
        attention = _attention(median_rank, screened, mismatch_rate)
        if any("overlaps" in facet["attention"] for facet in declared):
            attention.append("facets_overlap")
        if any({"no_members", "no_seeds"} & set(facet["attention"]) for facet in declared):
            attention.append("facet_without_members")
        rows.append({
            "topic_id": report["topic_id"],
            "name": report["name"],
            "model_version": report["model_version"],
            "seeds_ok": report["positives"]["seeds"],
            "seeds_missing": sum(seed["status"] == "not_found" for seed in report["seeds"]),
            "positive_feedback": report["positives"]["feedback"],
            "deep_positives": report["positives"].get("deep"),
            "explicit_negatives": report["negatives"]["explicit"],
            "mismatch_negatives": report["negatives"].get("mismatch"),
            "background": report["negatives"]["background"],
            "explicit_auc": metrics["explicit_auc"],
            "seed_median_rank": median_rank,
            "seed_recall_at_50": seed_loo.get(f"recall_at_{SEED_RECALL_AT}"),
            "screened": screened,
            "mismatch_rate": mismatch_rate,
            "attention": attention,
            "pool_top10": metrics["pool_top10"],
            **({"facets": declared} if declared else {}),
        })
    return rows


def explore_auc(db: Database, *, passed_over: bool = False) -> dict[str, int | float | None]:
    """How well gate scores separate engaged Explore cards from disliked ones (and, with `passed_over`, from
    cards only marked read)."""
    observations = db.explore_gate_observations(passed_over=passed_over)
    labels = [liked for liked, _ in observations]
    auc = None
    if len(set(labels)) == 2:
        auc = float(roc_auc_score(labels, [gate_score for _, gate_score in observations]))
    return {"auc": auc, "positive": sum(labels), "negative": len(labels) - sum(labels)}
