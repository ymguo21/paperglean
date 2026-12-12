"""Propose topics from the cards you engaged with outside your topics.

A candidate is a published card you rated Interest 4–5, or marked for deep reading without an Interest
rating, that screening placed outside every active topic. `find_themes` groups the candidates by embedding
similarity, asks the LLM once to name the themes they share, and grounds each theme in the pool: how tight
its members are, what a gate trained on them would bring (`preview`), and which active topics' gates
already reach it (`near_topics`). The drafts are cached in `UserPaths.topic_themes`, so an unchanged
situation costs no call and the card page can show them without one.
"""

import hashlib
import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from paperglean.config import ConfigError, Settings
from paperglean.membership import MembershipTrainingError, fit_preview_gate, membership_status, load_models, profile_seed_ids
from paperglean.models import Bucket, Paper
from paperglean.paths import RESOURCES
from paperglean.profile import OUTPUT_LANGUAGES, Profile
from paperglean.store.db import Database

logger = logging.getLogger(__name__)

# The LLM reads at most this many candidates, the most recent ones.
CANDIDATE_LIMIT = 60
# Random pool papers sampled to calibrate cosine similarity in the current embedding space.
CALIBRATION_SAMPLE = 2000
# Pre-groups merge while their average pairwise cosine is above this percentile of random pool pairs.
GROUP_PERCENTILE = 95
SEED_CANDIDATES = 8
# A pool paper "matches" a theme when its preview gate scores at least this.
PREVIEW_SCORE = 0.5
# A preview from this many papers or fewer is rough.
ROUGH_PREVIEW = 3
# An active topic is near a theme when its gate gives the theme's members this mean probability or more.
NEAR_TOPIC_PROBABILITY = 0.2
RELATIONS = ("new", "part_of_topic", "broaden_topic")
CACHE_VERSION = 1
_LIMITS = {"name": 100, "description": 800, "reason": 800}
_INSTRUCTIONS = (RESOURCES / "topic_themes.md").read_text(encoding="utf-8")
_THEME_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["themes"],
    "properties": {
        "themes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "description", "members", "relation", "related_topic_id", "reason"],
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "members": {"type": "array", "items": {"type": "string"}},
                    "relation": {"type": "string", "enum": list(RELATIONS)},
                    "related_topic_id": {"type": ["string", "null"]},
                    "reason": {"type": "string"},
                },
            },
        },
    },
}


def theme_instructions(profile: Profile) -> str:
    return _INSTRUCTIONS.replace("{language}", OUTPUT_LANGUAGES[profile.output_language])


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def _flat(value: Any) -> str:
    return " ".join(str(value or "").split())


# Candidates


def candidates(db: Database, profile: Profile, limit: int = CANDIDATE_LIMIT) -> list[dict[str, Any]]:
    """The most recent engaged cards screening placed outside the active topics, newest first."""
    rows = db.engaged_outside_topics(tuple(topic.id for topic in profile.active_topics), limit)
    found = []
    for row in rows:
        try:
            output = json.loads(row["output_json"])
        except (TypeError, ValueError):
            output = {}
        summary = output.get("summary") if isinstance(output, dict) else None
        gist = summary.get("gist") if isinstance(summary, dict) else None
        found.append({
            "paper_id": row["paper_id"], "ref": f"{row['run_date']}/{row['card_no']}", "title": row["title"],
            "url": row["url"], "path": row["path"], "interest": row["interest"], "deep_marked": row["deep_marked"],
            "suggested_topic": row["suggested_topic"], "gist": gist if isinstance(gist, str) else "",
            "queue_topic": row["queue_topic"],
        })
    return found


def card_view(card: dict[str, Any]) -> dict[str, Any]:
    return {key: card[key] for key in (
        "ref", "title", "url", "interest", "deep_marked", "path", "suggested_topic", "gist", "queue_topic",
    )}


# Embedding calibration and pre-groups


@dataclass(frozen=True)
class Calibration:
    """Cosine similarity between random pool papers in one embedding space."""

    space: str
    dim: int
    quantiles: tuple[float, ...]  # the 0th to 100th percentile of random-pair cosine
    sample: int

    @property
    def threshold(self) -> float:
        return self.quantiles[GROUP_PERCENTILE]

    def percentile(self, cosine: float) -> float:
        """Where a cosine sits among random pairs, as a percentile from 0 to 100."""
        return round(float(np.interp(cosine, self.quantiles, np.arange(len(self.quantiles)))), 1)

    def to_json(self) -> dict[str, Any]:
        return {"space": self.space, "dim": self.dim, "quantiles": list(self.quantiles), "sample": self.sample}

    @classmethod
    def from_json(cls, raw: Any) -> "Calibration | None":
        try:
            quantiles = tuple(float(value) for value in raw["quantiles"])
            if len(quantiles) != 101:
                return None
            return cls(space=str(raw["space"]), dim=int(raw["dim"]), quantiles=quantiles, sample=int(raw["sample"]))
        except (KeyError, TypeError, ValueError):
            return None


def calibrate(vectors: np.ndarray, space: str, dim: int) -> Calibration | None:
    """Sample up to `CALIBRATION_SAMPLE` normalized pool vectors with a fixed seed and measure their pairs."""
    if len(vectors) < 3:
        return None
    if len(vectors) > CALIBRATION_SAMPLE:
        vectors = vectors[np.sort(np.random.default_rng(0).choice(len(vectors), CALIBRATION_SAMPLE, replace=False))]
    similarity = vectors @ vectors.T
    pairs = similarity[np.triu_indices(len(vectors), 1)]
    quantiles = np.percentile(pairs, np.arange(101))
    return Calibration(space=space, dim=dim, quantiles=tuple(round(float(value), 4) for value in quantiles),
                       sample=len(vectors))


def pre_groups(ids: Sequence[int], vectors: dict[int, np.ndarray], threshold: float) -> list[list[int]]:
    """Average-link groups of two or more papers whose mean pairwise cosine stays above `threshold`.

    `ids` gives the order (newest first); papers without a vector are left out. Largest groups come first.
    """
    present = [paper_id for paper_id in ids if paper_id in vectors]
    if len(present) < 2:
        return []
    matrix = _normalize(np.stack([vectors[paper_id] for paper_id in present]))
    labels = AgglomerativeClustering(
        n_clusters=None, metric="cosine", linkage="average", distance_threshold=max(1 - threshold, 1e-9),
    ).fit_predict(matrix)
    groups: dict[int, list[int]] = {}
    for paper_id, label in zip(present, labels.tolist(), strict=True):
        groups.setdefault(label, []).append(paper_id)
    return sorted((group for group in groups.values() if len(group) >= 2), key=lambda group: -len(group))


# The cache


def situation_key(cards: Sequence[dict[str, Any]], profile: Profile) -> str:
    """What the drafts depend on besides the model: the candidate set and the active topics' scopes."""
    situation = {
        "cards": sorted(card["paper_id"] for card in cards),
        "topics": sorted([topic.id, topic.description] for topic in profile.active_topics),
    }
    return hashlib.sha256(json.dumps(situation, sort_keys=True).encode()).hexdigest()


def drafts_key(situation: str, model: str | None) -> str:
    material = json.dumps([CACHE_VERSION, situation, model, _INSTRUCTIONS])
    return hashlib.sha256(material.encode()).hexdigest()


def read_cache(path: Path) -> dict[str, Any]:
    try:
        cache = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return cache if isinstance(cache, dict) and cache.get("version") == CACHE_VERSION else {}


def write_cache(path: Path, cache: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            json.dump({**cache, "version": CACHE_VERSION}, tmp, ensure_ascii=False, indent=1)
            tmp.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


# Theme drafts


def theme_input(profile: Profile, cards: Sequence[dict[str, Any]], groups: Iterable[Sequence[str]]) -> str:
    lines = ["Active topics (id | name | description):"]
    lines += [f"- {topic.id} | {_flat(topic.name)} | {_flat(topic.description)}" for topic in profile.active_topics]
    if not profile.active_topics:
        lines.append("- (none)")
    lines += ["", "Papers (ref | title | gist | topic screening suggested):"]
    lines += [
        f"- {card['ref']} | {_flat(card['title'])} | {_flat(card['gist'])} | {_flat(card['suggested_topic'])}"
        for card in cards
    ]
    lines += ["", "Embedding groups (refs; a hint only):"]
    group_lines = [f"- {', '.join(group)}" for group in groups]
    lines += group_lines or ["- (none)"]
    return "\n".join(lines)


def _clean(value: Any, field: str) -> str:
    return _flat(value)[:_LIMITS[field]] if isinstance(value, str) else ""


def validate_themes(output: Any, refs: Iterable[str], topic_ids: Iterable[str]) -> list[dict[str, Any]]:
    """Keep themes with a name, a description and at least two known, unused member refs.

    A member already used by an earlier theme is dropped from later ones. A `part_of_topic` or
    `broaden_topic` relation whose `related_topic_id` is not an active topic becomes `new`.
    """
    known, topics = set(refs), set(topic_ids)
    used: set[str] = set()
    themes = []
    for item in output["themes"]:
        if not isinstance(item, dict):
            continue
        name, description = _clean(item.get("name"), "name"), _clean(item.get("description"), "description")
        members: list[str] = []
        for ref in item.get("members") or []:
            ref = _flat(ref)
            if ref in known and ref not in used and ref not in members:
                members.append(ref)
        if not name or not description or len(members) < 2:
            continue
        relation, related = item.get("relation"), item.get("related_topic_id")
        if relation not in RELATIONS or relation == "new" or related not in topics:
            relation, related = "new", None
        used.update(members)
        themes.append({
            "name": name, "description": description, "members": members, "relation": relation,
            "related_topic_id": related, "reason": _clean(item.get("reason"), "reason"),
        })
    return themes


def _usage() -> dict[str, int]:
    return {"themes": 0, "failed": 0, "calls": 0, "tokens_in": 0, "tokens_cached": 0, "tokens_out": 0}


def _add_usage(usage: dict[str, int], used) -> None:
    usage["tokens_in"] += used.input_tokens
    usage["tokens_cached"] += used.cached_tokens
    usage["tokens_out"] += used.output_tokens


def draft_themes(
    settings: Settings, profile: Profile, cards: Sequence[dict[str, Any]], groups: Iterable[Sequence[str]],
) -> tuple[list[dict[str, Any]] | None, dict[str, int]]:
    """Ask the screening model, in one call, for the themes the cards share. None when the call fails."""
    usage = _usage()
    from paperglean.llm import LLMError, LLMRequest, open_llm

    try:
        settings.require_llm_model()
        session = open_llm(settings)
    except (ConfigError, LLMError) as exc:
        logger.warning("Skipped topic themes: %s", exc)
        usage["failed"] = 1
        return None, usage
    with session:
        usage["calls"] += 1
        try:
            result = session.complete(LLMRequest(
                name="topic_themes", instructions=theme_instructions(profile),
                input=theme_input(profile, cards, groups), schema=_THEME_SCHEMA, effort="medium",
            ))
        except LLMError as exc:
            _add_usage(usage, exc.usage)
            logger.warning("Could not draft topic themes: %s", exc)
            usage["failed"] = 1
            return None, usage
    _add_usage(usage, result.usage)
    try:
        themes = validate_themes(
            result.output, (card["ref"] for card in cards), (topic.id for topic in profile.active_topics),
        )
    except (KeyError, TypeError) as exc:
        logger.warning("Could not read topic themes: %s", type(exc).__name__)
        usage["failed"] = 1
        return None, usage
    usage["themes"] = len(themes)
    return themes, usage


# Grounding


@dataclass
class _Pool:
    """Every paper with a vector in the current space, normalized, and what grounding needs about them."""

    ids: np.ndarray
    vectors: np.ndarray
    by_id: dict[int, np.ndarray]

    @classmethod
    def load(cls, db: Database, settings: Settings) -> "_Pool":
        vectors = db.embedding_vectors(settings.embedding.space, settings.embedding.dimensions)
        ids = np.fromiter(vectors, dtype=np.int64, count=len(vectors))
        matrix = (
            _normalize(np.stack(list(vectors.values()))) if vectors
            else np.empty((0, settings.embedding.dimensions), dtype=np.float32)
        )
        return cls(ids=ids, vectors=matrix, by_id=dict(zip(ids.tolist(), matrix, strict=True)))


class _Grounding:
    def __init__(
        self, db: Database, settings: Settings, profile: Profile, pool: _Pool, calibration: Calibration | None,
        *, today: date, gate_dir: Path, exclude: Iterable[int],
    ):
        self.db, self.settings, self.profile, self.pool, self.calibration = db, settings, profile, pool, calibration
        self.today, self.gate_dir, self.exclude = today, gate_dir, set(exclude)
        self._papers: dict[int, Paper] | None = None
        self._context: dict[str, Any] | None = None

    def _setup(self) -> dict[str, Any]:
        if self._context is None:
            self._papers = {paper.id: paper for paper in self.db.iter_papers()}
            since = self.today - timedelta(days=self.settings.arxiv_window_days)
            seeds = profile_seed_ids(self.db, self.profile)
            ids = self.pool.ids.tolist()
            recent = np.array([
                (paper := self._papers.get(paper_id)) is not None and paper.bucket == Bucket.FEED
                and since <= paper.paper_date <= self.today
                for paper_id in ids
            ], dtype=bool)
            screened = self.db.screened_paper_ids()
            models = load_models(self.gate_dir)
            if models is not None and models.embedding_model != self.settings.embedding.space:
                models = None
            self._context = {
                "seeds": np.array([paper_id in seeds for paper_id in ids], dtype=bool),
                "recent": recent,
                "unscreened": np.array([paper_id not in screened for paper_id in ids], dtype=bool),
                "models": models,
            }
        return self._context

    def ground(self, paper_ids: Sequence[int]) -> dict[str, Any]:
        present = [paper_id for paper_id in paper_ids if paper_id in self.pool.by_id]
        return {
            "cohesion": self._cohesion(present),
            "preview": self._preview(present),
            "near_topics": self._near_topics(present),
        }

    def _cohesion(self, present: list[int]) -> dict[str, Any] | None:
        if len(present) < 2:
            return None
        matrix = np.stack([self.pool.by_id[paper_id] for paper_id in present])
        similarity = matrix @ matrix.T
        mean = float((similarity.sum() - np.trace(similarity)) / (len(present) * (len(present) - 1)))
        return {
            "mean_cosine": round(mean, 3),
            "percentile": self.calibration.percentile(mean) if self.calibration is not None else None,
        }

    def _preview(self, present: list[int]) -> dict[str, Any] | None:
        if not present:
            return None
        context = self._setup()
        try:
            model = fit_preview_gate(present, self.pool.by_id, self.settings.gate, exclude=self.exclude)
        except MembershipTrainingError:
            return None
        scores = model.probabilities(self.pool.vectors)
        members = np.isin(self.pool.ids, present)
        eligible = ~members & ~context["seeds"]
        matches = eligible & (scores >= PREVIEW_SCORE)
        order = np.argsort(-np.where(eligible & context["unscreened"], scores, -1.0), kind="stable")
        seed_candidates = []
        for index in order[:SEED_CANDIDATES]:
            if not (eligible[index] and context["unscreened"][index]):
                break
            paper = self._papers.get(int(self.pool.ids[index]))
            if paper is not None:
                seed_candidates.append(_seed_candidate(paper, float(scores[index])))
        rough = len(present) <= ROUGH_PREVIEW
        return {
            "papers": len(present),
            "rough": rough,
            "note": (
                f"Rough: a gate trained on only {len(present)} papers; the figures firm up as the theme gains cards."
                if rough else f"A gate trained on {len(present)} papers."
            ),
            "pool_matches": int(matches.sum()),
            "recent_feed_matches": int((matches & context["recent"]).sum()),
            "window_days": self.settings.arxiv_window_days,
            "seed_candidates": seed_candidates,
        }

    def _near_topics(self, present: list[int]) -> list[dict[str, Any]]:
        models = self._setup()["models"]
        if models is None or not present:
            return []
        matrix = np.stack([self.pool.by_id[paper_id] for paper_id in present])
        near = []
        for topic in self.profile.active_topics:
            model = models.topics.get(topic.id)
            if model is None or model.coefficients.shape[0] != matrix.shape[1]:
                continue
            probability = float(model.probabilities(matrix).mean())
            if probability >= NEAR_TOPIC_PROBABILITY:
                near.append({"topic_id": topic.id, "topic": topic.name, "probability": round(probability, 3)})
        return sorted(near, key=lambda entry: -entry["probability"])


def seed_ref(paper: Paper) -> str:
    if paper.arxiv_id:
        return f"arxiv:{paper.arxiv_id}"
    return f"doi:{paper.doi}" if paper.doi else f"title: {paper.title}"


def _seed_candidate(paper: Paper, score: float) -> dict[str, Any]:
    return {
        "title": paper.title, "url": paper.url, "venue": paper.venue or "arXiv",
        "year": paper.venue_year or paper.paper_date.year, "seed_ref": seed_ref(paper), "score": round(score, 3),
    }


# The report


def topic_health(profile: Profile, gate_dir: Path) -> list[dict[str, Any]]:
    """Active topics whose trained gate report flags something worth revisiting."""
    names = {topic.id: topic.name for topic in profile.active_topics}
    return [
        {
            "topic_id": row["topic_id"], "topic": names[row["topic_id"]], "attention": row["attention"],
            "seed_median_rank": row["seed_median_rank"], "mismatch_rate": row["mismatch_rate"],
        }
        for row in membership_status(gate_dir)
        if row["topic_id"] in names and row["attention"]
    ]


def find_themes(
    db: Database, settings: Settings, profile: Profile, *, today: date, gate_dir: Path, cache_path: Path,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Draft and ground topic themes from the candidates.

    Returns `emerging` (themes, most members first; embedding pre-groups when no draft is available),
    `other_liked` (candidates in no theme) and `drafts` (where the themes came from and the LLM usage).
    """
    cards = candidates(db, profile)
    by_ref = {card["ref"]: card for card in cards}
    by_id = {card["paper_id"]: card for card in cards}
    pool = _Pool.load(db, settings)
    calibration = calibrate(pool.vectors, settings.embedding.space, settings.embedding.dimensions)
    groups = (
        pre_groups([card["paper_id"] for card in cards], pool.by_id, calibration.threshold)
        if calibration is not None else []
    )
    ref_groups = [[by_id[paper_id]["ref"] for paper_id in group] for group in groups]

    cache = read_cache(cache_path)
    situation = situation_key(cards, profile)
    key = drafts_key(situation, settings.llm.model)
    cached = cache.get("drafts") if isinstance(cache.get("drafts"), dict) else None
    usage = _usage()
    themes: list[dict[str, Any]] | None = None
    source = None
    if cached is not None and (cached.get("key") == key or (not use_llm and cached.get("situation") == situation)):
        themes, source = cached.get("themes"), "cache"
        usage["themes"] = len(themes or [])
    elif use_llm and len(cards) >= 2:
        themes, usage = draft_themes(settings, profile, cards, ref_groups)
        if themes is not None:
            source = "llm"
            cache["drafts"] = {
                "key": key, "situation": situation, "model": settings.llm.model, "drafted_on": today.isoformat(),
                "themes": themes,
            }
    if themes is None and groups:
        source = "embedding"
        themes = [
            {"name": None, "description": None, "members": refs, "relation": None, "related_topic_id": None,
             "reason": None}
            for refs in ref_groups
        ]
    themes = themes or []
    if calibration is not None:
        cache["embedding"] = calibration.to_json()
    if cards or cache_path.exists():
        write_cache(cache_path, cache)

    names = {topic.id: topic.name for topic in profile.active_topics}
    grounding = _Grounding(
        db, settings, profile, pool, calibration, today=today, gate_dir=gate_dir, exclude=set(by_id),
    )
    emerging, grouped = [], set()
    for _, theme in sorted(enumerate(themes), key=lambda item: (-len(item[1]["members"]), item[0])):
        members = [by_ref[ref] for ref in theme["members"] if ref in by_ref]
        if len(members) < 2:
            continue
        grouped.update(card["ref"] for card in members)
        emerging.append({
            "name": theme["name"], "description": theme["description"], "relation": theme["relation"],
            "related_topic_id": theme["related_topic_id"],
            "related_topic": names.get(theme["related_topic_id"]) if theme["related_topic_id"] else None,
            "reason": theme["reason"], "source": "embedding" if theme["name"] is None else "llm",
            "cards": [card_view(card) for card in members],
            **grounding.ground([card["paper_id"] for card in members]),
        })
    return {
        "emerging": emerging,
        "other_liked": [card_view(card) for card in cards if card["ref"] not in grouped],
        "drafts": {"source": source, "candidates": len(cards), **usage},
    }


def themes_summary(db: Database, profile: Profile, cache_path: Path) -> dict[str, Any]:
    """The cached themes for the current candidates, or embedding pre-groups; never calls the LLM.

    Reads only the candidates' own vectors, in the space and with the calibration the last `discover` stored.
    """
    cards = candidates(db, profile)
    by_ref = {card["ref"]: card for card in cards}
    cache = read_cache(cache_path)
    drafts = cache.get("drafts") if isinstance(cache.get("drafts"), dict) else None
    names = {topic.id: topic.name for topic in profile.topics}
    entries = []
    if drafts is not None and drafts.get("situation") == situation_key(cards, profile):
        source = "llm"
        for theme in drafts.get("themes") or []:
            members = [by_ref[ref] for ref in theme["members"] if ref in by_ref]
            if len(members) < 2:
                continue
            entries.append({
                "name": theme["name"], "relation": theme["relation"],
                "related_topic": names.get(theme["related_topic_id"]) if theme["related_topic_id"] else None,
                "reason": theme["reason"], "cards": [{"ref": card["ref"], "title": card["title"]} for card in members],
            })
    else:
        source = "embedding"
        calibration = Calibration.from_json(cache.get("embedding"))
        if calibration is not None:
            ids = [card["paper_id"] for card in cards]
            vectors = db.embedding_vectors_for(ids, calibration.space, calibration.dim)
            by_id = {card["paper_id"]: card for card in cards}
            for group in pre_groups(ids, vectors, calibration.threshold):
                entries.append({
                    "name": None, "relation": None, "related_topic": None, "reason": None,
                    "cards": [{"ref": by_id[paper_id]["ref"], "title": by_id[paper_id]["title"]} for paper_id in group],
                })
    entries.sort(key=lambda entry: -len(entry["cards"]))
    grouped = {card["ref"] for entry in entries for card in entry["cards"]}
    return {"source": source, "themes": entries, "other": sum(card["ref"] not in grouped for card in cards)}
