"""Calculate quality calibration and operational diagnostics."""

import json
import math
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import mean
from typing import Any

import yaml
from scipy.stats import spearmanr

from paperglean.attributes.interest import interest_status
from paperglean.config import Settings
from paperglean.diversity import diversity_status
from paperglean.membership import membership_status, profile_seed_ids
from paperglean.paths import user_paths
from paperglean.profile import Profile
from paperglean.read import unread_counts
from paperglean.quality import Calibration, QualitySettings, compose, load_calibration, quality_settings
from paperglean.sources.ingest import feed_errors, ingest_list
from paperglean.store.db import Database

_DIMENSIONS = ("originality", "significance", "soundness", "presentation")


def _spearman(left: list, right: list) -> float | None:
    if len(set(left)) < 2 or len(set(right)) < 2:
        return None
    return float(spearmanr(left, right).statistic)


def quality_alignment(pairs: list[tuple[int, int]]) -> dict:
    if not pairs:
        return {"count": 0, "mean_difference": None, "within_one": None}
    differences = [predicted - actual for predicted, actual in pairs]
    return {"count": len(pairs), "mean_difference": mean(differences),
            "within_one": mean(abs(difference) <= 1 for difference in differences)}


def _agreement(pairs: list[tuple[int, int]]) -> dict:
    alignment = quality_alignment(pairs)
    bias = alignment.pop("mean_difference")
    llm, user = map(list, zip(*pairs)) if pairs else ([], [])
    return {**alignment, "spearman": _spearman(llm, user), "mean_bias": bias}


def _composed(output: dict, settings: QualitySettings, stored: float) -> float:
    """The screening's Quality as composed now; the stored value when the output cannot be composed."""
    try:
        return compose(output, settings).value
    except (KeyError, TypeError, ValueError):
        return stored


# Quality floors the threshold suggestion considers.
_FLOORS = tuple(1 + step / 2 for step in range(9))


def _threshold_effect(db: Database, settings: QualitySettings, calibration: Calibration, floor: float) -> dict:
    """How many past cards a floor on today's Quality would have published, dropped (`fewer`) and added (`more`)."""
    published = fewer = more = 0
    for row in db.screening_decisions():
        if row["card_no"] is None and row["reject_reason"] != "low_quality":
            continue
        try:
            value = calibration.apply(compose(json.loads(row["output_json"]), settings).value)
        except (KeyError, TypeError, ValueError):
            continue
        if row["card_no"] is not None:
            published += 1
            fewer += value < floor
        elif value >= floor:
            more += 1
    return {"published": published, "fewer": fewer, "more": more}


def quality_review(db: Database, settings: Settings, profile: Profile) -> dict:
    rows = db.quality_rated_cards()
    quality = quality_settings(settings)
    calibration = load_calibration(db)
    calibrated: list[tuple[float, int]] = []
    pairs, disagreements, new_topics, broad_topics = [], [], [], []
    # Grouped by the stored profile and classification strings, so screenings from any rubric or profile, current
    # or not, keep counting.
    classifications, profiles = defaultdict(list), defaultdict(list)
    paths, reviews = defaultdict(list), defaultdict(list)
    cutoff = settings.llm.training_cutoff
    model = settings.llm.model
    active_topics = {topic.id for topic in profile.active_topics}
    clusters = db.paper_cluster_names()
    for row in rows:
        output = json.loads(row["output_json"])
        composed = _composed(output, quality, row["quality"])
        pair = composed, row["user_quality"]
        pairs.append(pair)
        calibrated.append((calibration.apply(composed), row["user_quality"]))
        classification = output["classification"]
        classifications[classification].append(pair)
        profiles[output["profile"]].append(pair)
        paths[row["path"]].append(pair)
        record = {
            "ref": f"{row['run_date']}/{row['card_no']}", "paper_id": row["paper_id"],
            "title": row["title"], "url": row["url"], "note": row["note"],
        }
        difference = pair[0] - pair[1]
        if abs(difference) >= 2:
            screened = output["quality"]
            disagreements.append({
                **record, "profile": output["profile"], "classification": classification, "path": row["path"],
                "llm_quality": pair[0], "user_quality": pair[1], "difference": difference,
                "dimensions": {name: screened[name] for name in _DIMENSIONS if name in screened},
                "reason": screened["reason"],
            })
        if row["interest"] in (4, 5) and row["topic_id"] not in active_topics:
            new_topics.append({
                **record, "interest": row["interest"], "suggested_topic": row["suggested_topic"],
                "cluster": clusters.get(row["paper_id"]),
            })
        if row["interest"] in (1, 2) and row["topic_id"] in active_topics:
            broad_topics.append({**record, "interest": row["interest"], "topic_id": row["topic_id"]})
        if (cutoff and row["bucket"] == "conference" and row["rating_mean"] is not None
                and row["llm_model"] == model and row["paper_date"] > cutoff.isoformat()):
            reviews[f"{row['venue']} {row['venue_year']}"].append((pair[0], row["rating_mean"]))

    positives = [value for value, user in calibrated if user >= 4]
    negatives = [value for value, user in calibrated if user <= 2]
    accuracy = {}
    if positives and negatives:
        accuracy = {
            threshold: mean((mean(score >= threshold for score in positives),
                             mean(score < threshold for score in negatives)))
            for threshold in _FLOORS
        }
    suggestion = max(accuracy, key=lambda threshold: (accuracy[threshold], -abs(threshold - profile.tau_q)), default=None)
    simulated = None
    if suggestion is not None:
        simulated = _threshold_effect(db, quality, calibration, suggestion)
        simulated["net_change"] = simulated["more"] - simulated["fewer"]
    deep = [
        (_composed(json.loads(row["output_json"]), quality, 3.0), row["deep_score"])
        for row in db.quality_scored_papers() if row["deep_score"] is not None
    ]
    return {
        "calibration": {
            **calibration.to_json(),
            "fitted_at": (db.quality_calibration() or (None,))[0],
            "agreement_after": _agreement(calibrated),
        },
        "agreement": {
            "overall": _agreement(pairs),
            "deep_read_scores": _agreement(deep),
            "by_profile": {key: _agreement(group) for key, group in sorted(profiles.items())},
            "by_classification": {key: _agreement(group) for key, group in sorted(classifications.items())},
            "by_path": {key: _agreement(group) for key, group in sorted(paths.items())},
        },
        "tau_q": {"current": profile.tau_q, "suggested": suggestion, "positive_count": len(positives),
                  "negative_count": len(negatives), "balanced_accuracy": accuracy, "past_cards": simulated},
        "quality_disagreements": disagreements,
        "new_topic_candidates": new_topics,
        "overbroad_topic_candidates": broad_topics,
        "review_agreement": {
            "training_cutoff": cutoff.isoformat() if cutoff else None,
            "by_venue_year": {
                venue: {"count": len(group), "spearman": _spearman(*map(list, zip(*group)))}
                for venue, group in sorted(reviews.items())
            },
        },
    }


def _queue_fill(item: dict) -> dict:
    """A slot's cards against its quota; adjacent cards are listed but do not fill it.

    Runs stored before `adjacent` was recorded lack the key, so their slots show no adjacent count.
    """
    fill = {"cards": item["cards"], "quota": item["quota"]}
    if "adjacent" in item:
        fill["adjacent"] = item["adjacent"]
    fill["filled"] = item["cards"] - item.get("adjacent", 0) >= item["quota"]
    return fill


def status_report(
    db: Database, today: date, gate_dir: Path | None = None, *,
    profile: Profile | None = None, interest_path: Path | None = None, settings: Settings | None = None,
) -> dict:
    """Recent runs, the pool, queues and usage, and the Interest model's report (None before its first training).

    With `settings` and `profile` it also counts the unread Members (`reading`, and `unread` per topic).
    """
    gate_dir = user_paths().gate_dir if gate_dir is None else gate_dir
    interest_path = user_paths().interest_model if interest_path is None else interest_path
    cutoff = (today - timedelta(days=6)).isoformat()
    recent = []
    daily_queues = {}
    tokens = {"calls": 0, "tokens_in": 0, "tokens_cached": 0, "tokens_out": 0}
    last_topics = None
    for row in db.daily_runs():
        data = json.loads(row["stats_json"] or "{}")
        if last_topics is None and isinstance(data.get("topics"), dict):
            last_topics = data["topics"]
        run = {key: row[key] for key in ("id", "job", "status", "started_at", "finished_at", "error")}
        if errors := feed_errors(data):
            run["feed_errors"] = errors
            if "arxiv" in errors:
                run["arxiv_error"] = errors["arxiv"]
        day = data.get("run_date", row["started_at"][:10])
        run.update(run_date=day, elapsed_s=None)
        if row["finished_at"]:
            run["elapsed_s"] = round(
                (datetime.fromisoformat(row["finished_at"]) - datetime.fromisoformat(row["started_at"])).total_seconds(),
                3,
            )
        if len(recent) < 7:
            recent.append(run)
        if not cutoff <= day <= today.isoformat():
            continue
        if row["job"] == "daily" and row["status"] == "succeeded":
            daily_queues.setdefault(day, {
                queue: _queue_fill(item) for queue, item in data.get("queues", {}).items()
            })
        for key in tokens:
            tokens[key] += data.get("llm", {}).get(key, 0)

    missing_seeds = {}
    for path in sorted(gate_dir.glob("*.yaml")):
        report = yaml.safe_load(path.read_text(encoding="utf-8"))
        missing = [entry["ref"] for entry in report["seeds"] if entry["status"] == "not_found"]
        if missing:
            missing_seeds[report["topic_id"]] = missing
    capped = db.count_capped_screenings(cutoff, today.isoformat())
    seeds = profile_seed_ids(db, profile) if profile is not None else frozenset()
    reserved = db.reserve_paper_ids()
    unread = (
        unread_counts(db, settings, profile, gate_dir, today) if settings is not None and profile is not None else None
    )
    pool = Counter(
        bucket for paper_id, bucket in db.embedded_paper_buckets() if paper_id not in seeds and paper_id not in reserved
    )
    return {
        "paths": profile.paths if profile is not None else None,
        "recent_runs": recent,
        "pool": dict(pool),
        "ingested_sources": ingest_list(db),
        "statuses": db.paper_status_counts(),
        "rejected_and_failed": db.rejected_and_failed_counts(),
        "queues_last_7_days": daily_queues, "llm_last_7_days": tokens,
        "major_concerns_caps_last_7_days": capped, "missing_seeds": missing_seeds,
        "diversity_labels": diversity_status(db, profile) if profile is not None else None,
        "topics": _topic_status(db, gate_dir, profile, last_topics or {}, unread),
        "reading": _reading_status(settings, unread),
        "interest": interest_status(interest_path),
    }


def _reading_status(settings: Settings | None, unread: dict[str, int] | None) -> dict[str, Any] | None:
    """How far the topics are from fully read: their unread Members and the runs it takes to read them all at
    `read.max_per_run`, which all topics share. None when the Members cannot be counted (`unread_counts`)."""
    if settings is None or unread is None:
        return None
    per_run = settings.read.max_per_run
    total = sum(unread.values())
    if not total:
        return {"max_per_run": per_run, "unread": 0, "runs_to_read_all": 0, "note": "No Member is waiting to be read."}
    if not per_run:
        return {"max_per_run": 0, "unread": total, "runs_to_read_all": None,
                "note": "read.max_per_run is 0, so no Member is read."}
    return {
        "max_per_run": per_run, "unread": total, "runs_to_read_all": math.ceil(total / per_run),
        "note": "Runs to read every unread Member at read.max_per_run, assuming no new Members arrive.",
    }


def _topic_status(
    db: Database, gate_dir: Path, profile: Profile | None, last: dict[str, Any], unread: dict[str, int] | None,
) -> dict[str, dict[str, Any]]:
    """Each topic's Interest path: its Members (when its Membership Model was trained), how many of them are still
    unread (None when they cannot be counted, `unread_counts`), its Reserve now, and what the latest run that recorded
    topics read and selected, with the slots it left empty and why."""
    members = {row["topic_id"]: row["members"] for row in membership_status(gate_dir)}
    reserve = db.reserve_sizes()
    topic_ids = [topic.id for topic in profile.active_topics] if profile is not None else sorted(
        set(members) | set(reserve) | set(last),
    )
    return {
        topic_id: {
            "members": members.get(topic_id), "unread": (unread or {}).get(topic_id),
            "reserve": reserve.get(topic_id, 0),
            "last_run": {key: last[topic_id].get(key) for key in ("read", "cards", "empty")}
            if topic_id in last else None,
        }
        for topic_id in topic_ids
    }
