"""Calculate quality calibration and operational diagnostics."""

import json
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import mean
from typing import Any

import yaml
from scipy.stats import spearmanr

from paperglean.attributes.interest import interest_status, topic_gate
from paperglean.config import Settings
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
        # The topic the Card is shown under: the one it was moved to when that topic was first activated, else its
        # Screening's.
        shown = row["relabeled_topic"] or row["topic_id"]
        if row["interest"] in (4, 5) and shown not in active_topics:
            new_topics.append({
                **record, "interest": row["interest"], "suggested_topic": row["suggested_topic"],
                "cluster": clusters.get(row["paper_id"]),
            })
        if row["interest"] in (1, 2) and shown in active_topics:
            broad_topics.append({**record, "interest": row["interest"], "topic_id": shown})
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
    """Recent runs, the pool, queues and usage, and the latest Interest validation report.

    With `settings` and `profile` it also counts each topic's unread Members and covering cards (`topics`) and says
    whether each path ranks its tiers by Interest (`interest_tiers`).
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
    unread = (
        unread_counts(db, settings, profile, gate_dir, today) if settings is not None and profile is not None else None
    )
    pool = Counter(
        bucket for paper_id, bucket in db.embedded_paper_buckets() if paper_id not in seeds
    )
    interest = interest_status(interest_path)
    return {
        "paths": profile.paths if profile is not None else None,
        "recent_runs": recent,
        "pool": dict(pool),
        "ingested_sources": ingest_list(db),
        "statuses": db.paper_status_counts(),
        "rejected_and_failed": db.rejected_and_failed_counts(),
        "queues_last_7_days": daily_queues, "llm_last_7_days": tokens,
        "major_concerns_caps_last_7_days": capped, "missing_seeds": missing_seeds,
        "topics": _topic_status(db, gate_dir, profile, last_topics or {}, unread, settings, today),
        "interest_tiers": tier_status(settings, interest),
        "interest": interest,
    }


def tier_status(settings: Settings | None, report: dict[str, Any] | None) -> dict[str, Any] | None:
    """The last validation at the current thresholds: each Topic's own (`topics`), and Explore's as a whole.

    `enabled` is whether any Topic's Slots draw Interest tiers; `within_topic_auc` is the pooled figure for the whole
    Interest path, for reference only.
    """
    if settings is None:
        return None
    gate = settings.select.min_interest_auc
    auc = report.get("cv_auc_within_topic") if report else None
    explore_auc = report.get("explore_cv_auc") if report else None
    explore_enabled = settings.interest.enabled and report is not None and report["explore_state"] == "ready"
    topics = {}
    for topic_id, entry in ((report or {}).get("by_topic") or {}).items():
        reason = topic_gate(entry["examples"], entry["cv_auc"], settings.interest, gate)
        topics[topic_id] = {
            "ranked": reason is None, "cv_auc": entry["cv_auc"], "examples": entry["examples"], "reason": reason,
        }
    ranked = [topic_id for topic_id, entry in topics.items() if entry["ranked"]]
    if not settings.interest.enabled:
        note = "Interest ranking is disabled. Interest Slots are untiered and Explore Slots rank by their priors."
    elif report is None:
        note = "Interest validation will run with the next daily round."
    elif not topics:
        note = "Each Topic's own Interest validation will run with the next daily round; until then no tiers."
    elif ranked:
        note = (f"Interest tiers are on for {', '.join(ranked)}: picks there draw an Interest tier. "
                "Other Topics use untiered picks; `topics` says why.")
    else:
        note = "No Topic has passed its own Interest validation yet, so Interest Slots are untiered; `topics` says why."
    return {
        "enabled": bool(ranked), "topics": topics,
        "within_topic_auc": auc, "min_interest_auc": gate, "note": note,
        "explore_enabled": explore_enabled and explore_auc is not None and explore_auc >= gate,
        "explore_auc": explore_auc,
    }


def _topic_status(
    db: Database, gate_dir: Path, profile: Profile | None, last: dict[str, Any], unread: dict[str, int] | None,
    settings: Settings | None, today: date,
) -> dict[str, dict[str, Any]]:
    """Each topic's Interest path: its Members (when its Membership Model was trained), how many of them are still
    unread (None when they cannot be counted, `unread_counts`), its covering cards now (the cards of the last
    `select.window_days` days; None without settings), and what the latest run that recorded topics screened and
    published, with the slots it left short and why."""
    members = {row["topic_id"]: row["members"] for row in membership_status(gate_dir)}
    topic_ids = [topic.id for topic in profile.active_topics] if profile is not None else sorted(
        set(members) | set(last),
    )
    after = None
    if settings is not None and settings.select.window_days:
        after = today - timedelta(days=settings.select.window_days)
    covered = len(db.covering_cards(after=after, until=today)) if settings is not None else None
    return {
        topic_id: {
            "members": members.get(topic_id), "unread": (unread or {}).get(topic_id),
            "covered": covered,
            "last_run": {key: last[topic_id].get(key) for key in ("read", "cards", "empty", "tiered")}
            if topic_id in last else None,
        }
        for topic_id in topic_ids
    }
