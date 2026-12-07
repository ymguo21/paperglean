"""Calculate quality calibration and operational diagnostics."""

import json
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import mean

import yaml
from scipy.stats import spearmanr

from paperglean.config import Settings
from paperglean.facets import collapsed
from paperglean.gate import profile_seed_ids
from paperglean.paths import user_paths
from paperglean.profile import Profile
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


def quality_review(db: Database, settings: Settings, profile: Profile) -> dict:
    rows = db.quality_rated_cards()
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
        pair = row["quality"], row["user_quality"]
        pairs.append(pair)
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
            quality = output["quality"]
            disagreements.append({
                **record, "profile": output["profile"], "classification": classification, "path": row["path"],
                "llm_quality": pair[0], "user_quality": pair[1], "difference": difference,
                "dimensions": {name: quality[name] for name in _DIMENSIONS if name in quality},
                "reason": quality["reason"],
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

    positives = [llm for llm, user in pairs if user >= 4]
    negatives = [llm for llm, user in pairs if user <= 2]
    accuracy = {}
    if positives and negatives:
        accuracy = {
            threshold: mean((mean(score >= threshold for score in positives),
                             mean(score < threshold for score in negatives)))
            for threshold in range(1, 6)
        }
    suggestion = max(accuracy, key=lambda threshold: (accuracy[threshold], -abs(threshold - profile.tau_q)), default=None)
    simulated = None
    if suggestion is not None:
        simulated = db.quality_threshold_effect(suggestion)
        simulated["net_change"] = simulated["more"] - simulated["fewer"]
    return {
        "agreement": {
            "overall": _agreement(pairs),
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
    `out_of_members` is listed only when the slot's venue ran out of papers that belong to its topic.
    """
    fill = {"cards": item["cards"], "quota": item["quota"]}
    if "adjacent" in item:
        fill["adjacent"] = item["adjacent"]
    fill["filled"] = item["cards"] - item.get("adjacent", 0) >= item["quota"]
    if item.get("out_of_members"):
        # Fewer cards than the quota because the venue held no more papers of the topic, not for lack of tries.
        fill["out_of_members"] = True
    return fill


def _topic_facets(data: dict) -> dict:
    """Each topic's facets and how its last on-topic cards spread over them, from a run's statistics.

    `attention` holds `facet_collapse` when one facet has at least `COLLAPSE_SHARE` of those cards (see
    `facets.collapsed`).
    """
    report = {}
    for topic_id, entry in data.get("facets", {}).items():
        if not isinstance(entry, dict) or "facets" not in entry:
            continue
        recent = entry.get("recent")
        report[topic_id] = {
            "facets": entry["facets"], "members": entry.get("members"), "recent_cards": recent,
            "attention": ["facet_collapse"] if collapsed(recent) else [],
        }
    return report


def status_report(
    db: Database, today: date, gate_dir: Path | None = None, *,
    profile: Profile | None = None,
) -> dict:
    gate_dir = user_paths().gate_dir if gate_dir is None else gate_dir
    cutoff = (today - timedelta(days=6)).isoformat()
    recent = []
    daily_queues = {}
    tokens = {"calls": 0, "tokens_in": 0, "tokens_cached": 0, "tokens_out": 0}
    topic_facets = None
    for row in db.daily_runs():
        data = json.loads(row["stats_json"] or "{}")
        # The newest succeeded run that measured facets; runs stored before facets existed have none.
        if topic_facets is None and row["status"] == "succeeded" and "facets" in data:
            topic_facets = _topic_facets(data)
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
    pool = Counter(bucket for paper_id, bucket in db.embedded_paper_buckets() if paper_id not in seeds)
    return {
        "paths": profile.paths if profile is not None else None,
        "recent_runs": recent,
        "pool": dict(pool),
        "ingested_sources": ingest_list(db),
        "statuses": db.paper_status_counts(),
        "rejected_and_failed": db.rejected_and_failed_counts(),
        "queues_last_7_days": daily_queues, "llm_last_7_days": tokens,
        "major_concerns_caps_last_7_days": capped, "missing_seeds": missing_seeds,
        "topic_facets": topic_facets or {},
    }
