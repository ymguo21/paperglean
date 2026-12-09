"""`paperglean health`: one report on what needs attention, the topics, Quality, selection and rejections.

It replaces `gate-status` (now the `topics` section) and `quality-review` (the `quality` section), and adds the
selection outcomes and rejection hotspots of the coverage window (`select.window_days`).
"""

import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from paperglean.attributes.interest import interest_status
from paperglean.config import Settings
from paperglean.discovery import discovery_report
from paperglean.membership import explore_auc, membership_status
from paperglean.profile import Profile
from paperglean.quality import quality_settings
from paperglean.read import screened_venue
from paperglean.review import _composed, _spearman, quality_review, tier_status
from paperglean.store.db import Database

# A path's rejection rate over the window worth attention, once it has screened this many papers.
REJECTION_ALERT = 0.5
REJECTION_ALERT_MIN = 5
# A research-map Cluster with this many rejections in the window is a rejection hotspot.
HOTSPOT = 2
HOTSPOT_TITLES = 5
UNTIERED = "untiered"

_MEMBERSHIP_ACTIONS = {
    "seeds_poorly_recovered": (
        "The topic's Membership Model ranks its own Seeds poorly",
        "Add or replace Seeds that represent the topic (playbooks/seed-research.md)",
    ),
    "screening_often_disagrees": (
        "Screening often places the topic's Members under another topic or none",
        "Sharpen the topic description or its Seeds (playbooks/topics.md)",
    ),
}


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def _outcomes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    screened = len(rows)
    passed = sum(bool(row["passed"]) for row in rows)
    rejected = Counter(row["reject_reason"] or "unknown" for row in rows if not row["passed"])
    return {
        "screened": screened, "passed": passed, "pass_rate": _rate(passed, screened),
        "rejected": dict(rejected.most_common()), "tries_per_card": round(screened / passed, 2) if passed else None,
    }


def _venue(row: dict[str, Any]) -> str:
    """The venue a Screening's paper was picked at; `interest.published` picks from several, so its paper's own."""
    return screened_venue(row["queue"], row["bucket"], row["venue"]) or row["queue"]


def selection_report(db: Database, settings: Settings, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per path: outcomes overall and by venue, tier draws and Cards, Clusters per Card, novelty fallbacks and how
    well q agreed with the composed Quality by venue."""
    quality = quality_settings(settings)
    clusters = db.paper_clusters([row["paper_id"] for row in rows if row["passed"]])
    paths: dict[str, Any] = {}
    for path in sorted({row["path"] for row in rows}):
        group = [row for row in rows if row["path"] == path]
        venues = defaultdict(list)
        for row in group:
            venues[_venue(row)].append(row)
        tiers: dict[str, dict[str, int]] = {}
        picks = fallbacks = 0
        agreement = defaultdict(list)
        for row in group:
            selection = json.loads(row["selection_json"]) if row["selection_json"] else {}
            if selection.get("method") != "coverage":
                continue
            tier = tiers.setdefault(selection.get("tier") or UNTIERED, {"draws": 0, "cards": 0})
            tier["draws"] += 1
            tier["cards"] += bool(row["passed"])
            picks += 1
            fallbacks += bool(selection.get("fallback"))
            if selection.get("pre_quality") is not None:
                composed = _composed(json.loads(row["output_json"]), quality, row["quality"])
                agreement[_venue(row)].append((selection["pre_quality"], composed))
        cards = [row["paper_id"] for row in group if row["passed"]]
        distinct = {clusters[paper_id] for paper_id in cards if paper_id in clusters}
        paths[path] = {
            **_outcomes(group),
            "venues": {venue: _outcomes(venue_rows) for venue, venue_rows in sorted(venues.items())},
            "tiers": tiers,
            "clusters": {
                "cards": len(cards), "placed": sum(paper_id in clusters for paper_id in cards),
                "distinct": len(distinct), "per_card": _rate(len(distinct), len(cards)),
            },
            "fallback": {"picks": picks, "fallback": fallbacks, "rate": _rate(fallbacks, picks)},
            "q_vs_quality": {
                venue: {"count": len(pairs), "spearman": _spearman(*map(list, zip(*pairs, strict=True)))}
                for venue, pairs in sorted(agreement.items())
            },
        }
    return paths


def rejection_hotspots(db: Database, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Research-map Clusters with at least `HOTSPOT` rejections in the window, most rejections first."""
    rejected = [row for row in rows if not row["passed"]]
    clusters = db.paper_clusters([row["paper_id"] for row in rejected])
    groups = defaultdict(list)
    for row in rejected:
        if row["paper_id"] in clusters:
            groups[clusters[row["paper_id"]]].append(row)
    names = db.cluster_names() if groups else {}
    hotspots = []
    for cluster_id, group in groups.items():
        if len(group) < HOTSPOT:
            continue
        label, keywords = names.get(cluster_id, (None, []))
        hotspots.append({
            "cluster_id": cluster_id, "label": label, "keywords": keywords[:5], "rejected": len(group),
            "reasons": dict(Counter(row["reject_reason"] or "unknown" for row in group).most_common()),
            "paths": dict(Counter(row["path"] for row in group).most_common()),
            "titles": [row["title"] for row in group],
        })
    return sorted(hotspots, key=lambda item: (-item["rejected"], item["cluster_id"]))


def _rejection_actions(path: str, reason: str) -> str:
    if reason == "negative":
        return ("Check that the profile's negative_constraints say what you mean; the rejected papers are listed "
                "under `rejections`")
    if path == "explore":
        return ("Read a few rejected papers: if they are worth a Card, lower tau_q in profile.yaml; if not, raise "
                "select.explore_min_percentile or a venue's select.venue_quality (playbooks/settings.md)")
    return ("Read a few rejected papers: if they are worth a Card, lower tau_q in profile.yaml (see the `quality` "
            "section); if not, refine the topic's Seeds (playbooks/topics.md)")


def _attention(
    selection: dict[str, Any], topics: list[dict[str, Any]], tiers: dict[str, Any] | None, quality: dict[str, Any],
    hotspots: list[dict[str, Any]], window: str,
) -> list[dict[str, Any]]:
    items = []
    for path, entry in selection.items():
        rejected = entry["screened"] - entry["passed"]
        if entry["screened"] >= REJECTION_ALERT_MIN and rejected / entry["screened"] >= REJECTION_ALERT:
            reason, count = next(iter(entry["rejected"].items()))
            items.append({
                "kind": "rejection_rate", "path": path,
                "problem": f"The {path} path rejected {rejected} of {entry['screened']} screened papers {window}, "
                           f"most for {reason} ({count})",
                "action": _rejection_actions(path, reason),
            })
    for row in topics:
        for flag in row.get("attention") or ():
            problem, action = _MEMBERSHIP_ACTIONS.get(flag, (flag, "See the topic under `topics.membership_status`"))
            items.append({"kind": flag, "topic_id": row["topic_id"], "problem": f"{row['topic_id']}: {problem}",
                          "action": action})
    if tiers is not None:
        # Each Topic ranks by Interest on its own validation; without one yet, the path as a whole.
        for topic_id, entry in tiers["topics"].items():
            if not entry["ranked"]:
                items.append({
                    "kind": "interest_unranked", "path": "interest", "topic_id": topic_id,
                    "problem": f"{topic_id} does not rank by Interest: it {entry['reason']}",
                    "action": "Rate Interest on more of this topic's Cards, high and low, on the card page",
                })
        if not tiers["topics"] and not tiers["enabled"]:
            items.append({
                "kind": "interest_unranked", "path": "interest",
                "problem": f"The interest path does not rank by Interest: {tiers['note']}",
                "action": "Rate Interest on more Cards of this path, high and low, on the card page",
            })
        if not tiers["explore_enabled"]:
            auc = tiers["explore_auc"]
            why = (f"its validation AUC {auc:.3f} is under select.min_interest_auc {tiers['min_interest_auc']:g}"
                   if auc is not None else "there is not enough Interest feedback to validate it")
            items.append({
                "kind": "interest_unranked", "path": "explore",
                "problem": f"The explore path does not rank by Interest: {why}",
                "action": "Rate Interest on more Cards of this path, high and low, on the card page",
            })
    tau = quality["tau_q"]
    if tau["suggested"] is None:
        missing = [label for label, count in (("low (1–2)", tau["negative_count"]), ("high (4–5)", tau["positive_count"]))
                   if not count]
        items.append({
            "kind": "tau_q_unsuggested",
            "problem": f"No Card has a {' or '.join(missing)} reader Quality rating, so tau_q cannot be suggested",
            "action": "Rate Quality on Cards you find weak as well as strong; `quality.tau_q` then suggests a floor",
        })
    if hotspots:
        top = ", ".join(f"{item['label'] or item['cluster_id']} ({item['rejected']})" for item in hotspots[:3])
        items.append({
            "kind": "rejection_hotspots",
            "problem": f"{len(hotspots)} research-map Clusters drew {HOTSPOT} or more rejections {window}: {top}",
            "action": "Read their titles under `rejections`: a Cluster you never want belongs in negative_constraints; "
                      "one rejected for low Quality may need a lower tau_q",
        })
    return items


def health_report(
    db: Database, settings: Settings, profile: Profile, today: date, *, gate_dir: Path, interest_path: Path,
) -> dict[str, Any]:
    days = settings.select.window_days
    after = today - timedelta(days=days) if days else None
    window = f"in the last {days} days" if days else "so far"
    rows = db.window_screenings(after=after, until=today)
    membership = membership_status(gate_dir)
    topics = {
        "membership_status": membership,
        "explore_feedback": explore_auc(db, passed_over=True),
        "discovery": discovery_report(db, passed_over=True),
    }
    quality = quality_review(db, settings, profile)
    selection = selection_report(db, settings, rows)
    hotspots = rejection_hotspots(db, rows)
    tiers = tier_status(settings, interest_status(interest_path))
    return {
        "window": {"days": days, "after": after.isoformat() if after else None, "through": today.isoformat()},
        "attention": _attention(selection, membership, tiers, quality, hotspots, window),
        "topics": topics,
        "quality": quality,
        "selection": selection,
        "rejections": hotspots,
    }
