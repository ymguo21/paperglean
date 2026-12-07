"""Preview what the pool holds for a draft topic before it goes into the profile.

Seed research drafts a topic with facets and seeds, then asks what the pool would make of it: which papers the
membership model trained on those seeds takes in, how they fall into the declared facets and the facets discovered
among the rest, and the same per-facet diagnostics the gate report gives for a profile topic. Seeds not yet in the
pool are looked up and embedded, as the daily run would; no LLM is called.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from paperglean.config import Settings
from paperglean.discovery import title_keywords
from paperglean.embed.base import EmbeddingClient
from paperglean.embed.service import embed_papers
from paperglean.facets import MIN_FACET_MEMBERS
from paperglean.gate import (
    FACET_TOP_TITLES, GateModels, _seed_paper, facet_report, fit_preview_gate, profile_seed_ids, ranking_pool,
)
from paperglean.models import SourceRecord, Status
from paperglean.pipeline import facets as pure
from paperglean.profile import Profile, Topic
from paperglean.store.db import Database


def preview_topic(
    db: Database, settings: Settings, profile: Profile | None, topic: Topic, *,
    resolve_seed: Callable[[str], SourceRecord | None], client: EmbeddingClient | None,
    models: GateModels | None = None,
) -> dict[str, Any]:
    """What the pool holds for `topic`: its members, facets (declared, then discovered) and per-facet diagnostics.

    The membership model is the gate a topic with these seeds would get (`fit_preview_gate`). `models` are the
    profile's trained gates; with them, `near_topics` gives each active topic's share of the draft's members that
    its own membership model also takes in.
    """
    seeds = {ref: _seed_paper(db, ref, resolve_seed) for ref in topic.seeds}
    found = [paper for paper in seeds.values() if paper is not None]
    if client is not None and found:
        embed_papers(db, settings, client, found)
    vectors = db.embedding_vectors(settings.embedding.space, settings.embedding.dimensions)
    seeds = {ref: paper if paper is not None and paper.id in vectors else None for ref, paper in seeds.items()}
    seed_ids = sorted({paper.id for paper in seeds.values() if paper is not None})
    report: dict[str, Any] = {
        "topic_id": topic.id,
        "seeds": {"found": len(seed_ids), "missing": [ref for ref, paper in seeds.items() if paper is None]},
        "members": 0, "candidates": 0, "facets": [], "near_topics": [],
    }
    if not seed_ids:
        return report
    others = profile_seed_ids(db, profile) if profile is not None else frozenset()
    exclude = frozenset(others) | set(seed_ids)
    ranking = ranking_pool(vectors, exclude)

    def refit(without: frozenset[int]):
        return fit_preview_gate([paper_id for paper_id in seed_ids if paper_id not in without], vectors,
                                settings.gate, exclude=others)

    membership = refit(frozenset())
    papers = {paper.id: paper for paper in db.iter_papers()}
    candidates = {paper_id for paper_id, paper in papers.items() if paper.status == Status.EMBEDDED} - exclude
    logits = ranking.matrix @ membership.coefficients + membership.intercept
    rows = pure.member_rows(logits)
    member_ids = ranking.paper_ids[rows]
    report["members"] = len(rows)
    report["candidates"] = sum(int(paper_id) in candidates for paper_id in member_ids)
    titles = {paper_id: paper.title for paper_id, paper in papers.items()}
    diagnostics = {
        entry["id"]: entry
        for entry in facet_report(topic, seeds, membership, refit, vectors, ranking, candidates, titles)
    } if topic.facets else {}
    report["facets"] = _facets(db, settings, topic, seeds, vectors, ranking, rows, logits, candidates, titles,
                               diagnostics)
    if models is not None and len(rows) and models.embedding_model == settings.embedding.space:
        near = []
        for topic_id, model in sorted(models.membership.items()):
            theirs = pure.member_rows(ranking.matrix @ model.coefficients + model.intercept)
            share = float(np.isin(rows, theirs).mean())
            if topic_id != topic.id and share:
                near.append({"topic_id": topic_id, "share": round(share, 3)})
        report["near_topics"] = sorted(near, key=lambda entry: -entry["share"])
    return report


def _facets(
    db: Database, settings: Settings, topic: Topic, seeds, vectors, ranking, rows: np.ndarray, logits: np.ndarray,
    candidates: set[int], titles: dict[int, str], diagnostics: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """The draft's facets as the daily run would build them, each with keywords and its best member papers.

    `members` counts the papers each facet gets by the nearest-centroid rule the daily run applies; a declared
    facet's diagnostics (`seeds`, `own_seed_rank`, `closer_to`, `attention`) are those of the gate report.
    """
    members = ranking.matrix[rows]
    declared = [
        (facet, [seeds[ref].id for ref in facet.seeds if seeds.get(ref) is not None]) for facet in topic.facets
    ]
    declared = [(facet, found) for facet, found in declared if found]
    if declared:
        built = pure.anchor_facets(members, [np.stack([vectors[paper_id] for paper_id in found])
                                             for _, found in declared],
                                   settings.facets.max_facets, MIN_FACET_MEMBERS)
        labels, count = built.labels, built.declared
    elif len(rows):
        _, labels = pure.cluster_members(
            members, pure.facet_count(len(rows), settings.facets.max_facets, MIN_FACET_MEMBERS),
        )
        count = 0
    else:
        return []
    total = int(labels.max()) + 1 if len(labels) else count
    total = max(total, count)
    member_ids = ranking.paper_ids[rows]
    keywords = title_keywords(db, member_ids, labels, total) if len(labels) else [[] for _ in range(total)]
    result = []
    for index in range(total):
        inside = np.flatnonzero(labels == index)
        best = inside[np.argsort(-logits[rows][inside], kind="stable")][:FACET_TOP_TITLES]
        entry: dict[str, Any] = {
            "source": "declared" if index < count else "discovered",
            "members": len(inside),
            "candidates": sum(int(member_ids[position]) in candidates for position in inside),
            "keywords": keywords[index],
            "top_titles": [titles.get(int(member_ids[position]), "") for position in best],
        }
        if index < count:
            facet = declared[index][0]
            diagnostic = diagnostics.get(facet.id, {})
            entry = {"id": facet.id, "name": facet.name, **entry, **{
                key: diagnostic.get(key) for key in ("seeds", "own_seed_rank", "closer_to", "attention")
            }}
        result.append(entry)
    for facet in topic.facets:
        if facet.id not in {item.id for item, _ in declared}:
            result.append({"id": facet.id, "name": facet.name, "source": "declared", "members": 0,
                           "attention": ["no_seeds"]})
    return result
