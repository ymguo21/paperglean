"""Verify credentials, providers, venue availability, profile seeds and scheduler registration."""

from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path

import numpy as np

from paperglean.config import ConfigError, Settings
from paperglean.embed import create_embedding_client, embedding_context
from paperglean.embed import registry as embedding_registry
from paperglean.embed.base import EmbeddingError, normalize_vectors
from paperglean.embed.service import describe_backlog, embedding_backlog
from paperglean.gate import prepare_seeds, seed_shortfalls
from paperglean.llm import LLMError, LLMRequest, open_llm
from paperglean.llm import registry as llm_registry
from paperglean.papers import plugins
from paperglean.paths import UserPaths, shared_paths
from paperglean.profile import Profile, load_profile
from paperglean.schedule import schedule_action
from paperglean.screen.llm import active_rubric
from paperglean.select import quota_queues
from paperglean.sources import registry
from paperglean.papers.openreview_auth import OpenReviewAuthError, session_status
from paperglean.papers.resolve import resolve as resolve_seed
from paperglean.store.db import Database
from paperglean.venues import venue_id_for


_CHECK_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["reply"],
    "properties": {"reply": {"type": "string"}},
}




def _report_facets(topic, references: dict, max_facets: int, report) -> None:
    """One line per topic that declares facets: each facet's seeds found, warning about a facet with none."""
    if not topic.facets:
        return
    parts = [
        f"{facet.id} {sum(references.get(ref) is not None for ref in facet.seeds)}/{len(facet.seeds)}"
        for facet in topic.facets
    ]
    empty = [facet.id for facet in topic.facets if not any(references.get(ref) for ref in facet.seeds)]
    detail = f"{topic.id}: {', '.join(parts)}"
    if empty:
        detail += f"; no seed found for {', '.join(empty)}, so the daily run skips it"
    if len(topic.facets) >= max_facets:
        detail += f"; {len(topic.facets)} declared facets leave no room for discovered ones (facets.max_facets)"
    report("Facets", not empty, detail, warning=True)
def _llm(settings: Settings) -> str:
    """One structured call through the configured backend, as screening makes."""
    with open_llm(settings) as session:
        session.complete(LLMRequest(
            name="connectivity_check", instructions="Answer in the requested JSON format.", input="Reply with OK.",
            schema=_CHECK_SCHEMA, effort=settings.llm.reasoning.effort,
        ))
    return f"Structured reply received through {session.backend.name}"


def _origin(origin: str) -> str:
    return "built-in" if origin == plugins.BUILTIN else Path(origin).name


def _llm_backend(settings: Settings) -> str:
    """The configured LLM backend and model, plus any backends that plugins added."""
    backend = llm_registry.get(settings.llm.backend)
    detail = f"{backend.name} ({_origin(backend.origin)}), model {settings.llm.model or 'not set'}"
    added = [item for item in llm_registry.backends() if item.origin != plugins.BUILTIN]
    if added:
        detail += "; plugin backends: " + ", ".join(f"{item.name} ({_origin(item.origin)})" for item in added)
    return detail


def _rubric(settings: Settings) -> str:
    """The selected rubric and the contribution profiles it offers the model."""
    active = active_rubric(settings)
    return f"{active.rubric.name} ({_origin(active.rubric.origin)}), profiles " + ", ".join(
        f"{item.id} ({_origin(item.origin)})" for item in active.profiles
    )


def _llm_key_needed(settings: Settings) -> bool:
    backend = llm_registry.get(settings.llm.backend)
    if not callable(backend.needs_api_key) or settings.llm.model is None:
        return backend.needs_api_key is not False
    from paperglean.llm import llm_context

    return backend.requires_api_key(llm_context(settings)[1])


def _embedding(settings: Settings) -> str:
    try:
        client = create_embedding_client(settings)
    except ConfigError as exc:
        raise EmbeddingError(str(exc)) from None
    dimensions = settings.embedding.dimensions
    vector = np.asarray(client.embed(["PaperGlean connectivity check"]))
    if vector.shape != (1, dimensions):
        raise EmbeddingError(
            f"Expected one {dimensions}-dimensional vector, received shape {vector.shape}; set "
            "embedding.dimensions to a size the model returns"
        )
    normalize_vectors(vector, 1, dimensions)
    return f"Received a {dimensions}-dimensional vector"


def _embedding_provider(settings: Settings) -> str:
    """The configured provider and model, plus any providers that plugins added."""
    config = settings.embedding
    provider = embedding_registry.get(config.provider)
    origin = "built-in" if provider.origin == "builtin" else Path(provider.origin).name
    detail = f"{provider.name} ({origin}), model {config.model}, {config.dimensions} dimensions"
    if config.space != config.model:
        detail += f", vectors stored as {config.space}"
    added = [item for item in embedding_registry.providers() if item.origin != "builtin"]
    if added:
        detail += "; plugin providers: " + ", ".join(f"{item.name} ({Path(item.origin).name})" for item in added)
    return detail


def _openreview() -> str:
    from paperglean.sources.openreview import OpenReviewAdapter

    try:
        next(OpenReviewAdapter("ICLR", 2026).fetch(limit=1), None)
    except RuntimeError as error:
        try:
            detail = session_status()
        except OpenReviewAuthError:
            raise error from None
        raise OpenReviewAuthError(f"{error} {detail}.") from None
    return f"Cached session accepted, {session_status()}"


def _registered(entries: list[plugins.Registration]) -> str:
    if not entries:
        return "registered nothing"
    return "registered " + ", ".join(
        f"{entry.kind} {entry.name}" + (f" ({spec.kind})" if entry.kind == "venue" and (spec := registry.get(entry.name))
                                        else "")
        for entry in entries
    )


def _report_feeds(settings: Settings, profile: Profile, report: Callable[..., None]) -> None:
    """Warn about Interest quotas on feeds the daily run does not collect, and collected feeds no quota uses."""
    quotas: dict[str, int] = {}
    for topic in profile.active_topics if profile.paths["interest"] else ():
        for venue, quota in profile.topic_quota(topic).items():
            quotas[venue] = max(quotas.get(venue, 0), quota)
    for spec in registry.feeds():
        if quotas.get(spec.id, 0) > 0 and spec.id not in settings.feeds:
            report(f"Feed {spec.id}", False, f"Interest quotas use {spec.id}, but `feeds` in settings does not "
                                             "enable it, so the daily run collects none of its papers.", warning=True)
        elif spec.id in settings.feeds and quotas.get(spec.id, 0) == 0:
            report(f"Feed {spec.id}", False, f"Collected daily, but no active topic gives {spec.id} a positive "
                                             "Interest quota, so its papers never become cards.", warning=True)


def report_plugins(env: Mapping[str, str] | None = None) -> bool:
    """Print each plugin with what it registered, and warn about declared variables missing from `env`.

    Plugins are listed in load order, then other non-built-in registrations by origin. Without
    `env`, declared variables are not checked. Return whether every plugin loaded.
    """
    by_origin: dict[str, list[plugins.Registration]] = {}
    for entry in plugins.registrations():
        if entry.origin != plugins.BUILTIN:
            by_origin.setdefault(entry.origin, []).append(entry)
    loaded = plugins.loaded_plugins()
    ok = True
    for plugin in loaded:
        if plugin.error:
            ok = False
            print(f"FAIL Plugin {plugin.origin} — {plugin.error}", flush=True)
        else:
            print(f"PASS Plugin {plugin.origin} — {_registered(by_origin.get(plugin.origin, []))}", flush=True)
    shown = {plugin.origin for plugin in loaded}
    for origin, entries in by_origin.items():
        if origin not in shown:
            print(f"PASS Plugin {origin} — {_registered(entries)}", flush=True)
    if not loaded and not by_origin:
        print("PASS Plugins — none installed", flush=True)
    if env is not None:
        for origin, entries in by_origin.items():
            for entry in entries:
                for name in entry.env:
                    if name not in env:
                        print(f"WARN Plugin {origin} — {name} is not set ({entry.kind} {entry.name} declares it); "
                              f"add it to {shared_paths().env_file} or the environment", flush=True)
    return ok


def run_check(db: Database, settings: Settings, paths: UserPaths, root: Path) -> bool:
    print(f"PaperGlean user: {paths.user_id}", flush=True)
    failures = []

    def report(name: str, passed: bool, detail: str, *, warning: bool = False) -> None:
        level = "PASS" if passed else "WARN" if warning else "FAIL"
        if level == "FAIL":
            failures.append(name)
        print(f"{level} {name} — {detail}", flush=True)

    def run(name: str, probe: Callable[[], str], *, provider: bool = False, warning: bool = False) -> bool:
        try:
            detail = probe()
        except Exception as exc:
            if provider:
                status = getattr(exc, "status_code", None)
                detail = f"Provider returned HTTP {status}" if status is not None else type(exc).__name__
                from paperglean.embed.base import EmbeddingError
                if isinstance(exc, EmbeddingError):
                    detail = str(exc)
                elif isinstance(exc, LLMError):
                    detail = str(exc) + (f" (HTTP {status})" if status is not None else "")
            else:
                detail = str(exc)
            report(name, False, detail, warning=warning)
            return False
        report(name, True, detail)
        return True

    if not report_plugins(settings.env):
        failures.append("Plugins")
    report("Database", True, f"schema version {db.schema_version}")
    for warning in settings.warnings:
        report("Settings", False, f"{paths.user_settings}: {warning}", warning=True)
    llm_key = settings.llm.api_key_env
    llm_model = settings.llm.model_env
    embed_key = settings.embedding.api_key_env
    embed_provider, embed_context = embedding_context(settings)
    embed_key_needed = embed_provider.requires_api_key(embed_context)
    llm_key_needed = _llm_key_needed(settings)
    llm_requirements = (
        (llm_key, llm_key in settings.env or not llm_key_needed), (llm_model, settings.llm.model is not None),
    )
    for name, present in (*llm_requirements, (embed_key, embed_key in settings.env)):
        if name == embed_key and not present and not embed_key_needed:
            report(name, True, f"not set (optional for {embed_provider.name})")
            continue
        if name == llm_key and llm_key not in settings.env and not llm_key_needed:
            report(name, True, f"not set (optional for {settings.llm.backend})")
            continue
        report(name, present, "present" if present else "missing")
    report("Search sources", True, f"{', '.join(settings.search_sources)} (default {settings.search_sources[0]})")
    report("LLM backend", True, _llm_backend(settings))
    report("Rubric", True, _rubric(settings))
    report("Deep-read skills", True,
           f"explain with {settings.deep_read.explain_skill}, archive with {settings.deep_read.archive_skill}")
    missing_llm = [name for name, present in llm_requirements if not present]
    if missing_llm:
        report("LLM endpoint", False, f"requires {', '.join(missing_llm)}")
    else:
        run("LLM endpoint", lambda: _llm(settings), provider=True)
    report("Embedding provider", True, _embedding_provider(settings))
    embedding_ok = False
    if embed_key in settings.env or not embed_key_needed:
        embedding_ok = run("Embedding endpoint", lambda: _embedding(settings), provider=True)
    else:
        report("Embedding endpoint", False, f"requires {embed_key}")
    backlog = embedding_backlog(db, settings)
    if message := describe_backlog(backlog):
        report("Embedding vectors", False, message, warning=True)
    else:
        report("Embedding vectors", True, f"{backlog['papers'] - backlog['missing']} of {backlog['papers']} papers "
                                          f"embedded with {backlog['space']} @ {backlog['dimensions']}")
    profile = None
    try:
        profile = load_profile(paths.profile, settings.gate)
    except ValueError as exc:
        report("Profile", False, str(exc))
    else:
        report("Profile", True, f"{len(profile.active_topics)} active topics")
        report("Paths", True, ", ".join(
            f"{path} {'on' if enabled else 'off'}" for path, enabled in profile.paths.items()
        ))
        feeds = {spec.id for spec in registry.feeds()}
        configured = {venue for _, venue, _, _ in quota_queues(profile)} - feeds
        if configured:
            imported = {
                venue_id_for(bucket, name) for bucket, name in db.imported_venues()
            }
            missing = configured - imported
            for spec in registry.venues():
                if spec.id in missing:
                    report(f"Venue {spec.id}", False,
                           f"No imported papers. Run `paperglean ingest {spec.id}`.", warning=True)
        _report_feeds(settings, profile, report)

    if profile is None or (profile.active_topics and not embedding_ok):
        report("Seeds", False, "requires a valid profile and embedding endpoint")
    elif not profile.active_topics:
        report("Seeds", True, "No active topics")
    else:
        resolver = partial(
            resolve_seed,
            s2_api_key=settings.env.get("S2_API_KEY"), openalex_api_key=settings.env.get("OPENALEX_API_KEY"),
            seed=True,
        )
        try:
            resolved = prepare_seeds(db, settings, profile, create_embedding_client(settings), resolver)
        except Exception as exc:
            report("Seeds", False, str(exc))
        else:
            shortfalls = seed_shortfalls(resolved)
            by_id = {topic.id: topic for topic in profile.active_topics}
            for topic, references in resolved.items():
                if topic in shortfalls:
                    report("Seeds", False, shortfalls[topic], warning=True)
                    continue
                count = len({paper.id for paper in references.values() if paper})
                missing = [ref for ref, paper in references.items() if paper is None]
                suffix = f" (unavailable {', '.join(missing)})" if missing else ""
                report("Seeds", True, f"{topic} {count}/{len(references)}{suffix}")
                _report_facets(by_id[topic], references, settings.facets.max_facets, report)
    run("OpenReview token", _openreview, warning=True)
    try:
        schedule = schedule_action("status", root, profile.schedule if profile else None, paths=paths)
        registered = schedule["registered"]
        detail = f"registered at {schedule['daily_at']} {schedule['timezone']}" if registered else "unregistered"
        report("Schedule", registered, detail, warning=True)
    except (RuntimeError, OSError, ValueError) as exc:
        report("Schedule", False, str(exc))
    return not failures
