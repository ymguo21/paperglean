"""Verify credentials, providers, venue availability, profile seeds and scheduler registration."""

from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path

import numpy as np

from paperglean.config import ConfigError, Settings
from paperglean.models import Bucket
from paperglean.embed import create_embedding_client, embedding_context
from paperglean.embed import registry as embedding_registry
from paperglean.embed.base import EmbeddingError, normalize_vectors
from paperglean.embed.service import describe_backlog, embedding_backlog
from paperglean.gate import prepare_seeds, seed_shortfalls
from paperglean.papers import plugins
from paperglean.paths import UserPaths, shared_paths
from paperglean.profile import Profile, load_profile
from paperglean.schedule import schedule_action
from paperglean.screen.llm import create_llm_client
from paperglean.select import quota_queues
from paperglean.sources import registry
from paperglean.papers.openreview_auth import OpenReviewAuthError, session_status
from paperglean.papers.resolve import resolve as resolve_seed
from paperglean.store.db import Database
from paperglean.venues import venue_id_for


def _llm(settings: Settings) -> str:
    with create_llm_client(settings) as client:
        result = client.responses.create(
            model=settings.require_llm_model(),
            input=[{"role": "user", "content": "Reply with OK."}],
            reasoning={"effort": settings.llm["reasoning"]["effort"]},
            max_output_tokens=32, store=False,
        )
    if result.status not in ("completed", "incomplete"):
        raise RuntimeError("Provider did not accept the test response")
    return "Responses endpoint reachable"


def _embedding(settings: Settings) -> str:
    try:
        client = create_embedding_client(settings)
    except ConfigError as exc:
        raise EmbeddingError(str(exc)) from None
    dimensions = settings.embedding["dimensions"]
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
    provider = embedding_registry.get(config["provider"])
    origin = "built-in" if provider.origin == "builtin" else Path(provider.origin).name
    detail = f"{provider.name} ({origin}), model {config['model']}, {config['dimensions']} dimensions"
    if config["space"] != config["model"]:
        detail += f", vectors stored as {config['space']}"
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
            else:
                detail = str(exc)
            report(name, False, detail, warning=warning)
            return False
        report(name, True, detail)
        return True

    if not report_plugins(settings.env):
        failures.append("Plugins")
    report("Database", True, f"schema version {db.schema_version}")
    llm_key = settings.llm["api_key_env"]
    llm_model = settings.llm["model_env"]
    embed_key = settings.embedding["api_key_env"]
    embed_provider, embed_context = embedding_context(settings)
    embed_key_needed = embed_provider.requires_api_key(embed_context)
    llm_requirements = ((llm_key, llm_key in settings.env), (llm_model, "model" in settings.llm))
    for name, present in (*llm_requirements, (embed_key, embed_key in settings.env)):
        if name == embed_key and not present and not embed_key_needed:
            report(name, True, f"not set (optional for {embed_provider.name})")
            continue
        report(name, present, "present" if present else "missing")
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
                venue_id_for(bucket, name) for bucket, name in db.conn.execute(
                    "SELECT DISTINCT bucket, venue FROM papers WHERE bucket != ? AND seed_only = 0", (Bucket.FEED,)
                )
            }
            missing = configured - imported
            for spec in registry.venues():
                if spec.id in missing:
                    report(f"Venue {spec.id}", False,
                           f"No imported papers. Run `paperglean ingest {spec.kind} {spec.id}`.", warning=True)
        _report_feeds(settings, profile, report)

    if profile is None or (profile.active_topics and not embedding_ok):
        report("Seeds", False, "requires a valid profile and embedding endpoint")
    elif not profile.active_topics:
        report("Seeds", True, "No active topics")
    else:
        resolver = partial(
            resolve_seed,
            s2_api_key=settings.env.get("S2_API_KEY"), ncbi_api_key=settings.env.get("NCBI_API_KEY"), seed=True,
        )
        try:
            resolved = prepare_seeds(db, settings, profile, create_embedding_client(settings), resolver)
        except Exception as exc:
            report("Seeds", False, str(exc))
        else:
            shortfalls = seed_shortfalls(resolved)
            for topic, references in resolved.items():
                if topic in shortfalls:
                    report("Seeds", False, shortfalls[topic], warning=True)
                    continue
                count = len({paper.id for paper in references.values() if paper})
                missing = [ref for ref, paper in references.items() if paper is None]
                suffix = f" (unavailable {', '.join(missing)})" if missing else ""
                report("Seeds", True, f"{topic} {count}/{len(references)}{suffix}")
    run("OpenReview token", _openreview, warning=True)
    try:
        schedule = schedule_action("status", root, profile.schedule if profile else None, paths=paths)
        registered = schedule["registered"]
        detail = f"registered at {schedule['daily_at']} {schedule['timezone']}" if registered else "unregistered"
        report("Schedule", registered, detail, warning=True)
    except (RuntimeError, OSError, ValueError) as exc:
        report("Schedule", False, str(exc))
    return not failures
