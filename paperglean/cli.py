"""Command-line entry point for PaperGlean."""

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from paperglean.paths import REPO_ROOT, UserPaths, user_paths


def _date_arg(value: str) -> date:
    try:
        day = date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError("use a date in YYYY-MM-DD format") from None
    if day.isoformat() != value:
        raise argparse.ArgumentTypeError("use a date in YYYY-MM-DD format")
    return day


def _limit(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("limit must be positive")
    return count


def _print_json(value: object) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="paperglean")
    parser.add_argument("--user", metavar="ID", help="Select a user (overrides PAPERGLEAN_USER)")
    commands = parser.add_subparsers(dest="command", required=True)
    users = commands.add_parser("user", help="Manage PaperGlean users")
    user_actions = users.add_subparsers(dest="user_action", required=True)
    user_actions.add_parser("add").add_argument("id")
    user_actions.add_parser("list")
    commands.add_parser("check", help="Check credentials, providers, profile and schedule")
    daily = commands.add_parser("daily", help="Run the daily paper pipeline")
    daily_mode = daily.add_mutually_exclusive_group()
    daily_mode.add_argument("--force", action="store_true")
    daily_mode.add_argument("--extra", action="store_true", help="Append another round of cards today")
    daily.add_argument("--quota", metavar="PATH.VENUE=N",
                       help="With --extra: fill only this queue, such as interest.jmlr=3 or explore.jmlr=3 "
                            "(Interest: N per active topic)")
    daily.add_argument("--topic", metavar="ID", help="With --quota interest.<venue>=N: only this topic")
    ingestion = commands.add_parser(
        "ingest", help="Add a conference edition, new journal articles or a feed's recent papers to the pool",
    )
    ingestion.add_argument("id", help="Venue id, such as iclr, jmlr, arxiv or one a plugin added")
    ingestion.add_argument("--year", type=int,
                           help="Conference edition (default: newest; the latest five are supported)")
    ingestion.add_argument("--since", type=_date_arg,
                           help="Journal or feed start date (default: a journal resumes where it left off, "
                                "a feed covers the recency window)")
    ingestion.add_argument("--limit", type=_limit)
    ingestion.add_argument("--dry-run", action="store_true",
                           help="Print a few fetched records (default --limit 5) without changing the pool")
    cards = commands.add_parser("cards", help="Print published cards as JSON")
    card_filter = cards.add_mutually_exclusive_group()
    card_filter.add_argument("--date", type=_date_arg)
    card_filter.add_argument("--unread", action="store_true")
    deep_read = commands.add_parser("deep-read", help="Manage deep-reading conversations")
    deep_actions = deep_read.add_subparsers(dest="deep_action", required=True)
    deep_list = deep_actions.add_parser("list", help="List cards marked for deep reading")
    deep_list.add_argument("--date", type=_date_arg, help="Include all marks made on this date in the profile time zone")
    deep_done = deep_actions.add_parser("done", help="Record that a deep-reading conversation started")
    deep_done.add_argument("ref")
    insights = commands.add_parser("insights", help="Show what you know per topic, and what was withheld for it")
    insight_actions = insights.add_subparsers(dest="insight_action", required=True)
    insight_list = insight_actions.add_parser("list", help="List each topic's known insights")
    insight_list.add_argument("--topic")
    withheld = insight_actions.add_parser("withheld", help="List papers withheld as repeats of known insights")
    withheld.add_argument("--date", type=_date_arg)
    withheld.add_argument("--topic")
    seen = insight_actions.add_parser(
        "seen-enough", help="Mark a card's insight or facet as seen enough (not a negative rating)",
    )
    seen.add_argument("ref")
    seen.add_argument("scope", choices=("insight", "facet"))
    seen.add_argument("--undo", action="store_true", help="Clear the mark")
    web = commands.add_parser("web", help="Open the local card page")
    web_filter = web.add_mutually_exclusive_group()
    web_filter.add_argument("--date", type=_date_arg)
    web_filter.add_argument("--unread", action="store_true")
    commands.add_parser("gate-status", help="Show the latest interest models")
    commands.add_parser("quality-review", help="Review user and model quality ratings")
    discover = commands.add_parser(
        "discover", help="Propose topics from cards you engaged with outside your topics, and flag topics to refine",
    )
    discover.add_argument(
        "--no-llm", action="store_true",
        help="Make no LLM call: reuse drafted themes when the cards and topics are unchanged, else group by embedding",
    )
    discover.add_argument(
        "--draft", type=Path, metavar="FILE",
        help="Instead, preview what the pool holds for a draft topic (one topic entry in profile.yaml's format): "
             "its member papers, facets and per-facet diagnostics. Looks up and embeds seeds not yet in the pool",
    )
    commands.add_parser("status", help="Report runs, pool and queues")
    schedule = commands.add_parser(
        "schedule", help="Install or remove the daily user schedule (`paperglean check` reports it)",
    )
    schedule.add_argument("action", choices=("install", "remove"))
    commands.add_parser("openreview-login", help="Sign in and cache an OpenReview token")
    from paperglean import paper_cli

    paper_cli.add_arguments(commands.add_parser("paper", help="Search, inspect and fetch papers"))
    mcp = commands.add_parser("mcp", help="Export the paper tools as a deployable MCP server")
    mcp_actions = mcp.add_subparsers(dest="mcp_action", required=True)
    mcp_export = mcp_actions.add_parser(
        "export", help="Write the paper-server project (code, deployment guide, templates) to a directory",
    )
    mcp_export.add_argument("directory", type=Path, help="New directory, or an earlier export to refresh")
    mcp_export.add_argument("--no-lock", action="store_true", help="Skip `uv lock` in the exported project")
    args = parser.parse_args(argv)
    if args.command == "daily":
        if args.quota and not args.extra:
            parser.error("--quota needs --extra")
        if args.topic and not args.quota:
            parser.error("--topic needs --quota interest.<venue>=N")
    if args.command == "mcp":
        from paperglean.paper_server_export import export

        try:
            _print_json(export(args.directory, lock=not args.no_lock))
        except (ValueError, OSError) as exc:
            print(f"paperglean: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.command == "openreview-login":
        from paperglean.config import load_openreview_credentials
        from paperglean.papers.openreview_auth import OpenReviewAuthError, login_and_cache

        try:
            expiry = login_and_cache(load_openreview_credentials())
        except OpenReviewAuthError as error:
            print(error, file=sys.stderr)
            return 1
        print(f"OpenReview login complete. Cached access token expires {expiry:%Y-%m-%d %H:%M UTC}.")
        return 0
    from paperglean.config import load_settings
    from paperglean.profile import load_profile
    from paperglean.store.db import Database
    from httpx import HTTPError

    root = REPO_ROOT
    try:
        from paperglean.sources import registry

        # Load plugin files and installed plugin packages before settings validate ids, fetch order and env.
        registry.load_plugins()
        if args.command == "paper":
            return paper_cli.run(args)
        if args.command == "user":
            from paperglean.users import add_user, list_users

            _print_json(add_user(args.id) if args.user_action == "add" else list_users())
            return 0
        paths = user_paths(args.user)
        profile_path = paths.profile
        try:
            settings = load_settings(credentials=args.command not in {"web", "cards", "deep-read"}, paths=paths)
        except ValueError as exc:
            if args.command == "check":
                from paperglean.check import report_plugins

                report_plugins()
                print(f"FAIL Settings — {exc}", flush=True)
                return 1
            raise
        if args.command == "web":
            from paperglean.web import open_web

            open_web(settings.web_port, paths, day=args.date, unread=args.unread)
            return 0
        if args.command == "schedule":
            from paperglean.schedule import schedule_action

            profile = load_profile(profile_path, settings.gate) if args.action == "install" or profile_path.exists() else None
            _print_json(schedule_action(args.action, root, profile.schedule if profile else None, paths=paths))
            return 0
        with Database(paths.db) as db:
            if args.command == "check":
                from paperglean.check import run_check

                return 0 if run_check(db, settings, paths, root) else 1
            return _run_command(args, db, settings, paths)
    except (RuntimeError, ValueError, OSError, OverflowError, HTTPError) as exc:
        print(f"paperglean: {exc}", file=sys.stderr)
        return 1


def _run_command(args, db, settings, paths: UserPaths) -> int:
    from paperglean.cards import local_date
    from paperglean.profile import load_profile

    command = args.command
    if command == "ingest":
        from paperglean.embed import create_embedding_client
        from paperglean.models import Bucket
        from paperglean.sources.ingest import ingest, venue_spec

        spec = venue_spec(args.id, year=args.year, since=args.since)
        # A feed reads the profile for arXiv's categories; without a profile it uses the defaults.
        feed = spec.bucket == Bucket.FEED
        profile = load_profile(paths.profile, settings.gate) if feed and paths.profile.exists() else None
        client = None if args.dry_run else create_embedding_client(settings)
        _print_json(ingest(db, settings, client, args.id, today=date.today(), year=args.year, since=args.since,
                           limit=args.limit, dry_run=args.dry_run, profile=profile))
        return 0
    if command == "gate-status":
        from paperglean.discovery import discovery_report
        from paperglean.gate import explore_auc, gate_status

        passed_over = settings.discovery.passed_over_weight > 0
        _print_json({
            "topics": gate_status(paths.gate_dir),
            "explore_feedback": explore_auc(db, passed_over=passed_over),
            "discovery": discovery_report(db, passed_over=passed_over),
        })
        return 0

    profile_path = paths.profile
    # `status`, and a draft preview during seed research, also work before the profile exists.
    optional = command == "status" or (command == "discover" and args.draft is not None)
    profile = load_profile(profile_path, settings.gate) if not optional or profile_path.exists() else None
    today = local_date(profile) if profile else date.today()
    if command == "daily":
        from paperglean.daily import run_daily
        from paperglean.embed import create_embedding_client
        from paperglean.select import round_quota

        quota = round_quota(args.quota, args.topic, profile) if args.quota else None

        if not args.force and not args.extra and db.daily_completed(today):
            print(f"Daily already completed for {today}.")
            return 0
        stats = run_daily(
            db, settings, profile, create_embedding_client(settings), today,
            force=args.force, extra=args.extra, gate_dir=paths.gate_dir, quota=quota,
        )
        if stats is None:
            print(f"Daily already completed for {today}.")
        else:
            _print_json(stats)
    elif command == "cards":
        from paperglean.cards import read_cards

        _print_json(read_cards(db, profile, args.date or today, unread=args.unread))
    elif command == "deep-read":
        from paperglean.deep_read import list_deep_reads
        from paperglean.feedback import mark_deep_done

        if args.deep_action == "done":
            _print_json(mark_deep_done(db, args.ref))
        else:
            _print_json(list_deep_reads(db, profile, args.date, user_id=paths.user_id, skills=settings.deep_read))
    elif command == "insights":
        from paperglean.feedback import write_feedback
        from paperglean.insights import insight_report, withheld_report

        if args.insight_action == "list":
            _print_json(insight_report(db, profile, args.topic))
        elif args.insight_action == "withheld":
            _print_json(withheld_report(db, run_date=args.date, topic_id=args.topic))
        else:
            _print_json(write_feedback(db, args.ref, seen_enough="" if args.undo else args.scope))
    elif command == "quality-review":
        from paperglean.review import quality_review

        _print_json(quality_review(db, settings, profile))
    elif command == "discover" and args.draft is not None:
        from functools import partial

        from paperglean.embed import create_embedding_client
        from paperglean.gate import load_models
        from paperglean.papers.resolve import resolve as resolve_seed
        from paperglean.profile import load_draft_topic
        from paperglean.topic_preview import preview_topic

        resolver = partial(
            resolve_seed, s2_api_key=settings.env.get("S2_API_KEY"),
            openalex_api_key=settings.env.get("OPENALEX_API_KEY"), seed=True,
        )
        _print_json(preview_topic(
            db, settings, profile, load_draft_topic(args.draft, settings.gate), resolve_seed=resolver,
            client=create_embedding_client(settings), models=load_models(paths.gate_dir),
        ))
    elif command == "discover":
        from paperglean.discovery import discover

        _print_json(discover(
            db, settings, profile, label=not args.no_llm, today=today, gate_dir=paths.gate_dir,
            themes_path=paths.topic_themes,
        ))
    elif command == "status":
        from paperglean.review import status_report

        _print_json(status_report(db, today, paths.gate_dir, profile=profile))
    return 0
