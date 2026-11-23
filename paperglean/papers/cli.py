"""Argument parsing and dispatch for the paper command group."""

import argparse
import json
import os
import re
import sqlite3
from functools import partial
from pathlib import Path

from paperglean.config import load_settings
from paperglean.papers import arxiv, openreview, pubmed, resolve, s2
from paperglean.papers.errors import SourceError
from paperglean.papers.listing import listed, print_record, print_results, record_dict
from paperglean.papers.refs import ACCEPTED_REFS, Ref, parse_ref
from paperglean.paths import paperglean_home, user_ids, user_paths

_ACTIONS = {
    "search": "Search one source for papers by keywords",
    "show": "Read a paper's full bibliographic record",
    "citations": "List papers that cite this paper",
    "references": "List papers cited by this paper",
    "similar": "Find papers from positive and negative examples",
    "fetch": "Save full text and render PDF figure pages",
}


def _since(value: str) -> int:
    if not re.fullmatch(r"[0-9]{4}", value) or value == "0000":
        raise argparse.ArgumentTypeError("use a year in YYYY format")
    return int(value)


def _limit(value: str) -> int:
    number = int(value)
    if not 1 <= number <= 100:
        raise argparse.ArgumentTypeError("limit must be between 1 and 100")
    return number


def add_arguments(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="paper_action", required=True)
    for name, help_text in _ACTIONS.items():
        command = actions.add_parser(name, help=help_text, description=help_text)
        command.add_argument("--json", action="store_true", help="Print JSON")
        if name == "search":
            command.add_argument("source", choices=("arxiv", "openreview", "s2", "pubmed"))
            command.add_argument("keywords", help="Plain keywords, quoted as one shell argument")
        elif name == "similar":
            command.add_argument("refs", metavar="REF", nargs="+", help="Positive paper references")
            command.add_argument("--not", dest="negative", metavar="REF", nargs="+", action="extend", default=[],
                                 help="Negative paper references")
        else:
            command.add_argument("ref", metavar="REF", help="Paper reference")
        if name != "search":
            command.epilog = f"Accepted refs: {ACCEPTED_REFS}."
        if name == "fetch":
            command.add_argument("--out", metavar="DIR", type=Path, help="Output directory (default: temp/paperglean/ID)")
        if name in {"search", "similar", "citations", "references"}:
            default_sort = "citations" if name in {"citations", "references"} else "relevance"
            pool = 1000 if name in {"citations", "references"} else 100
            command.add_argument("--since", type=_since, metavar="YYYY", help="Keep papers from this year onward")
            command.add_argument("--sort", choices=("relevance", "date", "citations"), default=default_sort,
                                 help=f"Re-sort up to {pool} source hits locally, not globally (default: {default_sort})")
            command.add_argument("--limit", type=_limit, metavar="N", default=10, help="Return 1–100 results (default: 10)")


def _settings(user: str | None, refs: list[Ref]):
    if user is not None or os.environ.get("PAPERGLEAN_USER") is not None or any(ref.kind == "card" for ref in refs):
        return load_settings(paths=user_paths(user))
    if len(user_ids(paperglean_home())) == 1:
        return load_settings(paths=user_paths())
    return load_settings(shared_only=True)


def _json(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def run(args: argparse.Namespace) -> int:
    action = args.paper_action
    positives = [parse_ref(value) for value in args.refs] if action == "similar" else []
    negatives = [parse_ref(value) for value in args.negative] if action == "similar" else []
    ref = parse_ref(args.ref) if hasattr(args, "ref") else None
    settings = _settings(args.user, [ref] if ref else positives + negatives)
    interval = settings.arxiv["request_interval_seconds"]
    s2_key = settings.env.get("S2_API_KEY")
    ncbi_key = settings.env.get("NCBI_API_KEY")
    resolve_ref = partial(
        resolve.resolve, request_interval_seconds=interval, s2_api_key=s2_key,
        ncbi_api_key=ncbi_key, user=args.user,
    )

    def resolve_record(reference):
        try:
            record = resolve_ref(reference)
        except sqlite3.Error:
            raise ValueError(f"Could not read paper card {reference.value}") from None
        if record is None:
            raise ValueError(f"No paper found for {reference.kind}:{reference.value}")
        return record

    def semantic_id(reference):
        if identifier := s2.graph_id(reference):
            return identifier
        record = resolve_record(reference)
        if identifier := s2.record_id(record):
            return identifier
        if match := s2.lookup_title(record.title, s2_key, for_seed=False):
            return match.s2_id
        raise ValueError(f"No Semantic Scholar ID found for {record.title}")

    if action in {"show", "fetch"}:
        record = resolve_record(ref)
        notices = []
        metadata_failures = {}
        try:
            record = s2.enrich([record], s2_key)[0]
        except SourceError as exc:
            if action == "show":
                notices.append(f"Citation counts unavailable ({exc})")
        if record.openreview_id:
            try:
                record = openreview.add_rating(record)
            except SourceError as exc:
                if action == "show":
                    notices.append(f"OpenReview rating unavailable ({exc})")
                else:
                    metadata_failures["openreview_rating"] = str(exc)
        data = record_dict(record)
        if action == "show":
            _json({**data, "notices": notices}) if args.json else print_record(data, notices)
        else:
            from paperglean.papers.fulltext import fetch

            destination = fetch(record, data, settings, args.out, metadata_failures=metadata_failures)
            _json({"directory": str(destination)}) if args.json else print(destination)
        return 0

    if action == "search":
        if not args.keywords.strip():
            raise ValueError("Pass at least one keyword")
        search = {
            "arxiv": lambda: arxiv.search(args.keywords, args.since, interval),
            "openreview": lambda: openreview.search(args.keywords),
            "s2": lambda: s2.search(args.keywords, args.since, s2_key),
            "pubmed": lambda: pubmed.search(args.keywords, args.since, ncbi_key),
        }
        records = search[args.source]()
    elif action == "similar":
        records = s2.similar(
            list(dict.fromkeys(map(semantic_id, positives))),
            list(dict.fromkeys(map(semantic_id, negatives))),
            s2_key,
        )
    else:
        records = s2.related(semantic_id(ref), action, s2_key)
    results, notices = listed(
        records, since=args.since, sort=args.sort, limit=args.limit, api_key=s2_key,
    )
    if args.json:
        _json({"results": [record_dict(record) for record in results], "notices": notices})
    else:
        print_results(results, notices)
    return 0
