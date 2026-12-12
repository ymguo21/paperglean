"""Argument parsing and dispatch for the paper command group."""

import argparse
import json
import re
from pathlib import Path

from paperglean.paper_tools import paper_service
from paperglean.papers import sections
from paperglean.papers.config import ROUTE_PAPERS, ROUTES
from paperglean.papers.listing import print_record, print_results, record_dict, review_status
from paperglean.papers.refs import ACCEPTED_REFS, parse_ref
from paperglean.papers.service import SORTS

# Claude Code shortens Bash output past 30,000 characters, so printed sections stop before that.
PRINT_CHARS = 25_000

_ACTIONS = {
    "search": "Search one source for papers by keywords",
    "show": "Read a paper's full bibliographic record",
    "citations": "List papers that cite this paper",
    "references": "List papers cited by this paper",
    "similar": "Find papers from positive and negative examples",
    "fetch": "Save full text, its outline and rendered PDF figure pages",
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
            command.add_argument("source", metavar="SOURCE",
                                 help="A source listed in search.sources in settings.yaml "
                                      "(`paperglean check` shows the list)")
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
            command.add_argument(
                "--route", choices=ROUTES, required=True,
                help=f"The full-text route: ml for {ROUTE_PAPERS['ml']}; ai4bio for {ROUTE_PAPERS['ai4bio']}. "
                     "Settings (fulltext.ml, fulltext.ai4bio) list each route's fetchers",
            )
            command.add_argument("--out", metavar="DIR", type=Path, help="Output directory (default: temp/paperglean/ID)")
            command.add_argument("--via", metavar="NAME", action="append",
                                 help="Use only this full-text fetcher; repeat to try several in order "
                                      "(default: the route's fetchers in settings)")
            command.add_argument("--sections", metavar="ID", nargs="+",
                                 help="Print these sections: outline ids (3, B.1), ranges (2..5), part ids "
                                      f"(B.2#2) or main, up to {PRINT_CHARS:,} characters. With --out naming a "
                                      "directory that already holds a fetched copy, read that copy instead of "
                                      "downloading again")
        if name in {"search", "similar", "citations", "references"}:
            default_sort = "citations" if name in {"citations", "references"} else "relevance"
            pool = 1000 if name in {"citations", "references"} else 100
            command.add_argument("--since", type=_since, metavar="YYYY", help="Keep papers from this year onward")
            command.add_argument("--sort", choices=SORTS, default=default_sort,
                                 help=f"Re-sort up to {pool} source hits locally, not globally (default: {default_sort})")
            command.add_argument("--limit", type=_limit, metavar="N", default=10, help="Return 1–100 results (default: 10)")


def _json(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def run(args: argparse.Namespace) -> int:
    action = args.paper_action
    service = paper_service(args.user)
    common = {}
    if action in {"search", "similar", "citations", "references"}:
        common = {"since": args.since, "sort": args.sort, "limit": args.limit}

    if action == "show":
        shown, _ = service.show(parse_ref(args.ref))
        _json({**shown.data, "notices": shown.notices}) if args.json else print_record(shown.data, shown.notices)
        return 0
    if action == "fetch":
        return _fetch(service, args)
    if action == "search":
        listing = service.search(args.source, args.keywords, **common)
    elif action == "similar":
        listing = service.similar(
            [parse_ref(value) for value in args.refs], [parse_ref(value) for value in args.negative], **common,
        )
    else:
        listing = service.related(parse_ref(args.ref), action, **common)
    if args.json:
        _json({"results": [record_dict(record) for record in listing.results], "notices": listing.notices})
    else:
        print_results(listing.results, listing.notices)
    return 0


def _fetch(service, args: argparse.Namespace) -> int:
    out = args.out
    if args.sections and out and (out / "paper.md").is_file() and (out / "meta.json").is_file():
        destination = out.resolve()
    else:
        destination, _ = service.fetch(parse_ref(args.ref), out, route=args.route, via=args.via)
    text = (destination / "paper.md").read_text(encoding="utf-8")
    meta = json.loads((destination / "meta.json").read_text(encoding="utf-8"))
    outline = sections.outline(text, title=meta.get("title") or "")
    if args.sections:
        selection = sections.read(outline, args.sections, PRINT_CHARS)
        if args.json:
            _json({"directory": str(destination), "sections": selection.sections,
                   "next_sections": selection.next_sections, "text": selection.text})
        else:
            print(f"{destination}\nSections: {' '.join(selection.sections) or '(none fit)'}\n")
            print(selection.text.rstrip())
            if selection.next_sections:
                print(f"\nNext sections: {' '.join(selection.next_sections)}")
        return 0
    data = outline.to_dict()
    if args.json:
        _json({"directory": str(destination), "status": review_status(meta), "outline": data})
        return 0
    print(destination)
    print(f"Title: {meta.get('title')}")
    print(f"Status: {review_status(meta)}" + (f" ({meta['decision']})" if meta.get("decision") else ""))
    version = f", {meta['text_version']} version" if meta.get("text_version") else ""
    print(f"Text: {meta.get('text_source')}{version} (route {meta.get('route')}), {data['chars']:,} characters "
          f"(~{data['tokens']:,} tokens)")
    print("\nOutline (outline.json; lines count from 1, inclusive):")
    width = max((len(section.id) + 2 * (section.level - 1) for section in outline.sections), default=2)
    for section in outline.sections:
        entry = outline.entry(section)
        label = "  " * (section.level - 1) + section.id
        lines = f"{entry['lines'][0]}-{entry['lines'][1]}"
        print(f"  {label:<{width}}  {section.kind:<10} {lines:>11}  {entry['chars']:>7,}  {section.title}")
    ranges = ", ".join(f"{start}-{end}" for start, end in data["main_lines"])
    print(f"\nMain text (front matter through the conclusion): lines {ranges or 'none'}, "
          f"{data['main_chars']:,} characters")
    return 0
