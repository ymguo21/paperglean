"""Argument parsing and dispatch for the paper command group."""

import argparse
import json
import re
from pathlib import Path

from paperglean.paper_tools import paper_service
from paperglean.papers import search_sources
from paperglean.papers.listing import print_record, print_results, record_dict
from paperglean.papers.refs import ACCEPTED_REFS, parse_ref
from paperglean.papers.service import SORTS

_ACTIONS = {
    "search": "Search one source for papers by keywords",
    "show": "Read a paper's full bibliographic record",
    "citations": "List papers that cite this paper",
    "references": "List papers cited by this paper",
    "similar": "Find papers from positive and negative examples",
    "fetch": "Save full text and render PDF figure pages",
}


class _Sources:
    """The registered search sources as argparse choices, read after plugins load.

    The parser is built before PaperGlean loads plugins, so the names are looked up only when
    argparse checks a value or prints help, and plugins are loaded first.
    """

    @staticmethod
    def _names() -> tuple[str, ...]:
        from paperglean.sources import registry

        registry.load_plugins()
        return search_sources.registered_sources()

    def __contains__(self, name: object) -> bool:
        return name in self._names()

    def __iter__(self):
        return iter(self._names())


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
            command.add_argument("source", choices=_Sources(), metavar="SOURCE",
                                 help="One of the registered sources: %(choices)s")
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
            command.add_argument("--via", metavar="NAME", action="append",
                                 help="Use only this full-text fetcher; repeat to try several in order "
                                      "(default: fulltext.order in settings)")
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
        destination, _ = service.fetch(parse_ref(args.ref), args.out, via=args.via)
        _json({"directory": str(destination)}) if args.json else print(destination)
        return 0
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
