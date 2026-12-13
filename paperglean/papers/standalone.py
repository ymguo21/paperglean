"""Run the paper tools on their own as paper-server: an MCP service with its own settings and state.

`paperglean mcp export` copies this package as `paper_server`; this module is its command line.
Settings come from `.env` in the server directory (PAPER_SERVER_HOME, default: the working
directory), including PAPER_FETCH_ORDER_ML and PAPER_FETCH_ORDER_AI4BIO (comma-separated full-text
fetchers each route tries, in order) and PAPER_SEARCH_SOURCES (comma-separated search sources to offer, the default first); plugins
(full-text fetchers and search sources) in `plugins/*.py` are imported at startup, then the modules
installed distributions name in the `paper_server.plugins` entry-point group; variables those
plugins declare (`env=`) are read from the environment or `.env` like the built-in keys; and state
(pacing locks, the OpenReview token, the fetch cache) lives in `state/`.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import dotenv_values

from . import host
from .config import DEFAULT_FETCH_ROUTES, DEFAULT_PDF, DEFAULT_SEARCH_SOURCES, ROUTES, PaperSettings, load_env
from .plugins import PluginError, declared_env, load_all, loaded_plugins

LOGIN_COMMAND = "Run `paper-server openreview-login` in a terminal on the server."
LOCAL_HOSTS = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
CHECK_REF = "arxiv:1706.03762"  # a stable, openly available paper with figures
PLUGIN_PACKAGE = "paper_server_plugins"
ENTRY_POINT_GROUP = "paper_server.plugins"


def server_home() -> Path:
    return Path(os.environ.get("PAPER_SERVER_HOME") or Path.cwd()).expanduser().resolve()


def _configure(home: Path) -> None:
    state = home / "state"
    state.mkdir(parents=True, exist_ok=True)
    host.configure(host.Host(
        state_dir=lambda: state, login_command=LOGIN_COMMAND, search_setting="PAPER_SEARCH_SOURCES in .env",
    ))


def load_server_plugins(home: Path) -> list[PluginError]:
    """Import plugins from `plugins/*.py` in the server directory, then installed entry points.

    A broken plugin is skipped and reported.
    """
    return load_all(home / "plugins", package=PLUGIN_PACKAGE, group=ENTRY_POINT_GROUP)


def _plugin_report(env: dict[str, str]) -> list[dict]:
    """Each loaded plugin with what it registered and the declared variables it lacks (names only)."""
    report = []
    for plugin in loaded_plugins():
        entries = plugin.registrations()
        declared = [name for entry in entries for name in entry.env]
        report.append({
            "origin": plugin.origin,
            "registered": [f"{entry.kind} {entry.name}" for entry in entries],
            "missing_env": sorted({name for name in declared if name not in env}),
            **({"error": plugin.error} if plugin.error else {}),
        })
    return report


def _option(home: Path, name: str, default: str) -> str:
    dotenv = dotenv_values(home / ".env", interpolate=False) if (home / ".env").is_file() else {}
    return os.environ.get(name) or dotenv.get(name) or default


def fetch_routes(home: Path) -> dict[str, tuple[str, ...]]:
    """Each route's full-text fetchers, from PAPER_FETCH_ORDER_ML and PAPER_FETCH_ORDER_AI4BIO (comma-separated).

    A route whose variable is unset or empty keeps its default order.
    """
    from .fetchers import validate_order

    if _option(home, "PAPER_FETCH_ORDER", "").strip():
        raise ValueError("PAPER_FETCH_ORDER: replaced by PAPER_FETCH_ORDER_ML and PAPER_FETCH_ORDER_AI4BIO; "
                         "see .env.example")
    routes = {}
    for route in ROUTES:
        name = f"PAPER_FETCH_ORDER_{route.upper()}"
        value = _option(home, name, "")
        try:
            routes[route] = (
                validate_order([item.strip() for item in value.split(",")]) if value.strip()
                else DEFAULT_FETCH_ROUTES[route]
            )
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from None
    return routes


def search_sources(home: Path) -> tuple[str, ...]:
    """The search sources to offer, from PAPER_SEARCH_SOURCES (comma-separated), else the default list."""
    from .search_sources import validate_sources

    value = _option(home, "PAPER_SEARCH_SOURCES", "")
    if not value.strip():
        return DEFAULT_SEARCH_SOURCES
    try:
        return validate_sources([name.strip() for name in value.split(",")])
    except ValueError as exc:
        raise ValueError(f"PAPER_SEARCH_SOURCES: {exc}") from None


def _settings(home: Path) -> PaperSettings:
    return PaperSettings(
        pdf=DEFAULT_PDF, env=load_env(home / ".env"), fetch_routes=fetch_routes(home),
        search_sources=search_sources(home),
    )


def _server(home: Path):
    from .mcp_server import build_server
    from .service import PaperService

    settings = _settings(home)
    return build_server(PaperService(lambda refs: settings), settings=settings)


def _serve(home: Path, args: argparse.Namespace) -> int:
    from mcp.server.transport_security import TransportSecuritySettings

    server = _server(home)
    if args.stdio:
        server.run("stdio")
        return 0
    host_name = args.host or _option(home, "PAPER_SERVER_HOST", "127.0.0.1")
    port = int(args.port or _option(home, "PAPER_SERVER_PORT", "8765"))
    path = args.path or _option(home, "PAPER_SERVER_PATH", "/mcp")
    allowed = args.allowed_hosts or [
        value.strip() for value in _option(home, "PAPER_SERVER_ALLOWED_HOSTS", "").split(",") if value.strip()
    ]
    security = None
    if allowed:
        hosts = [*LOCAL_HOSTS, *allowed]
        security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=hosts,
            allowed_origins=[f"{scheme}://{value}" for value in hosts for scheme in ("http", "https")],
        )
    server.run("streamable-http", host=host_name, port=port, streamable_http_path=path, transport_security=security)
    return 0


def _check(home: Path, args: argparse.Namespace) -> int:
    """Run the same tools a client calls: show, fetch one part, and read one figure page."""
    import anyio

    errors = load_server_plugins(home)
    env = load_env(home / ".env")
    report = {
        "home": str(home),
        "keys": {key: key in env for key in ("S2_API_KEY", "OPENALEX_API_KEY", "OPENREVIEW_USERNAME", *declared_env())},
        "fetch_routes": {route: list(order) for route, order in fetch_routes(home).items()},
        "search_sources": list(search_sources(home)),
        "plugins": _plugin_report(env),
        "plugin_errors": [str(error) for error in errors],
        "ref": args.ref,
        "route": args.route,
    }
    server = _server(home)

    def call(name: str, arguments: dict):
        return anyio.run(server.call_tool, name, arguments)

    ok = not report["plugin_errors"]
    try:
        shown = json.loads(call("show", {"ref": args.ref}).content[0].text)
        report["show"] = {"title": shown.get("title"), "notices": shown.get("notices")}
        fetched = call("fetch", {"ref": args.ref, "route": args.route, "refresh": True})
        summary = json.loads(fetched.content[0].text)
        report["fetch"] = {key: summary.get(key) for key in ("text_source", "figure_source", "total_chars", "failures")}
        report["fetch"]["sections"] = len(summary.get("outline") or [])
        figures = summary.get("figures") or []
        report["fetch"]["figures"] = len(figures)
        if figures:
            page = figures[0]["page"]
            images = [block for block in call("fetch", {"ref": args.ref, "route": args.route, "pages": [page]}).content
                      if block.type == "image"]
            report["figure_page"] = {"page": page, "returned": len(images) == 1}
            ok = ok and len(images) == 1
        ok = ok and bool(summary.get("total_chars"))
    except Exception as exc:  # report every failure as the check result
        report["error"] = f"{type(exc).__name__}: {exc}"
        ok = False
    report["ok"] = ok
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if ok else 1


def _login(home: Path, args: argparse.Namespace) -> int:
    from .openreview_auth import OpenReviewAuthError, login_and_cache

    try:
        expiry = login_and_cache(load_env(home / ".env"))
    except OpenReviewAuthError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"OpenReview login complete. Cached access token expires {expiry:%Y-%m-%d %H:%M UTC}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="paper-server", description="MCP server for finding and reading papers")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Serve the paper tools over Streamable HTTP (or stdio)")
    serve.add_argument("--stdio", action="store_true", help="Serve over stdio instead of HTTP")
    serve.add_argument("--host", help="Bind address (env PAPER_SERVER_HOST, default 127.0.0.1)")
    serve.add_argument("--port", type=int, help="Port (env PAPER_SERVER_PORT, default 8765)")
    serve.add_argument("--path", help="Endpoint path (env PAPER_SERVER_PATH, default /mcp)")
    serve.add_argument("--allowed-host", dest="allowed_hosts", action="append", default=[], metavar="HOST",
                       help="Host header a reverse proxy sends (env PAPER_SERVER_ALLOWED_HOSTS, comma-separated)")
    check = commands.add_parser("check", help="Look up, fetch and read a figure page of a known paper")
    check.add_argument("ref", nargs="?", default=CHECK_REF, help=f"Paper reference (default {CHECK_REF})")
    check.add_argument("--route", choices=ROUTES, default="ml",
                       help="The full-text route for the paper: ml (the default, for the default paper) or ai4bio")
    commands.add_parser("openreview-login", help="Sign in to OpenReview with 2FA and cache a refreshable token")
    args = parser.parse_args(argv)

    home = server_home()
    _configure(home)
    if args.command in {"serve", "check"}:
        errors = load_server_plugins(home)
        for error in errors:
            print(f"paper-server: plugin {error.source} failed to load: {error.message}", file=sys.stderr)
        try:
            fetch_routes(home)
            search_sources(home)
        except ValueError as error:
            print(f"paper-server: {error}", file=sys.stderr)
            return 2
    return {"serve": _serve, "check": _check, "openreview-login": _login}[args.command](home, args)


if __name__ == "__main__":
    sys.exit(main())
