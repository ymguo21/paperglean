"""Run the paper tools on their own as paper-server: an MCP service with its own settings and state.

`paperglean mcp export` copies this package as `paper_server`; this module is its command line.
Settings come from `.env` in the server directory (PAPER_SERVER_HOME, default: the working
directory), and state (pacing locks, the OpenReview token, the fetch cache) lives in `state/`.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import dotenv_values

from . import host
from .config import DEFAULT_PDF, PaperSettings, load_env

LOGIN_COMMAND = "Run `paper-server openreview-login` in a terminal on the server."
LOCAL_HOSTS = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
CHECK_REF = "arxiv:1706.03762"  # a stable, openly available paper with figures


def server_home() -> Path:
    return Path(os.environ.get("PAPER_SERVER_HOME") or Path.cwd()).expanduser().resolve()


def _configure(home: Path) -> None:
    state = home / "state"
    state.mkdir(parents=True, exist_ok=True)
    host.configure(host.Host(state_dir=lambda: state, login_command=LOGIN_COMMAND))


def _option(home: Path, name: str, default: str) -> str:
    dotenv = dotenv_values(home / ".env", interpolate=False) if (home / ".env").is_file() else {}
    return os.environ.get(name) or dotenv.get(name) or default


def _service(home: Path):
    from .service import PaperService

    settings = PaperSettings(pdf=DEFAULT_PDF, env=load_env(home / ".env"))
    return PaperService(lambda refs: settings)


def _serve(home: Path, args: argparse.Namespace) -> int:
    from mcp.server.transport_security import TransportSecuritySettings

    from .mcp_server import build_server

    server = build_server(_service(home))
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

    from .mcp_server import build_server

    env = load_env(home / ".env")
    report = {
        "home": str(home),
        "keys": {key: key in env for key in ("S2_API_KEY", "NCBI_API_KEY", "OPENREVIEW_USERNAME")},
        "ref": args.ref,
    }
    server = build_server(_service(home))

    def call(name: str, arguments: dict):
        return anyio.run(server.call_tool, name, arguments)

    ok = True
    try:
        shown = json.loads(call("show", {"ref": args.ref}).content[0].text)
        report["show"] = {"title": shown.get("title"), "notices": shown.get("notices")}
        fetched = call("fetch", {"ref": args.ref, "max_chars": 500, "refresh": True})
        summary = json.loads(fetched.content[0].text)
        report["fetch"] = {key: summary.get(key) for key in ("text_source", "figure_source", "total_chars", "failures")}
        figures = summary.get("figures") or []
        report["fetch"]["figures"] = len(figures)
        if figures:
            page = figures[0]["page"]
            images = [block for block in call("fetch", {"ref": args.ref, "pages": [page]}).content if block.type == "image"]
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
    commands.add_parser("openreview-login", help="Sign in to OpenReview with 2FA and cache a refreshable token")
    args = parser.parse_args(argv)

    home = server_home()
    _configure(home)
    return {"serve": _serve, "check": _check, "openreview-login": _login}[args.command](home, args)


if __name__ == "__main__":
    sys.exit(main())
