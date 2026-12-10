"""Serve the local Cards and Map pages."""

import http.client
import json
import os
import re
import secrets
import sqlite3
import subprocess
import sys
import time
import webbrowser
from contextlib import closing
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlencode, urlsplit

from paperglean.cards import local_date, read_card_dates, read_cards
from paperglean.config import ConfigError, load_settings
from paperglean.feedback import CardNotFound, write_feedback
from paperglean.gate_settings import GateSettings
from paperglean.map_view import MapCache, MapNotFound
from paperglean.paths import RESOURCES, UserPaths, user_paths
from paperglean.profile import load_profile
from paperglean.sources import registry
from paperglean.store.db import Database
from paperglean.summary import read_summary

HOST = "127.0.0.1"
IDLE_SECONDS = 60 * 60
HEALTH_PATH = "/api/health"
# The Cards and Map pages. `/` is kept for a reader's intro page; until there is one it sends the reader to Cards.
CARDS_PAGE = "/card"
PAGES = {CARDS_PAGE, "/map"}
STATIC = {
    CARDS_PAGE: ("cards.html", "text/html; charset=utf-8"),
    "/cards.css": ("cards.css", "text/css; charset=utf-8"),
    "/cards.js": ("cards.js", "text/javascript; charset=utf-8"),
    "/map": ("map.html", "text/html; charset=utf-8"),
    "/map.css": ("map.css", "text/css; charset=utf-8"),
    "/map.js": ("map.js", "text/javascript; charset=utf-8"),
    "/theme.js": ("theme.js", "text/javascript; charset=utf-8"),
    "/theme-init.js": ("theme-init.js", "text/javascript; charset=utf-8"),
}
MAP_ROUTES = {"/api/map", "/api/map/topic", "/api/map/cluster"}
MAP_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
CLUSTER_ID = re.compile(r"[1-9][0-9]{0,18}")


class CardServer(ThreadingHTTPServer):
    def __init__(self, port: int, paths: UserPaths, gate: GateSettings, *, clock=time.monotonic):
        self.user_id = paths.user_id
        self.db_path = paths.db.resolve()
        self.profile_path = paths.profile
        self.gate_dir = paths.gate_dir
        self.gate = gate
        load_profile(self.profile_path, gate)
        self.map_cache = MapCache(paths)
        self.token = secrets.token_urlsafe(32)
        self.clock = clock
        self.last_request = clock()
        self.activity_lock = Lock()
        super().__init__((HOST, port), CardHandler)
        self.allowed_hosts = {f"{host}:{self.server_port}" for host in (HOST, "localhost")}

    def touch(self) -> None:
        with self.activity_lock:
            self.last_request = self.clock()

    def get_request(self):
        request = super().get_request()
        self.touch()
        return request

    def serve_until_idle(self) -> None:
        while True:
            with self.activity_lock:
                remaining = IDLE_SECONDS - (self.clock() - self.last_request)
            if remaining <= 0:
                return
            self.timeout = remaining
            self.handle_request()


class CardHandler(BaseHTTPRequestHandler):
    server: CardServer
    timeout = 5

    def _reply(self, status: int, body: bytes, media_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
            "base-uri 'none'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def _redirect(self, location: str) -> None:
        self.send_response(302)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()

    def _json(self, status: int, payload: object) -> None:
        self._reply(status, json.dumps(payload, ensure_ascii=False).encode(), "application/json")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def _header(self, name: str) -> str:
        values = self.headers.get_all(name, [])
        return values[0] if len(values) == 1 else ""

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        if self._header("Host") not in self.server.allowed_hosts:
            self._error(403, "Use the local PaperGlean address")
            return False
        return True

    def _request_url(self):
        target = urlsplit(self.path)
        if target.netloc or target.scheme or target.fragment:
            raise ValueError("Use a local request path")
        return target

    def _cards(self, query: str) -> dict:
        params = parse_qs(query, keep_blank_values=True)
        unread = params == {"unread": ["1"]}
        day = None
        if params and not unread:
            if params.keys() != {"date"} or len(params["date"]) != 1:
                raise ValueError("Use date=YYYY-MM-DD or unread=1")
            value = params["date"][0]
            day = date.fromisoformat(value)
            if day.isoformat() != value:
                raise ValueError("Use a date in YYYY-MM-DD format")
        profile = load_profile(self.server.profile_path, self.server.gate)
        with Database(self.server.db_path) as db:
            return read_cards(db, profile, day or local_date(profile), unread=unread)

    def _language(self) -> str:
        """The profile's `output_language`, for the page's few translated labels; English if the profile fails."""
        try:
            return load_profile(self.server.profile_path, self.server.gate).output_language
        except (ConfigError, OSError):
            return "en"

    def _map(self, path: str, query: str) -> dict:
        params = parse_qs(query, keep_blank_values=True, strict_parsing=True, errors="strict")
        required = {"id"} if path != "/api/map" else set()
        allowed = required if path == "/api/map/topic" else required | {"venue"}
        if not required <= params.keys() <= allowed or any(len(values) != 1 for values in params.values()):
            raise ValueError("Provide one id for a Topic or Cluster, and an optional Explore venue")
        key = params["id"][0] if "id" in params else None
        venue = params["venue"][0] if "venue" in params else None
        if venue is not None and registry.VENUE_ID.fullmatch(venue) is None:
            raise ValueError("Invalid Explore venue id")
        if path == "/api/map/cluster":
            if CLUSTER_ID.fullmatch(key) is None:
                raise ValueError("Use a positive integer Cluster id")
            key = int(key)
        elif key is not None and MAP_ID.fullmatch(key) is None:
            raise ValueError("Invalid Topic id")
        return self.server.map_cache.get(path, key, venue)

    def do_GET(self) -> None:
        try:
            target = self._request_url()
            if target.path == "/":
                self._redirect(CARDS_PAGE + (f"?{target.query}" if target.query else ""))
            elif target.path == HEALTH_PATH:
                self._json(200, {"service": "paperglean", "database": str(self.server.db_path)})
            elif target.path == "/api/cards":
                self._json(200, self._cards(target.query))
            elif target.path == "/api/dates":
                with Database(self.server.db_path) as db:
                    self._json(200, read_card_dates(db))
            elif target.path == "/api/summary":
                profile = load_profile(self.server.profile_path, self.server.gate)
                with Database(self.server.db_path) as db:
                    self._json(200, {"user_id": self.server.user_id, **read_summary(db, profile, self.server.gate_dir)})
            elif target.path in MAP_ROUTES:
                self._json(200, self._map(target.path, target.query))
            elif target.path in STATIC:
                name, media_type = STATIC[target.path]
                body = (RESOURCES / "web" / name).read_bytes()
                if target.path in PAGES:
                    body = body.replace(b"__PAPERGLEAN_TOKEN__", self.server.token.encode("ascii"))
                    body = body.replace(b"__PAPERGLEAN_LANGUAGE__", self._language().encode("ascii"))
                self._reply(200, body, media_type)
            else:
                self._error(404, "Page not found")
        except MapNotFound as exc:
            self._error(404, str(exc))
        except (ConfigError, OSError, sqlite3.Error) as exc:
            self.log_error("%s", exc)
            self._error(500, "Could not load the PaperGlean page or data")
        except ValueError as exc:
            self._error(400, str(exc))

    def _feedback_body(self) -> dict:
        try:
            length = int(self._header("Content-Length"))
            if length <= 0 or self.headers.get_all("Transfer-Encoding"):
                raise ValueError
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError
            fields = json.loads(body.decode("utf-8"))
        except (ValueError, OverflowError, RecursionError) as exc:
            raise ValueError("Send a valid JSON object") from exc
        if not isinstance(fields, dict) or not isinstance(fields.get("ref"), str):
            raise ValueError("Provide a card ref as a string")
        fields_by_type = {"interest": int, "quality": int, "note": str, "read": bool, "deep": bool, "deep_done": bool}
        for field in fields.keys() - {"ref"}:
            if field not in fields_by_type:
                raise ValueError(f"Unknown feedback field: {field!a}")
            expected = fields_by_type[field]
            if type(fields[field]) is not expected:
                raise ValueError({
                    int: f"{field} must be an integer from 1 to 5 (0 clears it)",
                    str: "note must be a string",
                    bool: f"{field} must be a boolean",
                }[expected])
        return fields

    def do_POST(self) -> None:
        origin = f"http://{self._header('Host')}"
        token = self._header("X-PaperGlean-Token")
        media_type = self._header("Content-Type").split(";", 1)[0].strip().lower()
        if (
            media_type != "application/json"
            or self._header("Origin") != origin
            or not secrets.compare_digest(token.encode("utf-8"), self.server.token.encode("ascii"))
        ):
            self._error(403, "Feedback must come from the PaperGlean page")
            return
        try:
            if self._request_url().path != "/api/feedback":
                self._error(404, "Page not found")
                return
            fields = self._feedback_body()
            with Database(self.server.db_path) as db:
                feedback = write_feedback(db, **fields)
            self._json(200, feedback)
        except CardNotFound as exc:
            self._error(404, str(exc))
        except ValueError as exc:
            self._error(400, str(exc))
        except (OSError, sqlite3.Error) as exc:
            self.log_error("%s", exc)
            self._error(500, "Could not save the feedback")


def _probe(port: int, db_path: Path) -> bool:
    occupied = f"Port {port} is in use by another service"
    with closing(http.client.HTTPConnection(HOST, port, timeout=0.5)) as connection:
        try:
            connection.request("GET", HEALTH_PATH)
            with connection.getresponse() as response:
                payload = json.loads(response.read(65536)) if response.status == 200 else None
        except ConnectionRefusedError:
            return False
        except (OSError, ValueError, http.client.HTTPException) as exc:
            raise RuntimeError(occupied) from exc
    if not isinstance(payload, dict) or payload.get("service") != "paperglean" or not payload.get("database"):
        raise RuntimeError(occupied)
    if payload["database"] != str(db_path):
        raise RuntimeError(f"Port {port} is serving a different PaperGlean database: {payload['database']}")
    return True


def _start_server(log_path: Path, paths: UserPaths) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log:
        return subprocess.Popen(
            [sys.executable, "-u", "-m", "paperglean.web"],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "PAPERGLEAN_HOME": str(paths.home), "PAPERGLEAN_USER": paths.user_id},
        )


def open_web(port: int, paths: UserPaths, *, day: date | None = None, unread: bool = False) -> None:
    db_path = paths.db.resolve()
    if not _probe(port, db_path):
        log_path = paths.logs_dir / "web.log"
        process = _start_server(log_path, paths)
        deadline = time.monotonic() + 8
        while not _probe(port, db_path):
            if process.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError(f"The local card server did not start on port {port}. See {log_path}")
            time.sleep(0.1)
    query = {"unread": "1"} if unread else {"date": day.isoformat()} if day else {}
    url = f"http://{HOST}:{port}{CARDS_PAGE}"
    if query:
        url += f"?{urlencode(query)}"
    print(url, flush=True)
    try:
        opened = webbrowser.open(url)
    except (OSError, webbrowser.Error):
        opened = False
    if not opened:
        print("Could not open a browser. Open the printed URL.", file=sys.stderr)


def main() -> None:
    registry.load_plugins()  # settings may name venues and fetchers that plugins register
    paths = user_paths()
    settings = load_settings(credentials=False, paths=paths)
    with CardServer(settings.web_port, paths, settings.gate) as server:
        server.serve_until_idle()


if __name__ == "__main__":
    main()
