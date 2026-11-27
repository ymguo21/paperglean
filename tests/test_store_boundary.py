"""Keep SQL on PaperGlean's databases inside paperglean/store/."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SCANNED = ("paperglean", "oneoff")
STORE = "paperglean/store/"
# Paths (files, or directories ending in "/") that may still run SQL themselves, with the reason.
EXCEPTIONS = {
    "paperglean/daily.py": "daily run, moved in a follow-up",
    "paperglean/daily/": "daily run, moved in a follow-up",
    "paperglean/pipeline/": "daily run, moved in a follow-up",
    "oneoff/": "repair scripts copy the SQL they need, so they keep working against the shapes they repair",
}
_EXECUTE = {"execute", "executemany", "executescript"}


def violations(source: str) -> list[tuple[int, str]]:
    """Return (line, what) for each place the source runs SQL or touches a database connection."""
    tree = ast.parse(source)
    modules = {"sqlite3"}
    connects = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.asname or alias.name for alias in node.names if alias.name == "sqlite3")
        elif isinstance(node, ast.ImportFrom) and node.module == "sqlite3":
            connects.update(alias.asname or alias.name for alias in node.names if alias.name == "connect")
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "conn":
            found.append((node.lineno, "uses a database connection (`.conn`)"))
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in _EXECUTE:
                found.append((node.lineno, f"runs SQL (`.{func.attr}()`)"))
            elif (
                isinstance(func, ast.Attribute) and func.attr == "connect"
                and isinstance(func.value, ast.Name) and func.value.id in modules
            ) or (isinstance(func, ast.Name) and func.id in connects):
                found.append((node.lineno, "opens its own SQLite connection (`sqlite3.connect()`)"))
    return sorted(found)


def _exempt(path: str) -> bool:
    return path.startswith(STORE) or any(
        path.startswith(exception) if exception.endswith("/") else path == exception for exception in EXCEPTIONS
    )


def test_sql_lives_in_the_store():
    problems = []
    for top in SCANNED:
        for file in sorted((ROOT / top).rglob("*.py")):
            path = file.relative_to(ROOT).as_posix()
            if _exempt(path):
                continue
            problems += [f"{path}:{line}: {what}" for line, what in violations(file.read_text(encoding="utf-8"))]
    assert not problems, (
        "Queries on PaperGlean's databases belong in paperglean/store/. Add or reuse a Database method there "
        "(see 'Where queries live' in docs/development/database.md) and call it instead:\n" + "\n".join(problems)
    )


@pytest.mark.parametrize(("source", "expected"), [
    ("db.conn.execute('SELECT 1')", [(1, "runs SQL (`.execute()`)"), (1, "uses a database connection (`.conn`)")]),
    ("with db.transaction() as conn:\n    conn.executemany('...', rows)", [(2, "runs SQL (`.executemany()`)")]),
    ("import sqlite3\nsqlite3.connect('x')", [(2, "opens its own SQLite connection (`sqlite3.connect()`)")]),
    ("import sqlite3 as lite\nlite.connect('x')", [(2, "opens its own SQLite connection (`sqlite3.connect()`)")]),
    ("from sqlite3 import connect\nconnect('x')", [(2, "opens its own SQLite connection (`sqlite3.connect()`)")]),
    ("import sqlite3\ntry:\n    db.get_paper(1)\nexcept sqlite3.Error:\n    pass", []),
    ("httpx.connect('x')\ndb.transaction()", []),
])
def test_the_guard_recognizes_sql(source, expected):
    assert violations(source) == expected


def test_exceptions_cover_only_what_they_name():
    assert _exempt("paperglean/store/papers.py")
    assert _exempt("paperglean/daily.py")
    assert _exempt("paperglean/pipeline/stages.py")
    assert _exempt("oneoff/venue_quotas.py")
    assert not _exempt("paperglean/daily_extra.py")
    assert not _exempt("paperglean/discovery.py")
