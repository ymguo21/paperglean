"""Versioned SQLite schema migrations tracked with `PRAGMA user_version`."""

import os
import re
import sqlite3
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# A process that finds another one migrating waits this long for the write lock.
_LOCK_WAIT_MS = 120_000

Step = Callable[[sqlite3.Connection], None]


class SchemaTooNewError(RuntimeError):
    """The database was written by a newer PaperGlean than the one running."""


@dataclass(frozen=True)
class Migration:
    """One step from `version - 1` to `version`.

    Set `rewrites_data` for table rebuilds and data transforms; the database is backed up
    before the first such step of an upgrade. A callable decides from the database itself
    whether this run of the step will rewrite anything.
    """

    version: int
    description: str
    apply: Step
    rewrites_data: bool | Callable[[sqlite3.Connection], bool] = False

    def needs_backup(self, conn: sqlite3.Connection) -> bool:
        return self.rewrites_data(conn) if callable(self.rewrites_data) else self.rewrites_data


@dataclass(frozen=True)
class Schema:
    """The latest schema of one database file and the ordered steps that reach it."""

    name: str
    create: str
    migrations: Sequence[Migration] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        versions = [step.version for step in self.migrations]
        if versions != list(range(1, len(versions) + 1)):
            raise ValueError(f"{self.name} migrations must be numbered 1, 2, 3, ... in order")

    @property
    def latest(self) -> int:
        return len(self.migrations)


def schema_version(conn: sqlite3.Connection) -> int:
    return conn.execute("PRAGMA user_version").fetchone()[0]


def check_version(conn: sqlite3.Connection, schema: Schema, path: Path | None = None) -> int:
    """Return the database version, refusing one newer than this code knows."""
    version = schema_version(conn)
    if version > schema.latest:
        where = f" at {path}" if path is not None else ""
        raise SchemaTooNewError(
            f"The {schema.name}{where} has schema version {version}, but this PaperGlean supports "
            f"versions up to {schema.latest}. Update PaperGlean to open it; the file was not changed."
        )
    return version


def backup_path(path: Path, version: int) -> Path:
    return path.with_name(f"{path.name}.v{version}.bak")


def migrate(
    conn: sqlite3.Connection, schema: Schema, path: Path | None = None, *, target: int | None = None
) -> int:
    """Bring the database to the latest schema version, or to `target`, and return the version.

    Each step commits together with its version bump under an immediate write lock, so
    processes that open the database concurrently wait and never repeat a step. `path` is the
    database file, used for backups; pass None for an in-memory database. Tests use `target` to
    build a database at an older version.
    """
    target = schema.latest if target is None else target
    if not 0 <= target <= schema.latest:
        raise ValueError(f"No {schema.name} schema version {target}")
    if conn.in_transaction:
        raise RuntimeError("Cannot migrate a database inside an open transaction")
    if check_version(conn, schema, path) >= target:
        return schema_version(conn)
    busy_timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    foreign_keys = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    conn.execute(f"PRAGMA busy_timeout = {max(busy_timeout, _LOCK_WAIT_MS)}")
    # Table rebuilds drop referenced tables; the pragma is ignored inside a transaction.
    conn.execute("PRAGMA foreign_keys = OFF")
    backed_up = False
    try:
        while True:
            conn.execute("BEGIN IMMEDIATE")
            try:
                version = check_version(conn, schema, path)
                if version >= target:
                    conn.execute("COMMIT")
                    return version
                if version == 0 and target == schema.latest and _is_empty(conn):
                    run_script(conn, schema.create)
                    reached = schema.latest
                else:
                    step = schema.migrations[version]
                    if not backed_up and path is not None and step.needs_backup(conn):
                        _backup(path, version)
                        backed_up = True
                    step.apply(conn)
                    reached = step.version
                conn.execute(f"PRAGMA user_version = {reached}")
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
    finally:
        conn.execute(f"PRAGMA foreign_keys = {foreign_keys}")
        conn.execute(f"PRAGMA busy_timeout = {busy_timeout}")


def _is_empty(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchone()[0] == 0


def _backup(path: Path, version: int) -> None:
    """Copy the committed database to a sibling file named after its current version."""
    target = backup_path(path, version)
    partial = target.with_name(target.name + ".partial")
    partial.unlink(missing_ok=True)
    # A separate connection reads the committed state while the caller holds the write lock.
    with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(partial)) as copy:
        source.backup(copy)
        copy.execute("PRAGMA journal_mode = DELETE").fetchone()
    os.replace(partial, target)


def split_statements(script: str) -> Iterator[str]:
    """Yield the complete SQL statements of a script."""
    statement = ""
    for line in script.splitlines(keepends=True):
        if not statement.strip() and line.lstrip().startswith("--"):
            continue
        statement += line
        if sqlite3.complete_statement(statement):
            yield statement.strip()
            statement = ""
    if statement.strip():
        raise ValueError(f"Incomplete SQL statement: {statement.strip()[:80]}")


def run_script(conn: sqlite3.Connection, script: str) -> None:
    """Execute a script statement by statement inside the caller's transaction."""
    for statement in split_statements(script):
        conn.execute(statement)


def normalize_sql(sql: str) -> str:
    """Canonical text of a CREATE statement, ignoring layout, quoting of its name, and IF NOT EXISTS.

    ALTER TABLE ADD COLUMN and table renames change only these parts of the stored text.
    """
    sql = re.sub(r"\s+", " ", sql.strip().rstrip(";").strip())
    sql = re.sub(r"\s*([(),])\s*", r"\1", sql)
    return re.sub(
        r'^CREATE (TABLE|INDEX|UNIQUE INDEX) (?:IF NOT EXISTS )?"?(\w+)"?', r"CREATE \1 \2", sql,
        flags=re.IGNORECASE,
    )


def objects(script: str) -> dict[str, tuple[str, str]]:
    """Map each table and index a script creates to its type and CREATE statement."""
    found = {}
    for statement in split_statements(script):
        match = re.match(
            r'CREATE (TABLE|INDEX|UNIQUE INDEX) (?:IF NOT EXISTS )?"?(\w+)"?', statement, re.IGNORECASE
        )
        if match:
            found[match[2]] = ("table" if match[1].upper() == "TABLE" else "index", statement)
    return found


def stored_sql(conn: sqlite3.Connection, name: str) -> str | None:
    row = conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (name,)).fetchone()
    return row[0] if row else None


def columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')]


def rebuild_table(
    conn: sqlite3.Connection, table: str, create: str, *, fill: Mapping[str, str] | None = None
) -> None:
    """Recreate a table from its CREATE statement and copy its rows.

    Columns the old table lacks take `fill[column]`, an SQL expression over the old columns, or
    their declared default. Indexes on the table are dropped; recreate them afterwards. Run with
    foreign keys off, as `migrate` does.
    """
    old = columns(conn, table)
    temporary = f"{table}__rebuild"
    conn.execute(f'DROP TABLE IF EXISTS "{temporary}"')
    conn.execute(re.sub(
        r'^(CREATE TABLE )(?:IF NOT EXISTS )?"?\w+"?', rf'\1"{temporary}"', create.strip(), count=1,
        flags=re.IGNORECASE,
    ))
    new = columns(conn, temporary)
    dropped = sorted(set(old) - set(new))
    if dropped:
        raise RuntimeError(f"Rebuilding {table} would drop columns {', '.join(dropped)}")
    fill = {column: expression for column, expression in (fill or {}).items() if column not in old}
    targets = [column for column in new if column in old or column in fill]
    values = [fill.get(column, f'"{column}"') for column in targets]
    conn.execute(
        f'INSERT INTO "{temporary}" ({", ".join(map(_quote, targets))}) '
        f'SELECT {", ".join(values)} FROM "{table}"'
    )
    before = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
    after = conn.execute(f'SELECT COUNT(*) FROM "{temporary}"').fetchone()[0]
    if before != after:
        raise RuntimeError(f"Rebuilding {table} copied {after} of {before} rows")
    conn.execute(f'DROP TABLE "{table}"')
    conn.execute(f'ALTER TABLE "{temporary}" RENAME TO "{table}"')


def _quote(name: str) -> str:
    return f'"{name}"'


def schema_snapshot(conn: sqlite3.Connection) -> dict[str, Any]:
    """Describe every table and index, for comparing a migrated database with a fresh one."""
    snapshot: dict[str, Any] = {}
    rows = conn.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_stat%' ORDER BY name"
    ).fetchall()
    for kind, name, table, sql in rows:
        entry: dict[str, Any] = {"type": kind, "table": table, "sql": normalize_sql(sql) if sql else None}
        if kind == "table":
            entry["columns"] = [tuple(row) for row in conn.execute(f'PRAGMA table_info("{name}")')]
            entry["foreign_keys"] = [tuple(row) for row in conn.execute(f'PRAGMA foreign_key_list("{name}")')]
            entry["indexes"] = sorted(tuple(row)[1:] for row in conn.execute(f'PRAGMA index_list("{name}")'))
        elif kind == "index":
            entry["columns"] = [tuple(row) for row in conn.execute(f'PRAGMA index_xinfo("{name}")')]
        snapshot[name] = entry
    return snapshot
