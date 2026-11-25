"""Migrate screenings to per-venue queues and record the selecting topic."""

import argparse
import re
import sqlite3
from contextlib import closing

from paperglean.paths import RESOURCES, UserPaths, paperglean_home, user_ids, validate_user_id
from paperglean.venues import venue_id_for

_QUEUE = "migrated_queue(s.queue, s.path, p.bucket, p.venue)"
_SCREENINGS = "FROM screenings s LEFT JOIN papers p ON p.id = s.paper_id"


def _create_statement() -> str:
    schema = (RESOURCES / "schema.sql").read_text(encoding="utf-8")
    match = re.search(r"CREATE TABLE IF NOT EXISTS screenings \(.*?\n\);", schema, re.DOTALL)
    return match[0].replace("IF NOT EXISTS screenings", "screenings_new", 1)


def _migrated_queue(queue: str, path: str, bucket: str | None, name: str | None) -> str:
    if queue == "interest.arxiv":
        return queue
    venue = venue_id_for(bucket, name)
    return queue if venue is None else f"{path}.{venue}"


def _migrate(conn: sqlite3.Connection, *, apply: bool) -> str:
    conn.execute("PRAGMA foreign_keys = ON")
    conn.create_function("migrated_queue", 4, _migrated_queue, deterministic=True)
    conn.execute("BEGIN IMMEDIATE" if apply else "BEGIN")
    columns = [row[1] for row in conn.execute("PRAGMA table_info(screenings)")]
    if not columns:
        return "no screenings table"
    if "queue_topic" in columns:
        return "already migrated; skipped"

    total, rewritten = conn.execute(
        f"SELECT COUNT(*), COUNT(CASE WHEN {_QUEUE} != s.queue THEN 1 END) {_SCREENINGS}"
    ).fetchone()
    if apply:
        conn.execute(_create_statement())
        values = ", ".join(_QUEUE if column == "queue" else f"s.{column}" for column in columns)
        conn.execute(f"""
            INSERT INTO screenings_new ({', '.join(columns)}, queue_topic)
            SELECT {values}, CASE WHEN s.path = 'interest' THEN s.gate_topic_id END {_SCREENINGS}
        """)
        conn.execute("DROP TABLE screenings")
        conn.execute("ALTER TABLE screenings_new RENAME TO screenings")
        conn.execute("COMMIT")

    action = "migrated" if apply else "dry run; pass --apply"
    return f"{total} screenings, {rewritten} queues rewritten, {total - rewritten} queues retained ({action})"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", help="Only process this user ID")
    parser.add_argument("--apply", action="store_true", help="Write the changes (default: report only)")
    args = parser.parse_args()

    home = paperglean_home()
    if args.user:
        validate_user_id(args.user)
        selected = [args.user]
    else:
        selected = user_ids(home)
    databases = [(user, UserPaths(home, user).db) for user in selected]
    databases = [(user, path) for user, path in databases if path.is_file()]
    if not databases:
        print(f"No user databases found under {home}")
        return 1

    mode = "rw" if args.apply else "ro"
    for user, path in databases:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode={mode}", uri=True, timeout=60, isolation_level=None)) as conn:
            result = _migrate(conn, apply=args.apply)
        print(f"{user}: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
