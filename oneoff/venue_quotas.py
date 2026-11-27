"""Rename screenings' generic journal and conference queues to per-venue queues.

Opening a database with PaperGlean already rebuilds `screenings` for per-venue queues, repairs the
card-number constraint, and records the Interest topic (schema migration 1). This script does the
part that depends on the venue registry: it renames `interest.journal`, `interest.conference`,
`explore.journal`, and `explore.conference` to `<path>.<venue id>` from each paper's venue, and
keeps any queue whose venue cannot be inferred.
"""

import argparse
import sqlite3
from contextlib import closing

from paperglean.paths import UserPaths, paperglean_home, user_ids, validate_user_id
from paperglean.store.db import Database
from paperglean.venues import venue_id_for

_LEGACY = ("interest.journal", "interest.conference", "explore.journal", "explore.conference")
_QUEUE = "migrated_queue(s.queue, s.path, p.bucket, p.venue)"
_LEGACY_ROWS = f"FROM screenings s LEFT JOIN papers p ON p.id = s.paper_id WHERE s.queue IN {_LEGACY}"


def _migrated_queue(queue: str, path: str, bucket: str | None, name: str | None) -> str:
    venue = venue_id_for(bucket, name)
    return queue if venue is None else f"{path}.{venue}"


def _migrate(conn: sqlite3.Connection, *, apply: bool) -> str:
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'screenings'").fetchone():
        return "no screenings table"
    conn.create_function("migrated_queue", 4, _migrated_queue, deterministic=True)
    conn.execute("BEGIN IMMEDIATE" if apply else "BEGIN")
    try:
        total, rewritten = conn.execute(
            f"SELECT COUNT(*), COUNT(CASE WHEN {_QUEUE} != s.queue THEN 1 END) {_LEGACY_ROWS}"
        ).fetchone()
        if apply and rewritten:
            conn.execute(f"""
                UPDATE screenings AS s SET queue = {_QUEUE}
                FROM (SELECT id, bucket, venue FROM papers) AS p
                WHERE p.id = s.paper_id AND s.queue IN {_LEGACY}
            """)
        conn.execute("COMMIT" if apply else "ROLLBACK")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    if not total:
        return "no generic queues; nothing to do"
    action = "migrated" if apply else "dry run; pass --apply"
    return f"{total} generic queues, {rewritten} rewritten, {total - rewritten} retained ({action})"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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

    for user, path in databases:
        if args.apply:
            # Older screenings tables only accept the generic queue names; upgrade the schema first.
            Database(path).close()
        mode = "rw" if args.apply else "ro"
        with closing(sqlite3.connect(f"{path.as_uri()}?mode={mode}", uri=True, timeout=60, isolation_level=None)) as conn:
            result = _migrate(conn, apply=args.apply)
        print(f"{user}: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
