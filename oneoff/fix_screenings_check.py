"""One-off: rebuild the screenings table so rejected screenings (no card number) can be saved.

Older databases were created with `CHECK (card_no > 0 AND passed = 1)`, which also rejects rows
with `passed = 0` and no card number, so every daily run that rejected a paper aborted. SQLite
cannot alter a CHECK constraint, so this script copies the table into one created from the
current `paperglean/resources/schema.sql`. Run from the repository root:

    uv run python oneoff/fix_screenings_check.py             # report which databases need it
    uv run python oneoff/fix_screenings_check.py --apply     # rebuild the table

Add `--user <user_id>` to limit the run to one user. Without it, every user under the data
root (`PAPERGLEAN_HOME`, default `user/`) that has a database is processed. Rows are copied
unchanged; afterwards run `paperglean daily` to finish the interrupted day.
"""

import argparse
import re
import sqlite3
from contextlib import closing

from paperglean.paths import (
    RESOURCES,
    UserPaths,
    paperglean_home,
    user_ids,
    validate_user_id,
)

FIXED = "card_no IS NULL OR"


def _create_statement() -> str:
    schema = (RESOURCES / "schema.sql").read_text(encoding="utf-8")
    match = re.search(r"CREATE TABLE IF NOT EXISTS screenings \(.*?\n\);", schema, re.DOTALL)
    if match is None or FIXED not in match[0]:
        raise SystemExit("schema.sql has no fixed screenings table; update the repository first")
    return match[0].replace("IF NOT EXISTS screenings", "screenings_new", 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--user", help="Only process this user ID")
    parser.add_argument("--apply", action="store_true", help="Write the changes (default: report only)")
    args = parser.parse_args()

    create = _create_statement()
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
        with closing(sqlite3.connect(path, timeout=60, isolation_level=None)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                current = conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'screenings'"
                ).fetchone()
                if current is None or FIXED in current[0]:
                    conn.execute("ROLLBACK")
                    print(f"{user}: {'no screenings table' if current is None else 'already fixed'}")
                    continue
                rows = conn.execute("SELECT COUNT(*) FROM screenings").fetchone()[0]
                if not args.apply:
                    conn.execute("ROLLBACK")
                    print(f"{user}: needs rebuild, {rows} screenings (dry run; pass --apply)")
                    continue
                conn.execute(create)
                columns = ", ".join(row[1] for row in conn.execute("PRAGMA table_info(screenings)"))
                conn.execute(f"INSERT INTO screenings_new ({columns}) SELECT {columns} FROM screenings")
                conn.execute("DROP TABLE screenings")
                conn.execute("ALTER TABLE screenings_new RENAME TO screenings")
                copied = conn.execute("SELECT COUNT(*) FROM screenings").fetchone()[0]
                if copied != rows:
                    raise RuntimeError(f"copied {copied} of {rows} screenings")
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        print(f"{user}: rebuilt screenings, {copied} rows copied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
