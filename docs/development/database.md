# Database schema and migrations

PaperGlean keeps two SQLite files with versioned schemas:

| File | Latest schema | Steps |
|---|---|---|
| `user/<user_id>/data/paperglean.sqlite3` | `paperglean/resources/schema.sql` | `MIGRATIONS` in `paperglean/store/migrations/database.py` |
| `user/shared/embeddings.sqlite3` | `_CACHE_SCHEMA.create` in `paperglean/embed/service.py` | `_CACHE_SCHEMA.migrations` |

The version is SQLite's `PRAGMA user_version`. Version 0 means the file was written before
versioning. Every open runs `migrate()` (`paperglean/store/migrations/engine.py`):

- An empty file is created from the latest schema and stamped with the latest version.
- An older file runs each step in order. A step and its version bump commit together under
  `BEGIN IMMEDIATE`, so a process that opens the file meanwhile waits, then sees the new
  version. No step runs twice, and a failed step rolls back and leaves the earlier ones in place.
- A file newer than the code raises `SchemaTooNewError` before anything is written.
- Steps run with foreign keys off, so a step can rebuild a table that others reference.

Step 1 of the user database adopts unversioned files. It compares each table with the frozen
version 1 schema (`baseline_v1.sql`), rebuilds the tables that differ, and creates any missing
tables and indexes. Never edit `baseline_v1.sql`.

## Add a migration

1. Change `paperglean/resources/schema.sql` so it describes the new latest schema. It stays the
   readable reference; fresh databases are created from it.
2. Append a step to `MIGRATIONS` with the next version number:

   ```python
   def _add_paper_language(conn: sqlite3.Connection) -> None:
       conn.execute("ALTER TABLE papers ADD COLUMN language TEXT")


   MIGRATIONS = (
       Migration(1, "Adopt unversioned databases", _baseline, rewrites_data=...),
       Migration(2, "Record paper language", _add_paper_language),
   )
   ```

   A step receives a connection that is already inside the migration transaction. Do not
   commit, begin, or change pragmas in it.
3. Write the step against the previous version only. Do not read `schema.sql` or call
   application code such as the venue registry from a step: both change later, and a step
   must give the same result on every machine forever. Copy any SQL the step needs into it.
4. Never edit or reorder a released step. Fix mistakes with a new step.

SQLite cannot change a column's type or constraints, drop a constraint, or insert a column
in the middle. For these, rebuild the table:

```python
from paperglean.store.migrations import rebuild_table

_SCREENINGS_V3 = """
CREATE TABLE screenings (
    ...
)
"""


def _relax_quality_check(conn: sqlite3.Connection) -> None:
    rebuild_table(conn, "screenings", _SCREENINGS_V3, fill={"new_column": "expression over old columns"})
    conn.execute("CREATE INDEX ...")  # rebuilding drops the table's indexes


Migration(3, "Relax the screening quality check", _relax_quality_check, rewrites_data=True)
```

`rebuild_table` copies every row, fills columns the old table lacks from `fill` or their
declared default, checks the row count, and refuses to drop a column that has data.

## When to set `rewrites_data`

Set `rewrites_data=True` for any step that rebuilds a table or changes existing rows (UPDATE,
DELETE, data transforms). Before the first such step of an upgrade, the database is copied with
the SQLite backup API to `paperglean.sqlite3.v<N>.bak`, where `N` is the version being upgraded
from. One backup is kept per source version; a later upgrade from the same version replaces it.

Leave it unset for additive steps: a new nullable column or one with a default, a new table, a
new index. These cannot lose data and take no backup.

`rewrites_data` may also be a function of the connection that returns whether this run of the
step will rewrite anything, as the baseline does, to skip the copy when nothing changes.

## Test a migration

Add tests to `tests/test_migrations.py`:

1. Build a database at the previous version and insert rows into the affected tables:

   ```python
   with closing(sqlite3.connect(path, autocommit=True)) as conn:
       migrate(conn, DATABASE, path, target=DATABASE.latest - 1)
       conn.execute("INSERT INTO papers ...")
   ```
2. Open it with `Database(path)` and check that `db.schema_version == DATABASE.latest`, that
   `schema_snapshot(db.conn)` equals the snapshot of a fresh database, and that the rows survived
   with the expected values.
3. For a rewriting step, check that `backup_path(path, previous_version)` exists.

`test_every_historical_shape_migrates_to_the_fresh_schema` already migrates every pre-version
shape to the latest schema, so a new step that breaks an old shape fails there.
