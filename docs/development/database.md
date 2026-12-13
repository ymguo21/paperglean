# Database schema and migrations

PaperGlean keeps three SQLite files with versioned schemas:

| File | Latest schema | Steps |
|---|---|---|
| `user/<user_id>/data/paperglean.sqlite3` | `paperglean/resources/schema.sql` | `MIGRATIONS` in `paperglean/store/migrations/database.py` |
| `user/shared/embeddings.sqlite3` | `EMBEDDING_CACHE.create` in `paperglean/store/embedding_cache.py` | `EMBEDDING_CACHE.migrations` |
| `user/shared/venues.sqlite3` | `VENUE_CACHE.create` in `paperglean/store/venue_cache.py` | `VENUE_CACHE.migrations` |

Every query on these files lives under `paperglean/store/`. See [Where queries live](#where-queries-live).

The version is SQLite's `PRAGMA user_version`. Version 0 means the file was written before
versioning. Every normal open runs `migrate()` (`paperglean/store/migrations/engine.py`):

- An empty file is created from the latest schema and stamped with the latest version.
- An older file runs each step in order. A step and its version bump commit together under
  `BEGIN IMMEDIATE`, so a process that opens the file meanwhile waits, then sees the new
  version. No step runs twice, and a failed step rolls back and leaves the earlier ones in place.
- A file newer than the code raises `SchemaTooNewError` before anything is written.
- Steps run with foreign keys off, so a step can rebuild a table that others reference.

Step 1 of the user database adopts unversioned files. It compares each table with the frozen
version 1 schema (`baseline_v1.sql`), rebuilds the tables that differ, and creates any missing
tables and indexes. Never edit `baseline_v1.sql`. Step 2 clears cluster labels written in Chinese,
from when labels followed `output_language`, so they are named again in English. Step 3 adds the Reserve (`reserve`), empty: the read stage of that time filled it. Step 4
(`QUALITY_VERSION`) adds `deep_read_scores`, the score each deep read ended with, and
`quality_calibration`, the one-row calibration each daily run refits (`paperglean/quality/`). Step 5
(`DIVERSITY_VERSION`) adds the tables of each topic's Diversity labels (`diversity_labels`, `diversity_papers`,
`diversity_checks`). The Interest loop retired the Reserve and Diversity labels: no code reads or writes these
four tables any more, but they stay in the schema, with whatever rows a database holds, so no migration rewrites
or drops user data and an older checkout can still open the file.

Step 6 (`TOPIC_ACTIVATIONS_VERSION`) adds `screenings.relabeled_topic`, the topic a Card shown as Other was
moved to when that topic was first activated, and `topic_activations`, each topic's first activation. It records
every topic a Screening names (as its topic, its queue's topic or the gate's best topic) as activated on that
Screening's date, so only topics activated afterwards move Cards (see
[A topic's first activation](pipeline.md#a-topics-first-activation)). It adds a column and a table and rewrites
nothing.

Step 7 (`CARD_TEXT_VERSION`) renames the card text in every stored Screening, Card or not: `summary.problem`
becomes `summary.background` and `summary.contribution` becomes `summary.result`, each key in its place and its
text untouched; `idea` and `gist` keep their names. Outputs are stored with `json.dumps(output, ensure_ascii=False)`,
so the two keys are the only bytes that change. It rewrites data, so it takes the `.v6.bak` backup, but only when
some Screening still has an old key, and it never overwrites a text already stored under a new name.

Step 8 (`IDENTIFIERS_VERSION`) adds `papers.pmid`, `papers.pmcid` and `papers.preprint_doi` (the DOI of a
preprint version, from a PubMed `UpdateOf` entry or a bioRxiv record) with indexes on `doi` and `preprint_doi`
(case-insensitive), `pmid` and `openreview_id` for matching records across sources, and allows the `xml`
extraction method (text converted from JATS XML). The columns are appended to `papers`; `extractions` is rebuilt
for its new check, which takes the `.v7.bak` backup only when the table has rows.

Step 9 (`REBUILD_VERSION`, PaperGlean 1.7.0) marks the end of compatibility with earlier data. 1.7.0 Screenings
carry an Evidence part, and the Quality calibration is stored per contribution profile, so a database that holds any
Screening from before cannot be read under the new rules. `Database` refuses such a file with `OldScreeningsError`
before any step runs (`refuse_old_screenings`), leaving it unchanged, and the reader's data is set up again. A
database without Screenings (only ingested papers, say) goes through every step; step 9 deletes its stored
calibration, which the next daily run fits again. The migration tests set the refusal aside to keep exercising steps
1 to 8 on historical files.

### Matching the same paper

`upsert_paper_match` (`store/papers.py`) decides whether a record is a paper already stored. Two records are the
same paper when any rule of `MATCH_RULES` holds, tried in this order: equal DOI (case-insensitive), equal arXiv ID
(ignoring the version), equal OpenReview ID, equal PMID, a preprint link (the record's `preprint_doi` is the
stored paper's DOI or preprint DOI, or its DOI is the stored paper's preprint DOI), equal normalized title. When the
rules point at different stored papers, the record joins the paper the earliest rule found, the others are left
untouched, and the record's title and identifiers that another stored paper holds are not copied, so one identifier
keeps naming one paper; `collect` counts the record under `match_conflicts` and lists the titles under
`match_conflict_titles`. A journal or conference record replaces a feed paper's metadata by bucket priority, its
title included (`norm_title` follows it when no other paper holds that title).

## Add a migration

1. Change `paperglean/resources/schema.sql` so it describes the new latest schema. It stays the
   readable reference; fresh databases are created from it.
2. Append a step to `MIGRATIONS` with the next version number:

   ```python
   def _add_paper_language(conn: sqlite3.Connection) -> None:
       conn.execute("ALTER TABLE papers ADD COLUMN language TEXT")


   MIGRATIONS = (
       Migration(1, "Adopt unversioned databases", _baseline, rewrites_data=...),
       Migration(2, "Clear Chinese cluster labels", _clear_chinese_labels, rewrites_data=...),
       Migration(3, "Record paper language", _add_paper_language),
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

_SCREENINGS_V4 = """
CREATE TABLE screenings (
    ...
)
"""


def _relax_quality_check(conn: sqlite3.Connection) -> None:
    rebuild_table(conn, "screenings", _SCREENINGS_V4, fill={"new_column": "expression over old columns"})
    conn.execute("CREATE INDEX ...")  # rebuilding drops the table's indexes


Migration(4, "Relax the screening quality check", _relax_quality_check, rewrites_data=True)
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

## Where queries live

All SQL on the user database and the shared caches lives under `paperglean/store/`.
Other modules call named `Database` methods and never touch `db.conn` or open a connection of their
own, the daily run included. `tests/test_store_boundary.py` fails when a module outside the store
runs SQL; its one exception is the `oneoff/` repair scripts, which copy the SQL they need.

`Database` (`paperglean/store/db.py`) owns the connection and combines one mixin per area of the
schema, so every query reads as `db.<method>()`:

| Module | Mixin | Tables |
|---|---|---|
| `store/papers.py` | `PaperQueries` | `papers`: deduplication, the lifecycle (`set_status`), titles and pool counts |
| `store/embeddings.py` | `EmbeddingQueries` | `embeddings`, including every join other areas need on stored vectors |
| `store/extractions.py` | `ExtractionQueries` | `extractions` |
| `store/screenings.py` | `ScreeningQueries` | `screenings`: recorded screenings, per-slot counts, card numbers, card rows, screening reports, each topic's covering cards |
| `store/feedback.py` | `FeedbackQueries` | `feedback`: card references, ratings, read and deep-read marks |
| `store/runs.py` | `RunQueries` | `runs`: run bookkeeping, daily-run checkpoints and the progress feeds record in their stats |
| `store/research_map.py` | `ResearchMapQueries` | `research_map`, `clusters`, `paper_clusters` |
| `store/embedding_cache.py` | `EmbeddingCache` | the shared cache file, opened with `open_embedding_cache()` |
| `store/venue_cache.py` | `VenueCache` | `venue_snapshots` in the shared venue cache, opened with `open_venue_cache()` |

A query that joins several tables goes in the module of the table it is about: the rows it
returns, or the table a later change to it would most likely touch. Every statement that reads
`embeddings` stays in `store/embeddings.py`, so a change to that table touches one file.

### Add a query

1. Find the module for the table and look for a method that already returns what you need.
2. Add a method to that module's mixin with a short docstring that says what it returns. Write
   the SQL inline, with `?` placeholders for every value; build only fixed fragments (column
   lists, `placeholders(ids)` for an `IN` list) in Python.
3. Take plain values: ids, dates, a vector space name and its dimensions. Never pass a
   `Settings` or `Profile`; read their attributes at the call site.
4. Return something the caller can name without knowing the SQL (see the conventions below), never
   a `sqlite3.Row` or a cursor.
5. Test it in `tests/test_store.py`, or through the module that calls it.

### Conventions

- **Names.** `get_x` or a singular noun (`research_map`, `paper_links`) returns one record or
  None; a plural noun (`paper_titles`, `card_rows`) returns a collection; `count_x` returns an int; `insert_x`, `save_x`, `set_x`, `add_x`, `replace_x` and
  `upsert_x` write.
- **Results.** Rows of a table with a domain type come back as that type (`Paper`, `Extraction`,
  `Feedback`, `Cluster`, `ResearchMap`, `PaperLinks`; the small records are in
  `store/records.py`). Vectors come back decoded as NumPy arrays. A report join that a caller
  turns straight into JSON comes back as `dict` rows keyed by column name, and the method's
  docstring lists the keys. Pairs and counts come back as tuples and ints.
- **Load no more than needed.** Select the columns the caller uses, and filter in SQL. Long `IN`
  lists are bound in chunks of `CHUNK` ids.
- **Transactions.** A method runs its statements in the caller's transaction, or in autocommit
  when there is none. A method opens its own `with self.transaction():` only when its statements
  must commit together whatever the caller does (`upsert_paper`, `set_status`,
  `replace_research_map`, `add_cluster_members`). When a caller needs several methods to commit
  together, or a consistent snapshot across several reads, it wraps them in
  `with db.transaction():` (a savepoint, so these nest) or `with db.transaction(immediate=True):`
  to take the write lock before reading, as feedback writes do.
- **No settings in SQL.** Constants of the data model (`Status`, `Bucket`) may appear in a query;
  user settings may not.

### Read-only access

`Database.read_only(path)` opens an existing database with `mode=ro`, without pragmas or
migration. The paper tools use it to resolve card references (`paper_tools.card_lookup`).

- A database newer than the code raises `SchemaTooNewError`, as a normal open does.
- An older database is read as it is, because a read-only connection cannot migrate it; the
  next normal open does. Only call methods whose columns exist in every schema version on such
  a connection. `test_a_read_only_open_reads_an_older_schema_as_it_is` runs the card lookup
  against every historical shape.
- Any write raises `sqlite3.OperationalError`.
