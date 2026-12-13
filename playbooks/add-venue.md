# Add a conference, journal or daily feed

1. Map the user's request to a registered venue. Built-ins: `iclr`, `icml`, `neurips` (OpenReview), `colt` (PMLR), `jmlr`, `natmi`, the [PubMed journals](#pubmed-journals) `natmeth`, `natbiotech`, `natgenet`, `genomebiol`, `cellsyst` and `natcomm`, and the daily feed `arxiv`; `paperglean check` lists venues and feeds that plugin files and installed plugin packages add. If the user wants new papers from a source every day (another preprint server, a stream of new submissions), follow [Add a daily feed](#add-a-daily-feed) instead. Each conference supports its latest five editions: the newest year with accepted papers and the four before it. `--year` picks the edition; omitted, the newest. Ask for date range or sample size when relevant.

   | User request | Command |
   |---|---|
   | ICLR 2026 | `paperglean ingest iclr --year 2026` |
   | NeurIPS 2025 | `paperglean ingest neurips --year 2025` |
   | ICML (newest) | `paperglean ingest icml` |
   | COLT 2026 | `paperglean ingest colt --year 2026` |
   | JMLR | `paperglean ingest jmlr` |
   | Nature Machine Intelligence | `paperglean ingest natmi` |
   | Nature Methods (from October 2026) | `paperglean ingest natmeth --since 2026-10-01` |
   | Nature Communications, a trial | `paperglean ingest natcomm --since 2026-12-01 --limit 20` |

   For several years, run one command per year. If a year is outside the supported range, the command names the range; report it. `paperglean status` lists existing ingests under `ingested_sources`. Use `--dry-run` to preview a few records (default 5, or `--limit N`) without touching the pool, and `--limit N` for a small trial ingest. Journals take `--since YYYY-MM-DD` instead of `--year`; omitted, they resume from recorded progress (first run uses `ingest.journal_backfill_years`).
2. Run the ingest and review new-paper counts, normalized decision counts, and raw conference label distributions. Re-runs can pick up newly published papers. If zero papers are added, compare against `ingested_sources` in `paperglean status` and verify whether the source has published accepted papers or new articles.
3. Verify conference tier mappings. By default, accepted OpenReview labels containing `oral` or `spotlight` map to those tiers, other accepted labels map to `poster`, and COLT maps to `untiered`. If a raw label lands in the wrong tier, verify its meaning in the venue's published results, then propose adding the exact label and target tier under that edition in `user/<user_id>/settings.yaml` (preserving existing entries; create the file if needed). Show the diff and get confirmation before writing:

   ```yaml
   decision_overrides:
     iclr-2027:
       "Featured Presentation": spotlight
   ```

   An entry keyed by the venue alone (`iclr:`) applies to every edition, and an edition's own labels replace the same labels from it. Journals accept the same keys (`jmlr:` or `jmlr-2026:`, by each article's year) for journals whose listing carries a decision label (`decision_raw`); the built-in journals carry none today. Rerun the ingest, compare distributions, and report which labels were corrected and confirmed. The tiers decide each paper's pre-read quality and whether a conference paper reaches Explore (see `select.explore_min_percentile` in [Explain or tune settings](settings.md)).
4. On failure, run `paperglean check`.
   - PaperGlean can renew an expired OpenReview access token with a valid cached refresh token. If `check` asks for a new login, have the user run `paperglean openreview-login` in their own terminal and enter the 2FA code, then rerun the ingest after confirmation.
   - Embedding error: resolve the provider issue and confirm retry output before reporting papers are in the pool.
5. For an unsupported venue, find its authoritative accepted-paper or journal listing, then pick the lightest way to add it. In every case, use an id of lowercase letters, digits and `_`, and a display name no other venue uses; never rename either after ingesting, since stored papers are matched by name.
   - **A known source family (two lines).** If the venue is on OpenReview, in PMLR, a journal with abstracts in Crossref, or a journal indexed in PubMed, write `user/shared/plugins/<id>.py` with one factory call:

     ```python
     from paperglean.plugin import crossref_journal, openreview_venue, pmlr_venue, pubmed_journal, register

     register(openreview_venue("colm", "COLM", venue_id="colmweb.org/{year}/Conference"))
     # register(pmlr_venue("aistats", "AISTATS", "AISTATS|Artificial Intelligence and Statistics"))
     # register(crossref_journal("jair", "JAIR", "1076-9757", route="ml"))
     # register(pubmed_journal("msb", "Molecular Systems Biology", "Mol Syst Biol"))
     ```

     Every venue names its full-text route: `openreview_venue` and `pmlr_venue` are on `ml` and `pubmed_journal` on `ai4bio` unless given `route=`; `crossref_journal` needs `route="ml"` or `route="ai4bio"`, as Crossref lists journals of every field ([Add or reorder full-text sources](add-fetcher.md)).

     `openreview_venue` takes the venue id template from the venue's OpenReview URL (default `{name}.cc/{year}/Conference`); `pmlr_venue` matches PMLR volume titles with a regex (optional `decision`, default `untiered`); `crossref_journal` lists a journal's works by ISSN (optional `types`) and skips works whose Crossref record has no abstract, so check `skipped_no_abstract` in the output: if most are skipped, write a full plugin instead. `pubmed_journal` takes the journal's PubMed title abbreviation (its NLM Catalog "MEDLINE TA", such as `Nat Methods`), an optional `pdf_url` template for openly available publisher PDFs, and an optional `query` (see [PubMed journals](#pubmed-journals)).
   - **A full Python plugin** when no family fits. Copy [`paperglean/resources/plugins/example_journal.py`](../paperglean/resources/plugins/example_journal.py) into `user/shared/plugins/<id>.py` and adapt it; the API and a conference example are in [`paperglean/plugin.py`](../paperglean/plugin.py), and the author's guide is [docs/plugins.md](../docs/plugins.md). Name its full-text route in the decorator (`@journal("id", name="...", route="ml")`, or `route="ai4bio"` for biology and medicine). Yield `Record(...)` with title, abstract, authors, date, URL, and the PDF URL when the listing has one (the `venue_pdf` fetcher then uses it), keep raw decision labels in `decision_raw`, use `ctx.client`, and list every requested host in `hosts` so it is paced. Plugin-specific options go under `sources.<id>` in settings. If the source needs an API key, declare it with `env=("NAME",)` on `@journal` or `@conference` and read it from `ctx.env`; ask the user to add it to `user/shared/.env` themselves (name the variable; never read, print or edit that file). Test it offline with `paperglean.testing` (`plugin_scope`, `run_venue`, canned responses).
   - **An installed package** when someone already publishes the venue as a PaperGlean plugin (entry-point group `paperglean.plugins`). A plugin runs with the user's privileges, so confirm the user trusts it, then run `uv pip install <package>` from the PaperGlean checkout. A plain `uv sync` removes it again; reinstall afterwards or use `uv sync --inexact`.
   - After any of these: run `paperglean check`. It lists each plugin with its origin and what it registered, fails on a plugin that does not import, and warns about a declared variable that is unset. Then run `--dry-run` and compare titles, dates and decisions against the source before a `--limit N` trial and the full ingest. Built-in changes to PaperGlean itself still need offline fixture tests and `uv run python -m pytest`.

Report the new-paper count and any source or embedding issues. Ingest adds papers to the pool for later `paperglean daily` screening.
Ask whether to add the venue to `quotas.explore`, on its own (`natmeth: 2`) or in a set with other venues that share one count (`jmlr+natmeth: 2`; a venue belongs to one set at most), and to which topics' `interest.published.venues`. A topic picks its published papers from all its listed venues together, so adding a venue widens what its published count draws from without raising it; ask whether that count should change too. Show the proposed profile diff and get confirmation before writing.

## PubMed journals

`natmeth`, `natbiotech`, `natgenet`, `genomebiol`, `cellsyst` and `natcomm`, and any journal a plugin registers with `pubmed_journal`, are listed through NCBI E-utilities by the day PubMed entered each record, newest first. They keep research articles only and skip records without an abstract; the output counts them as `skipped_article_type` and `skipped_no_abstract`. `NCBI_API_KEY` in `user/shared/.env` is optional: without it PaperGlean paces NCBI at 3 requests a second. Two options under `sources.<id>` change what is listed; show the diff and get confirmation before writing:

```yaml
# user/<user_id>/settings.yaml
sources:
  natcomm:
    query: '"single-cell"[tiab] OR "spatial transcriptomics"[tiab]'   # a PubMed search expression; "" lists every record
  natmeth:
    dropped_types: [Review, News, Comment, Editorial, Published Erratum, Letter, Retraction of Publication]
```

- `query` is ANDed to the journal and date query, so only matching records are listed. Nature Communications publishes all natural sciences (about 1,200 research articles a month), so by default it lists only records whose title or abstract mentions an ML term (machine learning, deep learning, neural network, language or foundation model, artificial intelligence) or a molecular-biology term (single-cell, genom*, transcriptom*, protein, RNA, DNA, gene); the other built-in journals have no query. Write the expression in PubMed's syntax with field tags such as `[tiab]`, and try it with `--dry-run` first.
- `dropped_types` lists the PubMed publication types that are not research articles (default: Review, Systematic Review, News, Comment, Editorial, Published Erratum, Letter, Retraction of Publication).

A first ingest reaches back `ingest.journal_backfill_years`; for Nature Communications bound it with `--since YYYY-MM-DD`.

## Add a daily feed

A feed is collected by every `paperglean daily` run for each reader whose `profile.yaml` lists it in `feeds`, like arXiv, rather than ingested on request; a reader receives exactly the feeds listed. bioRxiv is built in as the feed `biorxiv`, with subject categories in `sources.biorxiv.categories` (default: bioinformatics, genomics, genetics, systems biology, biophysics, synthetic biology), but do not propose it for daily use yet: its full text comes from bioRxiv's requester-pays S3 bucket, which needs the reader's own `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` in `user/shared/.env` (billed to them), and that bucket's layout is not verified. Add it only when the reader asks and accepts both; say so before writing. It keeps each preprint's first version only, and a preprint whose journal version bioRxiv knows carries that journal DOI, so a later journal record of it is the same paper. Its papers stay eligible for `arxiv_window_days` after publication, fill a topic's Interest count of their own only (feeds have no Explore queue), and then age out.

1. Find or write the feed. A feed plugin uses `@feed` from `paperglean.plugin`; copy [`paperglean/resources/plugins/example_feed.py`](../paperglean/resources/plugins/example_feed.py) into `user/shared/plugins/<id>.py` and adapt it (author's guide: [docs/plugins.md](../docs/plugins.md#feeds)). `fetch(ctx)` yields `Record(...)`s published from `ctx.since` to `ctx.today` through `ctx.client`, with every host in `hosts`. Test it offline with `paperglean.testing.run_feed`. For an installed package, confirm the user trusts it before `uv pip install`.
2. Run `paperglean check`, then `paperglean ingest <id> --dry-run` and compare titles and dates against the source. `--since YYYY-MM-DD --limit N` adds a trial or backfill to the pool (default start: `arxiv_window_days` ago) without changing the daily run's progress; `paperglean ingest arxiv --dry-run` previews arXiv with the profile's `arxiv_categories`.
3. Propose the profile and settings changes together, show the diffs and get confirmation before writing:

   ```yaml
   # user/<user_id>/profile.yaml
   feeds: [arxiv, <id>]          # keep arxiv unless the user drops it; [] collects no feed

   # user/<user_id>/settings.yaml
   sources:
     <id>: {...}                 # the feed's options, if it has any
   ```

   Give `<id>` its own count in the `interest` of each topic that should read it (`interest: {arxiv: 1, <id>: 1, published: {...}}`). Never list it in `published.venues` or `quotas.explore`, which reject feeds. A profile whose topic counts a feed that `feeds` does not list fails to load; `paperglean check` warns when a listed feed has no count in any active topic.
4. After the next daily run, check `paperglean status`: a feed that failed is named with its error under `feed_errors` in `recent_runs`, while the run and the other feeds go on, and the next run retries it from the same date. Once the cause is fixed, `paperglean daily --force` retries it today and fills only the slots still short of their quota. On failure, run `paperglean check`.
