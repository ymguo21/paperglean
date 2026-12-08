# The daily pipeline

`paperglean daily` (and `paperglean daily --extra`) runs one pass of the feed-to-card pipeline:
collect new papers, train each topic's Membership Model, read (screen) the topics' unread Members
into their Reserves, select each Interest slot's cards from the Reserve by Diversity, Quality and
Interest, pick and screen the Explore candidates, and publish the cards. This page is for contributors who change
that pass. It lists the stages in order, what each reads and writes, where progress is
checkpointed, and the statistics a run stores.

The code lives in two places:

| File | Contents |
|---|---|
| `paperglean/daily.py` | `run_daily` (the run lock), `_run` (the stage list), the stage functions and `DailyRun` |
| `paperglean/pipeline/state.py` | `RunStats`, `QueueStats` and `LlmUsage`: the typed statistics and their stored JSON |
| `paperglean/pipeline/queues.py` | `open_queues` and `plan_queues`: per-slot counters, card targets and try budgets |
| `paperglean/membership.py` | Each topic's Membership Model and its Members (`members`, `assign_members`) |
| `paperglean/read.py`, `paperglean/pipeline/reading.py` | Which unread Members the read stage screens, and in what order (`read_order`) |
| `paperglean/select_cards.py`, `paperglean/pipeline/scoring.py` | Select: one topic's cards from its Reserve, and the factors and their product |
| `paperglean/attributes/` | The Diversity, Quality and Interest modules Select multiplies ([attributes.md](attributes.md)) |
| `paperglean/select.py` | The round's queues (`quota_queues`) and the Explore candidates |

Stages are plain functions. Each takes the `DailyRun` (database, settings, profile, run date,
whether it is an extra round, its row id in `runs` and its `RunStats`) and the values earlier
stages returned, and returns what later stages need. `_run` reads as the list of stages:

```python
run = open_run(db, settings, profile, run_date, force=force, extra=extra)
if run is None:
    return None                       # today's daily run already succeeded
try:
    run.checkpoint()
    collect_feeds(run)
    seeds = resolve_seeds(run, seed_resolver)
    embed_new_papers(run, client)
    models = train_membership_models(run, client, seed_resolver, gate_dir, seeds)
    found = find_members(run, models)
    update_research_map(run)
    attributes = load_attributes(settings)
    read_members(run, found, attributes)
    ctx = update_attributes(run, attributes)
    plan = plan_round(run)
    select_cards(run, attributes, ctx, found, plan)
    candidates = pick_candidates(run, plan, models=models, found=found)
    screen_candidates(run, candidates, plan)
    label_new_clusters(run)
    publish_cards(run)
except BaseException as exc:
    db.finish_run(run.run_id, stats=run.stats.to_json(), error=str(exc) or type(exc).__name__)
    raise
return run.stats.to_json()
```

Tests replace the network-facing collaborators through `paperglean.daily` (for example
`monkeypatch.setattr("paperglean.daily.screen_paper", ...)`), so the stages stay in that module and
call `collect_feed`, `extract_paper`, `screen_paper`, `resolve_seed` and `cached_token` by those
names.

## Stages

"Stats" names the `RunStats` field a stage sets; the stored key is in
[Statistics schema](#statistics-schema).

| # | Stage | Reads | Writes | Returns |
|---|---|---|---|---|
| 0 | `open_run` | `runs` rows of the run date; `running` daily and extra rows | `runs`: closes interrupted daily and extra runs, inserts this run's row as `running`. Stats: `run_date`, `feeds` (empty), `queues` (opened) | `DailyRun`, or `None` when today's daily run already succeeded |
| 1 | `collect_feeds` | OpenReview token cache; each feed in `settings.feeds`; `runs` (where each feed resumes) | `papers` (new feed papers). Stats: `feeds.<id>`, plus `feeds.<id>.error` when a feed fails | — |
| 2 | `resolve_seeds` | Profile seeds; the seed resolver (arXiv, OpenReview, Semantic Scholar, OpenAlex) | `papers` (seed papers) | Seeds per topic and ref |
| 3 | `embed_new_papers` | `papers` without a vector; the shared embedding cache | `embeddings`, `papers.status` (`embedded`), `user/shared/embeddings.sqlite3`. Stats: `embedded`, `embedding_cache_hits`, `embedding_retries` | — |
| 4 | `train_membership_models` | `papers`, `embeddings`, `screenings` (screening agreement), seeds | `data/gate/<topic_id>.yaml`, `data/gate/models/` | Membership Models, or `None` |
| 5 | `find_members` | `embeddings`, Membership Models | `reserve.topic_id` of unshown rows whose paper is now another topic's Member. Stats: `topics.<id>.members` | Each topic's Members and their probabilities |
| 6 | `update_research_map` | `papers`, `embeddings`, `research_map` | `research_map`, `clusters`, `paper_clusters`. Stats: `research_map` | — |
| 7 | `read_members` | Members, `papers`, `screenings`; full text over HTTP; the LLM | `papers.status` (`aged_out`, `extract_failed`, `screen_failed`), `extractions`, `screenings` (`passed = 0`), `reserve`. Stats: `topics.<id>` read counters, `llm`, `llm_first_call`, `llm_unavailable` | — |
| 8 | `update_attributes` | `reserve`, published cards; whatever each attribute reads | Whatever each attribute writes. Stats: `attributes.<name>`, `llm` | The `RunContext` Select uses |
| 9 | `plan_round` | `screenings` of the run date (Explore), `reserve` rows shown on it (Interest) | Stats: `queues.<slot>` counters | `QueuePlan` (targets, remaining) |
| 10 | `select_cards` | `reserve`, `screenings`, the attributes, plan | `screenings` (`run_date`, `passed`, `queue_pos`, `selection_json` of the cards taken), `reserve.shown_on`. Stats: `topics.<id>` Select counters, `queues.<slot>.cards` | — |
| 11 | `pick_candidates` | `papers`, `screenings`, `clusters`, `paper_clusters`, `embeddings`, `feedback`, plan, Membership Models (to sort clusters into core, adjacent and far by interest share, which sets each cluster's prior), Members (left out); each queue ranks its clusters by interest into tiers (`discovery.tier_sizes`, drawn with `discovery.tier_shares`) and, within a tier, discounts clusters by their Explore cards in the last `discovery.recency_days` days, the run date included, and by the run's earlier picks from them (`discovery.recency_discount`); a cluster may give several picks, and a queue with no eligible paper left stays short | `papers.status` (`aged_out` for feed papers past the window) | Explore candidates in screening order |
| 12 | `screen_candidates` | Explore candidates, plan; full text over HTTP; the LLM | `extractions`, `screenings`, `papers.status` (`extract_failed`, `screen_failed`, `rejected`). Stats: `queues.<slot>`, `llm`, `llm_first_call`, `llm_unavailable` | — |
| 13 | `label_new_clusters` | `clusters` behind today's cards; the LLM | `clusters.label`. Stats: `cluster_labels`, `llm` | — |
| 14 | `publish_cards` | `screenings` of the run date | `screenings.card_no`, `papers.status` (`carded`); `runs` row finished as `succeeded` | — |

### Members

A topic's Membership Model (`paperglean/membership.py`) is a logistic regression on the pool
embedding, trained on the topic's Seeds (each weighing `gate.w_seed`) against up to
`gate.n_background` papers drawn with `Random(0)` from the rest of the pool, together weighing as
much as the Seeds. No reader feedback enters it. A paper is a Member at probability 0.5 or more
(`MEMBER_PROBABILITY`); a model whose scores span less than `SEPARATION` separates nothing, so its
topic has no Members; Seeds are nobody's Members. A paper several models accept belongs to one
topic (`membership.choose_topic`): a paper not read yet to the topic with the highest probability;
a read paper to the topic its Screening placed it under (`screenings.topic_id`) when that topic
is active, accepts the paper and has an Interest quota at the paper's venue (any other topic could
never show it), and otherwise to the highest probability. `find_members` recomputes the Members
every run (keeping every accepting topic's probability in `run.accepted`) and moves each unshown
Reserve row, with its Screening, to the topic its paper belongs to now; the stored membership is
that topic's probability. A row whose paper is no longer anyone's Member keeps its topic and
Select skips it.

### Reading

`read_members` ages out feed papers past `arxiv_window_days` (as Explore does), then lists each
topic's unread Members (`read.unread_members`): embedded, never screened, not a feed paper dated
after the run, and at a venue where the topic has an Interest quota (an extra round with `--quota`
replaces the profile's quotas with its one queue). Every Member is read once; `read.max_per_run`
is how many a run reads, over all topics, and the rest wait for the next run. A smaller number
fills the Reserves more slowly, and Diversity is less accurate until a topic is fully read, since
it spreads cards over the labels of papers already read. `paperglean status` shows each topic's
unread Members and how many runs reading them all takes (`read.unread_counts`, from the stored
Membership Models, assuming no new Members arrive). `read_order` orders the candidates over the
round's slots (`read.read_slots`: each topic's Interest slots in the profile's order, with their
quotas and the unshown papers in their Reserves), and the stage screens the first
`read.max_per_run`. It reads slot by slot: the slots take turns in rounds,
a slot taking as many turns in a round as its quota (first every slot's first turn, then the
second turns, and so on); within a round the slots whose Reserve holds the fewest unshown papers
go first, counting what earlier rounds took, ties in the profile's order; a slot with no unread
Member is skipped; within a slot, newest first. So a run's reads are shared among the slots
instead of going to the topics with the newest papers.

Each paper is extracted and screened as on the Explore path: a failed extraction counts
`extract_failed` (a retryable one leaves the paper unread), a non-transient screening error counts
`screen_failed` and marks the paper `screen_failed`, and after `MAX_TRANSIENT_FAILURES` (3) provider
outages in a row the run stops. A screened Member is stored with `path = 'interest'`,
`queue = 'interest.<venue>'`, `queue_topic` its topic, `gate_score` its membership probability,
`passed = 0` and no reject reason, and enters the Reserve (`reserve`: topic, venue, membership,
`read_on`) of the topic it belongs to: the Screening, which read the full text, may move it to another
topic that accepts it, as above. There is no quality gate: Select applies the exclusions.

### Attributes and Select

`update_attributes` calls each attribute's `update(ctx)` once, Diversity, Quality, then Interest,
with each topic's Reserve and published cards in `ctx` ([attributes.md](attributes.md)). Its
statistics go under `attributes.<name>`.

`select_cards` then fills, per topic, the Interest slots that still need cards (`target - cards`,
see below) from the topic's Reserve (`select_cards.select_topic`). Never selected: a paper no
longer a Member of the topic, with a negative-constraint hit (`negative`), without a Quality
(`no_quality`) or with Quality under the profile's `tau_q` (`below_floor`). The slots take turns at
the highest score among the eligible papers of their venue:

```
score = combine(diversity_factor(n), quality_factor(quality), interest_factor(interest))
```

with n the cards the topic has shown with the paper's Diversity label, counting the cards taken
earlier in the round across all of the topic's slots (`paperglean/pipeline/scoring.py`, settings
`select`). Ties go to the higher Quality, then the lower paper id. A card's Screening moves to the
run date with `passed = 1`, the position the topic took it at (`queue_pos`) and its selection
record (`method: select`, the score, factors, raw values, Diversity label and n, the eligible
papers of its venue as `pool`, and the nearest seeds and rated cards); its Reserve row gets
`shown_on`. A slot still short records `missing` and a `reason`: `reserve_empty` (no screened
Member at its venue waits), `all_excluded` (every one is excluded, with the counts) or `ran_out`
(the round took every eligible one).

### Opening a run

`open_run` decides what kind of run this is:

- Without `--force` or `--extra`, a day whose daily run already succeeded returns `None`
  (the CLI prints "Daily already completed"). `--force` runs the daily pass again.
- `--extra` is an extra round only once today's daily run has succeeded; before that it runs as
  the daily run (`job = 'daily'`).
- `--extra --quota <interest|explore>.<venue>=N [--topic ID]` (a `RoundQuota`, validated by
  `select.round_quota`) is an extra round that opens only that queue's slots instead of the
  profile's: `explore.<venue>`, or `interest.<venue>/<topic_id>` for `--topic` or else for each active
  topic, each with quota N. It does not depend on `paths`. Before today's daily run has succeeded it
  fails without writing a row, rather than running as the daily run. Its statistics list only its
  slots, so the next run of the day carries failure counts over only for those.
- Every run (daily, forced or extra) closes every other `running` row of job `daily` or `extra`,
  of any date, as `failed` with the error `Interrupted daily run` or `Interrupted extra round`. The
  run lock guarantees no other daily or extra run of the user is alive, so such a row belongs to a
  process that died. Closing sets `finished_at`, `status` and `error` and leaves `stats_json` as the
  row's last checkpoint stored it. The rows are read for the carry-over below before they are closed.
- Each slot's counters start from the profile's quotas. `screen_failed` and
  `permanent_extract_failed` carry over from the same slot in the day's previous run (daily or
  extra, whatever its status), and `extract_failed` starts at the carried permanent failures.
  When that run stored no `queues` entry, or one whose slots lack integer `screen_failed` and
  `permanent_extract_failed` counts, nothing carries over and one warning names the run id.
- The LLM model setting is checked before any row is written.

### Queue targets and try budgets

`plan_round` refreshes the slot counters: an Explore slot's `screened`, `cards`,
`rejected_negative` and `rejected_low_quality` from all of the day's Explore screenings, an
Interest slot's `cards` from the Reserve rows shown on the run date (every run of the day). Then
`plan_queues` sets, per slot:

| Run | Target (cards at which the slot stops) | Remaining tries (Explore) |
|---|---|---|
| Daily, or `--force` | `quota` | `quota * try_factor - (screened + screen_failed + extract_failed)`, at least 0; 0 when the slot is done |
| Extra round | `cards + quota` | `quota * try_factor` |

An Interest slot takes what it still needs from the Reserve and never screens anything itself, so
its try budget is unused. `adjacent` (and the adjacent cap of `QueuePlan`) belonged to the ranking
gate's Interest candidates and stays 0 for slots filled from the Reserve; Membership, not the
screening's topic, decides whose card a paper is. `pick_candidates` passes the Explore slots'
remaining tries to `select_candidates`, which returns at most that many candidates per slot as
spares.

Two consequences are intended:

- Only a retryable extraction failure of this run counts against an Explore slot's budget; one
  from an earlier run of the day does not carry over (only permanent failures do).
- `--force` re-runs today's daily pass against the daily quotas, and `cards` counts the whole day.
  On a day whose slots are all done it selects and screens nothing new (the read stage still reads
  any unread Members). `plan_round` then logs one warning (`FILLED_NOTICE`) that today's quotas are
  already filled and that `paperglean daily --extra` adds another round. The CLI configures no
  logging handler, so the warning appears on stderr, and a scheduled run writes it to
  `daily.err.log`. Stdout and the stored statistics are unchanged.

### The Explore candidate loop

`screen_candidates` walks the Explore candidates in order:

1. A candidate whose slot is done (`QueuePlan.done`) is skipped without fetching anything.
2. `candidates` is counted, and the full text is extracted. A failed extraction counts
   `extract_failed`, and also `permanent_extract_failed` when the paper's status became
   `extract_failed` (a retryable failure leaves the paper eligible).
3. The paper is screened. A screening error adds its LLM usage. A transient error (provider
   outage) counts `llm_unavailable` and leaves the paper eligible; after
   `MAX_TRANSIENT_FAILURES` (3) outages in a row the run fails with "The LLM provider failed 3
   times in a row". Only a screened paper or a non-transient error resets the count. An extraction
   failure between outages does not, by design: it says nothing about whether the LLM is
   reachable. A non-transient error counts `screen_failed` and marks the paper `screen_failed`.
4. A screening is recorded (`screenings`, and `rejected` status for a negative or low-quality
   paper: Explore keeps its quality gate), the slot counters are refreshed from the day's
   screenings, and the usage is added.

## Checkpoints

`DailyRun.checkpoint()` writes the current statistics to the run's `runs.stats_json`. A run that
dies keeps every step checkpointed before it; the next daily or extra run closes it and keeps those
statistics.

| When | Inside a transaction with |
|---|---|
| Right after the run's row is inserted | — |
| After each feed, whether it succeeded or failed | — |
| After the research map update (covers seeds, embeddings, Membership Models and Members) | — |
| After each failed extraction (read stage and Explore) | — |
| After each provider outage, before the run stops on the third | — |
| After each non-transient screening error | the paper's `screen_failed` status |
| After each read Member | its screening row and its Reserve row |
| After the attributes' updates | — |
| After each topic's selection | its cards' screening and Reserve updates |
| After each recorded Explore screening | the screening row and its `rejected` status |
| At the end (`finish_run`, status `succeeded`) | the day's card numbers |
| On any exception, including Ctrl-C (`finish_run`, status `failed`, `error` set) | — |

Checkpoints store JSON with `ensure_ascii=True` and `finish_run` with `ensure_ascii=False`, so a
non-ASCII feed error reads `\u2014` in a checkpoint and `—` once the run finishes; a run closed as
interrupted keeps the checkpoint's form. Readers parse the JSON, so both are equivalent.

`run_daily` holds an exclusive, non-blocking lock on `<data>/.daily.lock` around the run, so a
second daily or extra run fails at once with "A daily run is already active".

## Statistics schema

`RunStats.to_json()` produces the stored `runs.stats_json` and the value `run_daily` returns (which
`paperglean daily` prints). Keys appear in this order; optional keys only when set.

| Key | Type | Meaning |
|---|---|---|
| `run_date` | `"YYYY-MM-DD"` | The run's date in the profile's timezone. `cards`, `review`, `summary`, the CLI and feed resumption find a day's runs by it |
| `feeds` | object | One entry per enabled feed id, filled by `collect_feed`: `since`, `fetched`, `added`, any feed-specific counters, `completed: true` when collection finished, `error` when it failed |
| `embedded` | int | Papers embedded in this run |
| `embedding_cache_hits` | int | Of those, vectors reused from the shared cache |
| `embedding_retries` | int | Retries the embedding client made |
| `queues` | object | One entry per slot (`interest.<venue>/<topic_id>` or `explore.<venue>`), see below |
| `discovery` | object | `map`: the research map update (`status` is `rebuilt`, `current`, `too_small` or `failed`, with counts or `error`); `labels`: `{labeled, failed}` cluster labels. Each appears once its stage ran |
| `llm` | object | `calls`, `tokens_in`, `tokens_cached`, `tokens_out` for screening and labels |
| `llm_first_call` | object, optional | `tokens_in`, `tokens_cached`, `tokens_out` of the first attempt of the run's first screening that made an LLM call; set once |
| `llm_unavailable` | int, optional | Screenings the provider could not serve. Listed before `llm_first_call` when the first outage came before any counted call |
| `topics` | object, optional | One entry per active topic while the Interest path is on, see below |
| `attributes` | object, optional | Each attribute's `update` statistics by name (`diversity`, `quality`, `interest`) |

A `topics` entry, in stored order:

| Key | Counts |
|---|---|
| `members` | The topic's Members this run |
| `unread` | Members the read stage could screen when it started |
| `read` | Of those, screened into the Reserve this run |
| `extract_failed`, `screen_failed` | Of those, not read: full text not fetched, or screening failed for good |
| `reserve` | The topic's Reserve when Select ran (unshown screened Members that are still Members) |
| `eligible` | Of those, papers Select may take |
| `excluded` | Why the others may not: `below_floor`, `negative`, `no_quality` |
| `cards` | Cards Select took this run |
| `empty` | Slots Select left short: `{slot: {missing, reason[, excluded]}}` |

A `queues` entry, in stored order. An Interest slot fills from the Reserve, so only `cards` and
`quota` move; its reading is counted per topic under `topics`.

| Key | Counts |
|---|---|
| `candidates` | Candidates this run took up |
| `extracted` | Of those, extracted |
| `extract_failed` | Failed extractions this run, plus the carried permanent ones |
| `screened` | Screenings for this slot on the run date (all runs of the day) |
| `screen_failed` | Non-transient screening errors, carried over through the day |
| `rejected_negative`, `rejected_low_quality` | Of the day's screenings, rejected for each reason |
| `cards` | Explore: of the day's screenings, passed. Interest: cards taken from the Reserve on the run date |
| `permanent_extract_failed` | Papers whose extraction failed for good, carried over through the day |
| `quota` | The slot's quota |
| `adjacent` | Of the day's `cards`, Interest cards of the ranking gate that screening placed under another topic or none; they did not count toward `quota`. Always 0 since the Interest path selects from the Reserve. Missing from runs stored before it was added |

Readers: `review.status_report` (recent runs, `queues`, including `adjacent` when stored, `llm`), `summary.read_summary` and
`sources.ingest.feed_errors` (`feeds.<id>.error`), `sources.ingest._feed_since` (`feeds.<id>.since`
and `completed`), `cards` and the CLI's "already completed" check (`run_date`). Runs stored before
feeds became an extension point keep arXiv's entry under a top-level `arxiv` key; the readers
handle both.

The stored statistics must stay compatible: add keys, never rename or drop one.
`tests/test_daily_stats_compat.py` replays four offline scenarios (a normal run, extra rounds and
a forced run, extraction and screening failures with outages, and an interrupted and resumed run)
and compares every `runs` write, the returned statistics, screenings, paper statuses and log lines
with `tests/fixtures/daily/`. After an intended change to the statistics, re-record the fixtures
with `PAPERGLEAN_RECORD_DAILY_FIXTURES=1 uv run python -m pytest tests/test_daily_stats_compat.py`
and review the diff.

## Add a stage

1. Write the stage as a function in `paperglean/daily.py` that takes the `DailyRun` and the
   values it needs, and returns what later stages need. Keep pure logic (no database or network)
   in `paperglean/pipeline/` so it can be tested alone. Read and write the database through
   `Database` methods; any SQL the stage needs goes in `paperglean/store/` (see
   [Where queries live](database.md#where-queries-live)).
2. If it records statistics, add a typed field to `RunStats` (or `QueueStats`) and emit it in
   `to_json()` after the existing keys. Readers of older runs must cope with the key missing.
3. Call it from `_run` at its place in the order. If its work should survive a crash, call
   `run.checkpoint()` after it, inside the same `db.transaction()` as its writes when they must
   agree with the statistics.
4. Test it alone in `tests/test_daily_stages.py`, and update the stage table above. If it changes
   the stored statistics on purpose, re-record the compatibility fixtures.

Stages are not a plugin extension point; plugins extend the run through feeds, venues, fetchers,
embedding providers, LLM backends and rubrics (see [plugins](../plugins.md)).
