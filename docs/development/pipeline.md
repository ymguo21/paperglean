# The daily pipeline

`paperglean daily` (and `paperglean daily --extra`) runs one pass of the feed-to-card pipeline:
collect new papers, train each topic's Membership Model, screen each Interest slot's unread Members one at a
time, best pick first by how much of its topic a paper covers that the topic's recent cards do not (the Interest
loop), pick and screen the Explore candidates, and publish the cards. This page is for contributors who change
that pass. It lists the stages in order, what each reads and writes, where progress is
checkpointed, and the statistics a run stores.
The code lives in two places:

| File | Contents |
|---|---|
| `paperglean/daily.py` | `run_daily` (the run lock), `_run` (the stage list), the stage functions and `DailyRun` |
| `paperglean/pipeline/state.py` | `RunStats`, `QueueStats` and `LlmUsage`: the typed statistics and their stored JSON |
| `paperglean/pipeline/queues.py` | `open_queues` and `plan_queues`: per-slot counters, card targets and try budgets |
| `paperglean/membership.py` | Each topic's Membership Model and its Members (`members`, `assign_members`) |
| `paperglean/read.py` | Each topic's unread Members at its Interest venues, and the age-out of old feed papers |
| `paperglean/pipeline/coverage.py` | The Interest loop's choice: centring, capped coverage, the prior on quality, Interest tiers |
| `paperglean/attributes/` | The Quality and Interest modules the Interest loop uses ([attributes.md](attributes.md)) |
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
    ctx = update_attributes(run, attributes)
    plan = plan_round(run)
    screen_interest(run, attributes, ctx, found, plan)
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
| 5 | `find_members` | `embeddings`, Membership Models, `screenings` (where each screened paper was placed) | Stats: `topics.<id>.members` | Each topic's Members and their probabilities |
| 6 | `update_research_map` | `papers`, `embeddings`, `research_map` | `research_map`, `clusters`, `paper_clusters`. Stats: `research_map` | — |
| 7 | `update_attributes` | Whatever each attribute reads | Whatever each attribute writes. Stats: `attributes.<name>`, `llm` | The `RunContext` the Interest loop uses |
| 8 | `plan_round` | `screenings` of the run date | Stats: `queues.<slot>` counters | `QueuePlan` (targets, remaining) |
| 9 | `screen_interest` | Members, `papers` (venue facts for the prior), `screenings` (the covered sets), `embeddings`, the attributes, plan; full text over HTTP; the LLM | `papers.status` (`aged_out`, `extract_failed`, `screen_failed`, `rejected`), `extractions`, `screenings` (with `selection_json`, method `coverage`). Stats: `topics.<id>`, `queues.<slot>`, `llm`, `llm_first_call`, `llm_unavailable` | — |
| 10 | `pick_candidates` | `papers`, `screenings`, `clusters`, `paper_clusters`, `embeddings`, `feedback`, plan, Membership Models (to sort clusters into core, adjacent and far by interest share, which sets each cluster's prior), Members (left out); each queue ranks its clusters by interest into tiers (`discovery.tier_sizes`, drawn with `discovery.tier_shares`) and, within a tier, discounts clusters by their Explore cards in the last `discovery.recency_days` days, the run date included, and by the run's earlier picks from them (`discovery.recency_discount`); a cluster may give several picks, and a queue with no eligible paper left stays short | `papers.status` (`aged_out` for feed papers past the window) | Explore candidates in screening order |
| 11 | `screen_candidates` | Explore candidates, plan; full text over HTTP; the LLM | `extractions`, `screenings`, `papers.status` (`extract_failed`, `screen_failed`, `rejected`). Stats: `queues.<slot>`, `llm`, `llm_first_call`, `llm_unavailable` | — |
| 12 | `label_new_clusters` | `clusters` behind today's cards; the LLM | `clusters.label`. Stats: `cluster_labels`, `llm` | — |
| 13 | `publish_cards` | `screenings` of the run date | `screenings.card_no`, `papers.status` (`carded`); `runs` row finished as `succeeded` | — |

### Members

A topic's Membership Model (`paperglean/membership.py`) is a logistic regression on the pool
embedding, trained on the topic's Seeds (each weighing `gate.w_seed`) against up to
`gate.n_background` papers drawn with `Random(0)` from the rest of the pool, together weighing as
much as the Seeds. No reader feedback enters it. A paper is a Member at probability 0.5 or more
(`MEMBER_PROBABILITY`); a model whose scores span less than `SEPARATION` separates nothing, so its
topic has no Members; Seeds are nobody's Members. A paper several models accept belongs to one
topic (`membership.choose_topic`): a paper not screened yet to the topic with the highest probability;
a paper the Interest path screened to the topic its Screening placed it under (`screenings.topic_id`) when
that topic is active, accepts the paper and has an Interest quota at the paper's venue (any other topic could
never show it), and otherwise to the highest probability. `find_members` recomputes the Members
every run, keeping every accepting topic's probability in `run.accepted`. Screened Members stay Members: they
are not screened again, but they count in the topic's coverage (below).

### Attributes

`update_attributes` calls each attribute's `update(ctx)` once, Quality then Interest
([attributes.md](attributes.md)), before the Interest loop: Quality refits the calibration the loop's quality
floor applies, and Interest retrains the model its tiers rank by. Their statistics go under
`attributes.<name>`. `attributes.diversity` stays in the statistics as a skipped module with no LLM calls, so
stored runs keep their shape; Diversity labels are retired.

### The Interest loop

`screen_interest` ages out feed papers past `arxiv_window_days` (as Explore does), then lists each topic's
unread Members (`read.unread_members`): embedded, never screened, not a feed paper dated after the run, and at a
venue where the topic has an Interest quota (an extra round with `--quota` replaces the profile's quotas with its
one queue). Each Interest slot (`interest.<venue>/<topic_id>`, in the profile's order: topics, then each topic's
venues) chooses from its topic's unread Members at its venue, with the try budget `plan_queues` gave it.

The slots take turns, one pick each, until each is done (`QueuePlan.done`), has spent its tries or has no unread
Member left. A pick scores the slot's unread Members (`paperglean/pipeline/coverage.py`) and takes the best:

1. **Centring.** A topic's papers lie close together in the embedding space (the median cosine of two Members is
   about 0.8), so raw cosine barely tells them apart. The vectors are made unit length, moved by the mean of the
   topic's Members and Seeds, and made unit length again (`centred`). The kernel K(a, b) is the centred cosine
   floored at 0.
2. **Coverage.** The topic's covered set S holds its Interest cards (passed Interest screenings with the topic as
   `queue_topic`, numbered or not yet) of the last `select.window_days` days up to the run date (every card when
   0), from every venue: all of a topic's slots share it. A paper that failed or was rejected never joins it. A
   Member u is covered up to `select.tau` by its nearest card, and a candidate i gains

   ```
   gain(i) = sum over Members u of w_u * (min(tau, max over S + {i} of K(., u)) - min(tau, max over S of K(., u)))
   ```

   with w_u the Member's membership probability (`Coverage.gains`). Above `tau` a nearer card adds nothing, so one
   cluster of similar papers cannot keep winning.
3. **Prior on quality.** `pre_quality`, 0.6 to 1, is what the venue says about a paper before it is read. A paper
   with a review rating: 0.6 + 0.4 × (0.7 × the rating's mid-rank percentile in its venue edition + 0.3 × its
   decision tier: oral 1, spotlight 0.5, poster 0). Decisions without ratings: oral 1, spotlight 0.85, poster
   0.65. Neither (feeds, journals): 0.8 + 0.1 × the paper date's percentile at its venue. Percentiles rank against
   every paper of the edition or venue in the pool (`pre_qualities`).
4. **Score.** `score = gain × pre_quality`. When no candidate gains anything (S covers the topic up to `tau`), the
   pick is saturated and scores `(1 - max over S of K(i, s)) × pre_quality` instead: the candidate least like every
   card (`fallback`). Ties go to the higher prior, then the lower paper id.
5. **Interest tiers.** Only when the Interest module ranks papers within a topic well enough
   (`Interest.within_topic_auc`, the trained model's `cv_auc_within_topic`, at least `select.min_interest_auc`; a
   neutral model has none): each slot ranks its unread Members by Interest once and cuts them into high, medium and
   low tiers (`select.tier_sizes`), each pick draws a tier with `select.tier_shares` (from a `Random` seeded by the
   run date, run id and slot) and takes the best score in it. A drawn tier with no paper left passes the pick on as
   Explore's tiers do (`discovery.FALLBACK`). Otherwise picks are untiered.

The pick leaves the slot's pool and counts a try and a `candidates`. It is extracted and screened as on the
Explore path: a failed extraction counts `extract_failed` (and `permanent_extract_failed` when the paper's status
became `extract_failed`); a transient screening error (provider outage) counts `llm_unavailable` and leaves the
paper unread for a later run, and after `MAX_TRANSIENT_FAILURES` (3) outages in a row the run stops; a
non-transient error counts `screen_failed` and marks the paper `screen_failed`. A screened paper is recorded with
the Explore path's decision: Quality (calibrated) under the profile's `tau_q`, or a negative-constraint hit, rejects
it (`rejected` status, counted under `topics.<id>.excluded` as `below_floor` or `negative`); otherwise it is a card
and joins the covered set at once. Its Screening has `path = 'interest'`, `queue = 'interest.<venue>'`,
`queue_topic` its topic, `queue_pos` the slot's pick number, `gate_score` its membership probability, and the
selection record (`method: coverage`, the venue, the slot's unread Members as `pool`, `tier`, `score`,
`coverage_gain`, `fallback`, `pre_quality`, `interest`, `membership`, the covered set's size as `covered`,
`nearest_covered` with its title and K, and the nearest seeds and rated cards as `neighbors`).

Membership decides whose card a paper is: a card counts toward its slot whatever topic the screening placed it
under (it is never `adjacent`), and that placement decides the paper's topic in later runs (above). A slot still
short records `missing` and a `reason`: `no_unread` (the topic had no unread Member at its venue), `ran_out` (the
loop screened every one) or `tries_spent` (the slot used its try budget).

Databases from before the loop keep their `reserve` and `diversity_*` tables, unused. A Reserve paper that was
read but never shown has a Screening, so the loop does not screen it again.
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

`plan_round` refreshes the slot counters `screened`, `cards`, `rejected_negative`,
`rejected_low_quality` and `adjacent` from all of the day's screenings of each slot's queue (every run of the
day). Then `plan_queues` sets, per slot:

| Run | Target (cards at which the slot stops) | Remaining tries |
|---|---|---|
| Daily, or `--force` | `quota` | `quota * try_factor - (screened + screen_failed + extract_failed)`, at least 0; 0 when the slot is done |
| Extra round | `cards + quota` | `quota * try_factor` |

The Interest loop screens up to its slot's remaining tries. `adjacent` (and the adjacent cap of `QueuePlan`)
belonged to the ranking gate's Interest candidates and stays 0 for the cards the Interest loop takes; Membership,
not the screening's topic, decides whose card a paper is. `pick_candidates` passes the Explore slots' remaining
tries to `select_candidates`, which returns at most that many candidates per slot as spares.

Two consequences are intended:

- Only a retryable extraction failure of this run counts against a slot's budget; one
  from an earlier run of the day does not carry over (only permanent failures do).
- `--force` re-runs today's daily pass against the daily quotas, and `cards` counts the whole day.
  On a day whose slots are all done it screens nothing new. `plan_round` then logs one warning (`FILLED_NOTICE`) that today's quotas are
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
| After each failed extraction (Interest loop and Explore) | — |
| After each provider outage, before the run stops on the third | — |
| After each non-transient screening error | the paper's `screen_failed` status |
| After the attributes' updates | — |
| After each recorded Interest or Explore screening | the screening row and its `rejected` status |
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
| `attributes` | object, optional | Each attribute's `update` statistics by name (`quality`, `interest`), after `diversity`, which is always `{skipped, llm}` with no calls since Diversity labels were retired |

A `topics` entry, in stored order:

| Key | Counts |
|---|---|
| `members` | The topic's Members this run |
| `unread` | Members the Interest loop could screen when it started |
| `read` | Of those, screened this run |
| `extract_failed`, `screen_failed` | Of those, not screened: full text not fetched, or screening failed for good |
| `reserve` | Always 0: the Reserve is retired (kept for readers of stored runs) |
| `eligible` | The same as `unread` |
| `excluded` | Screened papers that did not become cards and why: `below_floor`, `negative` |
| `cards` | Cards the Interest loop took this run |
| `empty` | Slots the loop left short: `{slot: {missing, reason}}`, reason `no_unread`, `ran_out` or `tries_spent` |
| `covered` | The topic's covered set (its cards of the last `select.window_days` days) when the loop started |
| `tiered` | Whether picks drew Interest tiers |
| `tiers` | Picks per tier drawn (`high`, `medium`, `low`) |
| `fallback` | Picks scored by distance to the covered set because nothing gained coverage |

Runs stored before the Interest loop have no `covered`, `tiered`, `tiers` or `fallback`; their `reserve`,
`eligible`, `excluded` and `empty` describe the Reserve and Select.

A `queues` entry, in stored order.

| Key | Counts |
|---|---|
| `candidates` | Candidates this run took up |
| `extracted` | Of those, extracted |
| `extract_failed` | Failed extractions this run, plus the carried permanent ones |
| `screened` | Screenings for this slot on the run date (all runs of the day) |
| `screen_failed` | Non-transient screening errors, carried over through the day |
| `rejected_negative`, `rejected_low_quality` | Of the day's screenings, rejected for each reason |
| `cards` | Of the day's screenings, passed (runs stored while the Reserve existed: Interest cards taken from it) |
| `permanent_extract_failed` | Papers whose extraction failed for good, carried over through the day |
| `quota` | The slot's quota |
| `adjacent` | Of the day's `cards`, Interest cards of the ranking gate that screening placed under another topic or none; they did not count toward `quota`. Always 0 since the Interest path chooses by Membership. Missing from runs stored before it was added |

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
