# The daily pipeline

`paperglean daily` (and `paperglean daily --extra`) runs one pass of the feed-to-card pipeline:
collect new papers, train the interest gates, pick candidates for each queue, screen them with the
language model and publish the ones that pass as cards. This page is for contributors who change
that pass. It lists the stages in order, what each reads and writes, where progress is
checkpointed, and the statistics a run stores.

The code lives in two places:

| File | Contents |
|---|---|
| `paperglean/daily.py` | `run_daily` (the run lock), `_run` (the stage list), the stage functions and `DailyRun` |
| `paperglean/pipeline/state.py` | `RunStats`, `QueueStats` and `LlmUsage`: the typed statistics and their stored JSON |
| `paperglean/pipeline/queues.py` | `open_queues` and `plan_queues`: per-slot counters, card targets and try budgets |
| `paperglean/pipeline/facets.py` | Facet clustering, matching across rebuilds, `FacetAllocator` and the coverage measure; pure functions |
| `paperglean/facets.py` | `update_facets`, `recent_cards` and `coverage`: the facets stored per topic and the cards counted against them |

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
    models = train_gates(run, client, seed_resolver, gate_dir, seeds)
    scores = score_papers(run, models)
    update_research_map(run)
    facets = update_topic_facets(run, models)
    theses = update_topic_theses(run, facets)
    plan = plan_round(run)
    candidates = pick_candidates(run, scores, plan, models=models, facets=facets, theses=theses)
    screen_candidates(run, candidates, plan, theses)
    label_new_clusters(run)
    publish_cards(run, facets)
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
| 4 | `train_gates` | `papers`, `embeddings`, `feedback`, `screenings`, seeds | `data/gate/<topic_id>.yaml`, `data/gate/models/` (each topic's gate and its membership model) | Gate models, or `None` |
| 5 | `score_papers` | `papers`, `embeddings`, gate models | — | Pool scores |
| 6 | `update_research_map` | `papers`, `embeddings`, `research_map` | `research_map`, `clusters`, `paper_clusters`. Stats: `research_map` | — |
| 7 | `update_topic_facets` | `embeddings`, `topic_facets`, `topic_facet_builds`, gate models (membership), the map's status this run | `topic_facets`, `topic_facet_builds` (on a rebuild). Stats: `facets.<topic>` | Facets per topic |
| 7b | `update_topic_theses` | `screenings` (the topic's published cards), `feedback`, `theses`, `thesis_cards`, `thesis_upkeep`, `embeddings`, facets; the LLM for the upkeep call | `theses`, `thesis_cards`, `thesis_upkeep`. Stats: `theses.<topic>`, `llm` | Theses and facet weight factors per topic |
| 8 | `plan_round` | `screenings` of the run date | Stats: `queues.<slot>` screening counters | `QueuePlan` (targets, remaining) |
| 9 | `pick_candidates` | `papers`, `screenings` (and each topic's cards of the last `facets.recent_days` days), `clusters`, `paper_clusters`, `embeddings`, `feedback`, pool scores, plan, facets and their weight factors, gate models (to score every map paper once and sort clusters into core, adjacent and far by interest share) | `papers.status` (`aged_out` for feed papers past the window). Stats: `facets.<topic>.picks` | Candidates in screening order |
| 10 | `screen_candidates` | Candidates, plan, theses; full text over HTTP; the LLM | `extractions`, `screenings` (with the thesis label and what it withheld), `papers.status` (`extract_failed`, `screen_failed`, `rejected`). Stats: `queues.<slot>`, `llm`, `llm_first_call`, `llm_unavailable` | — |
| 11 | `label_new_clusters` | `clusters` behind today's cards; the LLM | `clusters.label`. Stats: `cluster_labels`, `llm` | — |
| 12 | `publish_cards` | `screenings` (the run date's, and each topic's last on-topic cards), `embeddings`, facets | `screenings.card_no`; `runs` row finished as `succeeded`. Stats: `facets.<topic>.recent` | — |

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

`plan_round` refreshes `screened`, `cards`, `rejected_negative`, `rejected_low_quality` and
`adjacent` from all of the day's screenings, then `plan_queues` sets, per slot:

| Run | Target (on-topic cards at which the slot stops) | Adjacent cap (adjacent cards at which the slot stops) | Remaining tries |
|---|---|---|---|
| Daily, or `--force` | `quota` | `quota` | `quota * try_factor - (screened + screen_failed + extract_failed)`, at least 0; 0 when the slot is done |
| Extra round | `cards - adjacent + quota` | `adjacent + quota` | `quota * try_factor` |

A slot's progress toward its target is its on-topic cards, `cards - adjacent` (`QueueStats.on_topic`).
An adjacent card is a passed Interest screening whose `topic_id` is not its `queue_topic` (another
topic, or none): screening placed the paper outside the topic whose queue picked it. It is still
published as a card, but it does not fill that topic's slot, so the slot keeps screening for an
on-topic paper, until the round has given it `quota` adjacent cards. A slot is *done* when it
reaches its target or its adjacent cap, whichever comes first (`QueuePlan.done`, used by
`plan_queues`, `screen_candidates` and the `FILLED_NOTICE` check), so a round shows at most
`2 * quota` cards per slot. The try budget applies on top and does not change, so a slot never
makes more LLM calls than `quota * try_factor` per day (or per extra round). Explore slots have no
queue topic and count no adjacent cards, so only their target stops them.

`pick_candidates` passes the remaining tries to `select_candidates`, which returns at most that many
candidates per slot as spares.

Two consequences are intended:

- Only a retryable extraction failure of this run counts against the budget; one from an earlier
  run of the day does not carry over (only permanent failures do). A temporary failure should not
  use up the day's budget, and the paper is tried again.
- `--force` re-runs today's daily pass against the daily quotas, and `cards` counts the whole day.
  On a day whose slots are all done (each has its on-topic cards or its adjacent cap) it screens
  nothing new. `plan_round` then logs one
  warning (`FILLED_NOTICE`) that today's quotas are already filled and that `paperglean daily
  --extra` adds another round. The CLI configures no logging handler, so the warning appears on
  stderr, and a scheduled run writes it to `daily.err.log`. Stdout and the stored statistics are
  unchanged.

### Topic facets and Interest picks

The gate decides which papers belong to a topic; facets decide which of them a topic shows. Each topic has
two models (`gate.train_gate`): the gate, trained on seeds, feedback (capped by `gate.feedback_cap` relative to
the seeds) and negatives, which scores and ranks papers; and a membership model, the same fit without the
feedback positives, so ratings and deep marks, which only shown cards can get, never narrow the topic.

`update_topic_facets` scores every paper with a vector with each topic's membership model; those at
`MEMBER_PROBABILITY` (0.5) or more are the topic's members. It rebuilds a topic's facets when the research map
was rebuilt this run, when the topic has none, when the embedding space changed, after `discovery.rebuild_days`,
or when the member count moved by more than 20% since the last build. A rebuild clusters the members into at
most `facets.max_facets` facets of about 15 members or more (k-means, seeded, so the same members give the same
facets), and gives each new facet the id of the old facet whose members it mostly shares (Hungarian matching on
shared members; at least half of the smaller facet). Unmatched old facets are retired, not deleted. Between
rebuilds the stored centroids place the members.

A topic that declares `facets` in the profile is built around them (`pipeline.facets.anchor_facets`). Each declared
facet with at least one seed in the pool is anchored at the mean of its seeds and claims the members at least as
close to its anchor as its seeds are to one another (the lowest cosine of a seed to the mean of the facet's other
seeds; a one-seed facet uses the median of the others' radii). The members no declared facet claims are clustered
into discovered facets, so that the topic has at most `facets.max_facets` facets unless it declares more. Each
declared centroid is then the mean of its seeds and claimed members, every member goes to its nearest centroid,
and each declared facet's seeds stay pinned to it. A declared facet keeps its stored id by its id in the profile
(`topic_facets.declared_id`) and is labelled with its name; a signature of the declared facets (ids, names and
seed papers) is stored with the build, and a change to it rebuilds the topic's facets. The membership model is
trained on the union of the facets' seeds and the topic's own `seeds`, each seed weighing the same.

A topic without members gets no facets, even when it declares some, and its Interest picks keep the plain score
order; a failure of the stage is logged and recorded as `facets: {"error": ...}`, and the Interest picks keep the
plain score order too.

`select_candidates` gives each topic a `FacetAllocator` shared by every venue of the run. A slot's next pick
takes the facet with the highest Sainte-Laguë priority `share / (2 * shown + 1)` among the facets that still have
a member paper in the venue's pool, then that facet's best paper by the gate's score. `share` is the facet's
weight over the topic's: its member count, or, in a topic that declares facets, its member count raised to
`facets.mass_exponent` and rescaled to the same total (`pipeline.facets.allocation_weights`), and `shown` counts the topic's cards of the last `facets.recent_days` days in that
facet plus this run's picks; each card is placed in the current facets by its vector, so the counts do not
depend on stored facet ids and carry over when facets are split, merged or renumbered. A topic's cards are its
passed screenings placed under it, from any path, and the passed Interest screenings its queue picked (adjacent
cards included). While exploration picks are fewer than `facets.explore_share` of the topic's recent facet picks
(read back from the stored `selection.facet.explore`) plus this run's, an exploration pick is owed. It goes to the
*target*: the facet with the fewest recent cards among those with a member paper in any venue the topic's
Interest queues read this run. When the target has no available paper in the current venue, the pick is a
proportional one and the exploration pick stays owed for a later venue or run, so a small pool such as the day's
arXiv papers, which holds few facets, does not take the exploration picks for itself. A slot's first `quota`
picks count as shown for the rest of the run; its spares follow a copy of the allocator, so they spread over facets
too without counting against them in the next venue.

A topic with facets never takes a paper outside its membership boundary. When no facet has an available member
paper in the venue, the slot gets no further candidates, even with try budget left, and `pick_candidates` marks it
`out_of_members`. The candidates it did get are screened as usual. The mark is a record, not a state that ends the
slot: each later run of the day (forced or extra) selects for the slot again and sets the mark from what it finds,
so a venue that has gained papers of the topic since (a feed collected again, a venue ingested) fills the slot,
and one that has not costs nothing because it yields no candidates. A forced run whose open slots all yield none
logs `FILLED_NOTICE`, as `plan_round` does when they are all done. A topic's Interest quota is therefore an upper
bound per venue, reached only when the venue holds enough of its papers. A topic without facets (no membership model, a model that separates nothing, or a failed facet
update) keeps its plain score order. Try budgets, disjoint queues and the order of slots are unchanged, and the
output is deterministic for a given database state and run date.

A card counts as shown for a facet only when it belongs to the topic: screening placed it under the topic, or its
paper is a current member. A card screening placed elsewhere is not charged to its nearest facet.

### The candidate loop

`screen_candidates` walks the candidates in order:

1. A candidate whose slot is done (`QueuePlan.done`: `on_topic` has reached the target, or
   `adjacent` the adjacent cap) is skipped without fetching anything.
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
   paper, or one withheld as a repeat), the slot counters are refreshed from the day's screenings, and the usage
   is added.

### What the reader already knows: theses

`update_topic_theses` keeps each active topic's theses (`paperglean/theses.py`). A thesis is the claim a researcher
would use to summarise a line of work in one sentence (a survey's section heading, the point of a talk), in the
field's terms, keeping the phenomenon and the family of models and dropping any one paper's task, data assumption
and proof technique. Every card the topic published (screening placed it under the topic) is filed under one
thesis, read or not, with its relation (`new`, `advance`, `variant`, `repeat`) and one line on what it added; the
reader's read state stays on the card. A card screened with a thesis label is filed under the thesis it named, or
under the one it proposed. Cards screened without one wait for the upkeep call: one LLM call per topic that, for a
topic with waiting cards and no theses, groups them into theses at once, and otherwise runs on the research map's
schedule (the map was rebuilt this run, or `discovery.rebuild_days` passed since the last call) when cards are
waiting or the list changed, filing the waiting cards and merging, splitting, moving and rewriting theses. A failed
call changes nothing. Each thesis is placed in the facet most of its cards fall in.

The stage also weighs each facet: saturation, `1 - (variant + repeat) / (labelled + 2)` over the facet's labelled
screenings of the last `theses.window_days`, never below `theses.saturation_floor`; and rest, 0 for
`theses.rest_days` after the reader marked one of the facet's cards "seen enough of this sub-area", then 0.5 until a
screening in the facet is labelled `new` or `advance`. `select_candidates` multiplies the facet's allocation weight
by the product (`facet_factors`); a facet at 0 takes no picks, not even exploration ones, and the factor is
recorded in the selection as `facet.weight_factor`.

For an Interest candidate whose topic has theses, `screen_candidates` sends them (all of them up to
`theses.max_sent`; beyond that the candidate's facet first), each with the "what it added" lines of its
`theses.recent_lines` newest cards, after the paper in the request's input, and the output schema gains `thesis`
(`paperglean/screen/theses.py`): the known thesis the paper's main claim is an instance of or a proposed new one,
its relation, and what the paper adds. The instructions, the prompt's cached prefix, do not change. `decide` then
withholds a paper that passed and that screening placed under the queue's topic when it is a repeat
(`thesis_withheld: repeat`), a variant of a thesis that already had `theses.variant_limit` published variants in
the window (`limit`), or anything but a new thesis on a thesis the reader marked "seen enough" (`seen_enough`). A
withheld paper is rejected with the reason `repeat`, counted as `rejected_repeat`, and does not fill its slot, so
the slot tries its next spare within its try budget. Variants are counted against the active thesis after merges.
Explore candidates, and topics with no theses, are screened and decided as before. `paperglean theses withheld`
lists what was withheld and why.

## Checkpoints

`DailyRun.checkpoint()` writes the current statistics to the run's `runs.stats_json`. A run that
dies keeps every step checkpointed before it; the next daily or extra run closes it and keeps those
statistics.

| When | Inside a transaction with |
|---|---|
| Right after the run's row is inserted | — |
| After each feed, whether it succeeded or failed | — |
| After the research map update (covers seeds, embeddings, gates and scores) | — |
| After the topic facet update | — (`replace_topic_facets` commits each topic's rebuild on its own) |
| After the thesis update | — (each topic's filed cards and each upkeep call commit on their own) |
| After each failed extraction | — |
| After each provider outage, before the run stops on the third | — |
| After each non-transient screening error | the paper's `screen_failed` status |
| After each recorded screening | the screening row and its `rejected` status |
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
| `theses` | object, optional | Set once `update_topic_theses` ran: per topic, `filed` (newly published cards filed from their labels), `upkeep` (what the upkeep call changed, `{filed, created, merged, moved, rewritten}`, or `{failed: true}`, when it ran), `theses` (how many), `unfiled` (cards waiting for the upkeep call) and `facets` (each facet whose weight factor is below 1, by id); `{"error": ...}` when the stage failed. Missing from runs stored before it was added |
| `facets` | object, optional | Set once `update_topic_facets` ran: one entry per active topic with a membership model, see below, or `{"error": ...}` when the stage failed. Missing from runs stored before facets existed |

A `facets` entry, in stored order:

| Key | Meaning |
|---|---|
| `status` | `rebuilt`, `current` or `no_members` (then no further keys but `facets: 0` and `members: 0`) |
| `facets` | The topic's facets this run |
| `members` | Papers the membership model scores at 0.5 or more |
| `declared` | Declared facets with a seed in the pool; only for topics that declare facets |
| `picks` | Candidates per facet id (string keys), member picks only; set by `pick_candidates` |
| `recent` | The collapse indicator over the topic's last 20 on-topic cards, set by `publish_cards`: `cards`, `largest_facet`, `largest_share`, `largest_mass_share` (that facet's share of the members) and `facets_covered` |

A `queues` entry, in stored order:

| Key | Counts |
|---|---|
| `candidates` | Candidates this run took up |
| `extracted` | Of those, extracted |
| `extract_failed` | Failed extractions this run, plus the carried permanent ones |
| `screened` | Screenings for this slot on the run date (all runs of the day) |
| `screen_failed` | Non-transient screening errors, carried over through the day |
| `rejected_negative`, `rejected_low_quality` | Of the day's screenings, rejected for each reason |
| `cards` | Of the day's screenings, passed |
| `permanent_extract_failed` | Papers whose extraction failed for good, carried over through the day |
| `quota` | The slot's quota |
| `adjacent` | Of the day's `cards`, Interest cards that screening placed under another topic or none; they do not count toward `quota` (always 0 for Explore). Missing from runs stored before it was added |
| `out_of_members` | The slot's venue ran out of papers that belong to its topic (an Interest slot of a topic with facets) when this run selected its candidates; the candidates it got are screened. Set by each run that selects for the slot, carried over from the day's previous run otherwise. Always false for Explore. Missing from runs stored before it was added |
| `rejected_repeat` | Of the day's screenings, withheld for what the reader already knows (reject reason `repeat`). Missing from runs stored before it was added |

Readers: `review.status_report` (recent runs, `queues`, including `adjacent` when stored, `llm`, and
`facets.<topic>.recent` of the newest succeeded run that has it, which it flags as `facet_collapse` per
`facets.collapsed`), `summary.read_summary` and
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
