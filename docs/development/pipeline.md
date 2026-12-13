# The daily pipeline

`paperglean daily` and `paperglean daily --extra` collect new papers, train the Membership Models, update
the Research Map, then pick and screen papers through a single loop shared by the Interest and Explore paths.
This page describes each stage, its checkpoints and the statistics it stores.

The main modules are:

| File | Contents |
|---|---|
| `paperglean/daily.py` | `run_daily` (the run lock), `_run` (the stage list), the stage functions and `DailyRun` |
| `paperglean/pipeline/state.py` | `RunStats`, `QueueStats` and `LlmUsage`: the typed statistics and their stored JSON |
| `paperglean/pipeline/queues.py` | `open_queues` and `plan_queues`: per-slot counters, card targets and try budgets |
| `paperglean/membership.py` | Each topic's Membership Model and its Members (`members`, `assign_members`) |
| `paperglean/read.py` | Each topic's unread Members at its Interest venues, and the age-out of old feed papers |
| `paperglean/pipeline/coverage.py` | Centring, capped coverage, pre-read quality (edition bands and percentiles) and Interest tiers |
| `paperglean/pipeline/selection.py` | Scoring universes, the shared covered set and the read-only `paper_scores` entry point |
| `paperglean/attributes/` | The Quality and Interest modules both paths use ([attributes.md](attributes.md)) |
| `paperglean/select.py` | The round's queues (`quota_queues`), the venue pool (`venue_pool`) and the Explore candidates |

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
    relabel_other_cards(run, models, found)
    update_research_map(run)
    attributes = load_attributes(settings)
    ctx = update_attributes(run, attributes, found, models)
    regate_rejections(run)
    plan = plan_round(run)
    screen_slots(run, attributes, ctx, plan)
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
| 1 | `collect_feeds` | OpenReview token cache; each feed in the profile's `feeds`; `runs` (where each feed resumes) | `papers` (new feed papers, matched to stored ones by title and identifiers, see [database.md](database.md#matching-the-same-paper)). Stats: `feeds.<id>`, plus `feeds.<id>.error` when a feed fails and `feeds.<id>.match_conflicts` when matching rules disagreed | — |
| 2 | `resolve_seeds` | Profile seeds; the seed resolver (arXiv, OpenReview, Semantic Scholar, OpenAlex) | `papers` (seed papers) | Seeds per topic and ref |
| 3 | `embed_new_papers` | `papers` without a vector; the shared embedding cache | `embeddings`, `papers.status` (`embedded`), `user/shared/embeddings.sqlite3`. Stats: `embedded`, `embedding_cache_hits`, `embedding_retries` | — |
| 4 | `train_membership_models` | `papers`, `embeddings`, `screenings` (screening agreement), seeds | `data/gate/<topic_id>.yaml`, `data/gate/models/` | Membership Models, or `None` |
| 5 | `find_members` | `embeddings`, Membership Models, `screenings` (where each screened paper was placed) | Stats: `topics.<id>.members` | Each topic's Members and their probabilities |
| 6 | `relabel_other_cards` | Membership Models and Members, `topic_activations`, passed `screenings` shown as Other | `screenings.relabeled_topic`, `topic_activations`. Stats: `relabeled` | — |
| 7 | `update_research_map` | `papers`, `embeddings`, `research_map` | `research_map`, `clusters`, `paper_clusters`. Stats: `research_map` | — |
| 8 | `update_attributes` | Feedback, embeddings, Cluster kinds and Quality scores | `data/interest.json` validation report and Quality calibration. Stats `attributes.<name>`, `llm` | `RunContext` with Members and Membership Models |
| 9 | `regate_rejections` | Screenings rejected for `low_quality` in the coverage window; the Quality calibration | `screenings` (`passed`, `reject_reason`, `card_no`), `papers.status` (`rejected` → `carded`). Stats `regated` | — |
| 10 | `plan_round` | Screenings of the run date | Per-Slot counters under `queues.<slot>` | `QueuePlan` |
| 11 | `screen_slots` | Members, venue facts, covered Cards, embeddings, attributes and plan. Full text and the Screening provider | Screenings and selection records, extractions and paper statuses. Stats `topics.<id>`, `queues.<slot>`, `llm`, `llm_first_call`, `llm_unavailable` | — |
| 12 | `label_new_clusters` | Clusters behind today's Explore Cards | Cluster labels. Stats `cluster_labels`, `llm` | — |
| 13 | `publish_cards` | Passed Screenings of the run date | Card numbers and `carded` status. Finishes the run as `succeeded` | — |

### Members

A topic's Membership Model (`paperglean/membership.py`) is a logistic regression on the pool
embedding, trained on the topic's Seeds (each weighing `gate.w_seed`) against up to
`gate.n_background` papers drawn with `Random(0)` from the rest of the pool, together weighing as
much as the Seeds. No reader feedback enters it. A paper is a Member at probability 0.5 or more
(`MEMBER_PROBABILITY`); a model whose scores span less than `SEPARATION` separates nothing, so its
topic has no Members; Seeds are nobody's Members. A paper several models accept belongs to one
topic (`membership.choose_topic`): a paper not screened yet to the topic with the highest probability;
a paper the Interest path screened to the topic its Screening placed it under (`screenings.topic_id`) when
that topic is active, accepts the paper and has an Interest queue that picks from the paper's venue (any other
topic could never show it), and otherwise to the highest probability. The venue is the Screening's queue's
(`interest.arxiv`, or `interest.iclr` from before the published queue), or for `interest.published` the paper's
own (`read.screened_venue`). `find_members` recomputes the Members
every run, keeping every accepting topic's probability in `run.accepted`. Screened Members stay Members: they
are not screened again, but they count in the topic's coverage (below).

### A topic's first activation

A Card's topic on the page is its Screening's, and a Screening only knows the topics active when it ran, so a
Card from before a topic existed stays **Other** even when it belongs there. The first run that trains a topic's
Membership Model while it is active (`relabel_other_cards`) moves to it the passed Screenings shown as Other
whose paper is now its Member or one of its Seeds (Seeds are nobody's Members, and a topic proposed by `discover`
often takes them from such Cards), records the topic in `topic_activations` with the count, and never moves
Cards for it again, even after it is deactivated and activated again. A topic any Screening named before topics were
recorded (schema version 6) counts as activated already. No LLM is called: Membership decides, as it does for
every unread paper. The move sets `screenings.relabeled_topic` and keeps the Screening's own `topic_id`. Queries
that label a Card by topic read `SHOWN_TOPIC` (the moved topic, else the Screening's): the Cards page and its
summary, `discover`, the quality review and the map's Cards. Membership preferences (`placed_topics`), the
Screening agreement behind `screening_often_disagrees`, selection, coverage and the Interest model, which counts
a Card for the Slot that picked it, read the Screening or nothing, so the move changes none of them.

### Attributes

`update_attributes` calls Quality and then Interest once per run. Quality refits the calibration applied at
Screening, one per contribution profile from the scores of that profile's papers. Interest computes from feedback on both paths and validates each Interest Topic on its own Cards and
Explore as a whole. The results appear
under `attributes.<name>` with the report fields described in [Attributes](attributes.md). `attributes.diversity`
remains a skipped entry with zero LLM usage for readers of stored statistics.

### Re-gating

`regate_rejections` runs once per daily or extra run, after the attributes and before the pick loop. It takes
every Screening rejected for `low_quality` whose run date falls in the coverage window (the last `select.window_days`
calendar days through the run date; every date when it is zero) and whose paper is still `rejected`, composes its
Quality with the current `quality` settings, applies its profile's calibration that `update_attributes` just refitted, and decides it
again with the profile's current `tau_q` by the same rule as `paperglean/decide.py` (`reject_reason`). A Screening
that now passes becomes a Card: `passed = 1`, `reject_reason` cleared, numbered under its own run date after that
date's existing Cards (`assign_card_numbers`), and its paper moves from `rejected` to `carded`
(`Database.card_rejected_paper`, the only way out of `rejected`; `STATUS_TRANSITIONS` keeps it terminal). The new
Cards are in the covered set S of the pick loop that follows, and a re-gated Card of the run date counts toward its
Slot like any other. Negative-constraint rejections stay rejected, and a raised floor never unpublishes a Card. The
stage stores `regated` and checkpoints in the same transaction as its writes.

### The pick loop

`screen_slots` ages out feed papers past `arxiv_window_days`, then opens Interest Slots in profile Topic order
and the order of each Topic's `interest` (`read.interest_queues`), followed by Explore Slots in profile venue
order. A Topic has one Interest Slot per daily feed with a positive count (`interest.arxiv/<topic_id>`), drawing
from its unread Members at that feed, and one for its published papers (`interest.published/<topic_id>`) while its
published count is positive, drawing from its unread Members at every venue in `published.venues` as one pool:
no venue has a share, the pick below ranks the whole pool, and each pick's `selection.venue` records its paper's
venue. There is one Explore Slot per Explore set (`explore.colt`, `explore.jmlr+icml`), drawing from all the set's
venues as one pool in the same way, its picks also recording their venue. Explore Slots draw from embedded papers that have never been screened and
are outside the Topics' Members and Seeds. A conference paper whose edition has in-venue signal enters when its
edition percentile (step 3) is at least `select.explore_min_percentile` (0.9); every paper of an edition without
in-venue signal (such as COLT) and every journal paper enters. Daily feeds have Interest Slots only.

Each Slot takes one pick per round in that order until it fills its target, spends its try budget or exhausts
its candidate pool.

1. **Interest tier.** Rank each Slot's papers once by Interest (I) when its Topic validates on its own Cards
   (`Interest.ranked_topics`), or for an Explore Slot when Explore validates. Otherwise rank by the prior. The
   Interest prior is constant within a Topic, so the Slots of a Topic that does not validate make untiered picks.
   Resolve ties with the Slot's seeded shuffle. Each tier starts at the top of the ranking and contains
   the tiers above it. For an opening pool of `n` papers, high includes `ceil(tier_reach.high * n)` with
   a floor of `tier_step`. Medium includes `ceil(tier_reach.medium * n)` with a floor of high's size plus
   `tier_step`. Both sizes are capped at `n`, and low includes all `n`. With the defaults, a 12-paper Slot
   has windows of 5, 10 and 12 papers.
   Each pick draws high, medium or low with `select.tier_draws` (50%, 20%, 30%). It considers the
   remaining papers in the drawn window. An exhausted high widens to medium and then low, and an
   exhausted medium widens to low. The original ranks and window boundaries stay fixed for the Slot.
   A higher-ranked paper belongs to every window containing a lower-ranked paper. The shuffle and draws
   use the run date, run id and Slot key as a seed.
2. **Diversity (d).** The shared covered set S is every passed Screening from either path through the run date
   during the last `select.window_days` calendar days, plus Cards that pass earlier in the current round.
   Zero days counts all past Cards. The Interest universe is the Topic's Members at all venues, weighted
   by their Membership probabilities. Its centring anchor is Members and Seeds. The Explore universe is the
   embedded papers at the profile's Explore venues that are outside all Topic memberships, including posters
   and previously screened papers. Explore centres on the full embedded pool and weights each paper equally.
   A one-venue Explore override also includes its venue in that round's universe.
   In each space, take unit vectors, subtract the mean of the unit anchor vectors, then normalise again.
   K is cosine in that space floored at zero. Each universe's tau is `select.tau_percentile` of the
   nearest-other-paper similarities within it. For large universes, sample 3,000 query rows against the full
   universe with a fixed seed. Universes of size zero or one use tau zero.

   ```
   cover(u | S) = min(tau, max over s in S of K(s, u))
   gain(i | S) = sum over u of weight(u) * (cover(u | S + {i}) - cover(u | S))
   d(i) = gain(i | S) / G
   ```

   Compute G once per run and universe as the maximum gain over the whole universe given the run's initial S.
   If every candidate in the selected window has zero gain, use novelty, `1 - max over S of K(i, s)`, divided by
   the window's maximum novelty. A zero maximum novelty gives zero diversity. `paper_scores` evaluates a list
   for a run date without network calls or database writes. It uses the same scoring functions as the loop.
   Novelty normalisation uses the requested embedded papers in each universe when called outside the loop.
3. **Pre-read quality (q).** q is the paper's estimated percentile among the papers of its venue edition
   (venue, year) in the pool, on 0–1. The edition is ranked by decision first, then reviewer rating. Its decision
   bands are oral, spotlight and a base band holding everything else (poster, untiered, none). Each band covers a
   percentile interval as wide as its share of the edition, counting every paper of the edition, stacked from the
   bottom: base, spotlight, oral. Inside a band, rated papers spread by `rating_mean` mid-rank,
   `lower + width * (rank - 0.5) / n_rated`; a paper without a rating takes the band's midpoint, and so does every
   paper of a band without ratings. NeurIPS 2026 with 113 orals, 291 spotlights and 7,492 posters gives oral
   [0.986, 1], spotlight [0.949, 0.986] and poster [0, 0.949]; ICML 2026 has no ratings, so its spotlights have
   0.958 and its posters 0.458. An edition whose papers all share one band and have no rating (journals, COLT, the
   arXiv feed) has no in-venue signal: its papers take the venue's quality from `select.venue_quality`, the
   percentile among accepted ICLR, ICML and NeurIPS papers that a typical paper of the venue matches (bundled: JMLR
   0.85, Nature Machine Intelligence 0.9, the arXiv feed 0.3; 0.5 for any venue it does not name). The card page and
   the map show q × 100 as **Quality percentile**, d as **Coverage gain** and the Screening's 1–5 score as
   **Quality**. Within one Slot a constant venue
   quality does not change the pick; it changes q on Cards and comparisons across venues. Paper date plays no part.
   The ordering and the bands are fixed in code (`edition_percentiles`, `edition_bands`) and have no settings.
4. **Pick score.** Both signals are ranked within the drawn window's candidates before they are weighted.
   `d_rank` is the mid-rank percentile, `(rank - 0.5) / n` with ties sharing their average rank, of each
   candidate's coverage gain, or of its novelty `1 - max over S of K(i, s)` when the window fell back to
   novelty; `q_rank` is the same percentile of q. A single candidate, or a window whose values are all equal
   (such as a journal Slot's q), ranks 0.5, so that signal does not change the pick. Weighted mode scores
   `(1 − λ) * d_rank + λ * q_rank` using `select.quality_weight` for λ and breaks score ties by raw q.
   Diversity mode sets λ to zero: the highest gain, with ties broken by q. Quality mode sets λ to one,
   places zero-gain papers last, and breaks ties by d. The final tiebreaker is the lower paper id. Ranking
   both makes λ mean the same trade on both paths: d alone is divided by the universe's G and q is
   absolute, so on raw values Explore's q (its candidates all sit near the top of their editions) barely
   moved the pick while the Interest path's q outweighed d. An offline replay of one reader over 14 days
   found that at λ 0.5 ranking both keeps 82% of the quality gain and 84% of the novelty on Explore, and 73% and
   62% on the Interest path, against 18% and 52%, and 88% and 54%, on raw values.
5. **Screening.** The pick leaves the Slot's pool and counts a try. Its full text comes from the fetchers of
   the route its venue declares (`fulltext.ml` or `fulltext.ai4bio`), text only (`figures=False`). An extraction
   failure counts `extract_failed`, plus `permanent_extract_failed` when the paper became `extract_failed`. A
   failure is permanent only when every fetcher failed for good; on the `ai4bio` route, a paper published fewer
   than `fulltext.retry_days` days before the run date also stays `embedded`, since journal articles reach PubMed
   Central weeks after PubMed lists them (`extract.sections.not_yet_available`). A non-transient
   Screening error increments `screen_failed` and marks the paper `screen_failed`. A provider outage
   increments `llm_unavailable` for the Slot and the run. Three consecutive outages stop the run. A
   completed Screening or non-transient Screening error resets the count. Extraction failures leave the
   count as it is. The calibrated Quality floor `tau_q` and negative constraints decide whether a
   Screening passes. Rejected Screenings retain their `passed = 0` and `reject_reason`. Only passes join S,
   immediately, so subsequent Slots on either path can see the Card.

Each pick records `selection_json` with `method: coverage`, path, venue, drawn tier, mode, λ, d, q, I and its
prior and evidence weight, score, gain, G, tau, novelty fallback, S size, the nearest covered Card with its
similarity and the nearest Seeds and rated Cards. `diversity` (d normalised by G, or by the window's largest
novelty) and `pre_quality` (q) keep their meanings; `score` is the rank-based score, and `diversity_rank` and
`quality_rank` are the window ranks it was made of (missing on Cards picked before they were recorded). `tier_size` counts the papers still in the drawn window
at pick time. It is zero when the window widened and null for an untiered pick.
Explore records Cluster id and kind for labelling and hit
rates. Interest Cards count toward the Membership Slot that picked them and keep the Screening's own Topic
placement. An Interest Slot still short reports `no_unread`, `ran_out` or `tries_spent`.

The database keeps the historical Reserve and Diversity tables. A Reserve paper with a Screening stays screened.

### Opening a run

`open_run` decides what kind of run this is:

- Without `--force` or `--extra`, a day whose daily run already succeeded returns `None`
  (the CLI prints "Daily already completed"). `--force` runs the daily pass again.
- `--extra` is an extra round only once today's daily run has succeeded; before that it runs as
  the daily run (`job = 'daily'`).
- `--extra --quota interest.<published|feed id>=N [--topic ID]` or `--extra --quota explore.<venue>[+<venue>...]=N`
  (a `RoundQuota`, validated by `select.round_quota`) is an extra round that opens only that queue's
  slots instead of the profile's: `explore.<set>`, or `interest.<name>/<topic_id>` for `--topic` or else
  for each active topic (`select.round_topics`; for `published`, each one that lists published venues, which
  it picks from even when its published count is 0), each with quota N. An Interest round for a single
  conference or journal is refused. It does not depend on `paths`. Before today's daily run has succeeded it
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

Both paths spend their own Slot's budget. `adjacent` and the adjacent cap of `QueuePlan` come from the
earlier ranking gate and still apply to historical counts. Current Interest Cards count by Membership.

Two consequences are intended:

- Only a retryable extraction failure of this run counts against a slot's budget; one
  from an earlier run of the day does not carry over (only permanent failures do).
- `--force` re-runs today's daily pass against the daily quotas, and `cards` counts the whole day.
  On a day whose slots are all done it screens nothing new. `plan_round` then logs one warning (`FILLED_NOTICE`) that today's quotas are
  already filled and that `paperglean daily --extra` adds another round. The CLI configures no
  logging handler, so the warning appears on stderr, and a scheduled run writes it to
  `daily.err.log`. Stdout and the stored statistics are unchanged.

## Checkpoints

`DailyRun.checkpoint()` writes the current statistics to the run's `runs.stats_json`. A run that
dies keeps every step checkpointed before it; the next daily or extra run closes it and keeps those
statistics.

| When | Inside a transaction with |
|---|---|
| Right after the run's row is inserted | — |
| After each feed, whether it succeeded or failed | — |
| After the research map update (covers seeds, embeddings, Membership Models and Members) | — |
| After each failed extraction | — |
| After each provider outage, before the run stops on the third | — |
| After each non-transient screening error | the paper's `screen_failed` status |
| After the attributes' updates | — |
| After re-gating | the re-gated Screenings, their card numbers and `carded` statuses |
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
| `queues` | object | One entry per slot (`interest.<feed id>/<topic_id>`, `interest.published/<topic_id>` or `explore.<set>` for an Explore set such as `explore.jmlr+icml`; runs before the published queue have `interest.<venue>/<topic_id>`), see below |
| `discovery` | object | `map`: the research map update (`status` is `rebuilt`, `current`, `too_small` or `failed`, with counts or `error`); `labels`: `{labeled, failed}` cluster labels. Each appears once its stage ran |
| `llm` | object | `calls`, `tokens_in`, `tokens_cached`, `tokens_out` for screening and labels |
| `llm_first_call` | object, optional | `tokens_in`, `tokens_cached`, `tokens_out` of the first attempt of the run's first screening that made an LLM call; set once |
| `llm_unavailable` | int, optional | Screenings the provider could not serve. Listed before `llm_first_call` when the first outage came before any counted call |
| `topics` | object, optional | One entry per active topic while the Interest path is on, see below |
| `attributes` | object, optional | Each attribute's `update` statistics by name (`quality`, `interest`), after `diversity`, which is always `{skipped, llm}` with no calls since Diversity labels were retired |
| `regated` | object, optional | [Re-gating](#re-gating): `checked` (low-Quality rejections of the window decided again), `carded` (of those, now Cards) and `cards` (their refs `YYYY-MM-DD/N`). Missing from runs stored before it was added |
| `relabeled` | object, optional | [A topic's first activation](#a-topics-first-activation): each topic this run activated for the first time, with the number of Cards shown as Other it moved to it. Only on such runs |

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
| `covered` | Size of the shared covered set S when the loop started |
| `tiered` | Whether picks drew Interest tiers |
| `tiers` | Draws of each tier (`high`, `medium`, `low`), including draws that widened |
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
| `llm_unavailable` | Provider outages on this Slot in the current run |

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

## On-demand venue ingestion

`paperglean ingest` caches complete conference and journal listings in `user/shared/venues.sqlite3`.
Conference entries are keyed by venue, source configuration and edition. The catalog used to select
and validate an edition is cached separately. Both are fresh for 24 hours. Journal entries are keyed
by venue, source configuration and the inclusive `--since` date and are fresh for 6 hours. Each
reader's journal history still determines their default start date. A journal cache write removes that
venue's expired windows. arXiv and other feeds are fetched per reader using their own settings and windows.

A per-venue lock under `user/shared/venue-locks/` covers lookup, fetching and publication of complete
listings. Readers waiting for the same listing can reuse the result. Source requests still use the
shared pacing locks. SQLite commits each completed listing atomically. The venue lock is released
before the caller upserts papers and uses the shared embedding cache. Built-in conference and journal decisions are
mapped using each reader's `decision_overrides` after cache lookup: a conference by its edition's labels (the
venue's `<venue>` labels with the edition's `<venue>-<year>` labels replacing the same ones), a journal record by its
own year the same way. For plugin venues, overrides are also part of the cache key because adapters can read them
while fetching.

Use `paperglean ingest <id> --refresh` to bypass previous listings for the selected edition or journal
window. Use `--since` to specify a different window. A `--dry-run` or `--limit` request can read a
complete listing or fetch a sample from the source. Only a full ingest publishes a listing to the
shared store. Existing readers can keep their data and settings as-is. The cache fills on the next full
ingest and paper IDs, embeddings, screening records, and feedback stay in each reader's database.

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
