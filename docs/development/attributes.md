# Quality and Interest

The [pick loop](pipeline.md#the-pick-loop) draws tiers using Interest before Screening. The
calibrated Quality from Screening supplies the floor `tau_q`. Pre-read quality q is the paper's
percentile within its venue edition, by decision first and then reviewer rating, or the venue's quality
(`select.venue_quality`) for a venue without decisions or ratings; it is available before Screening
([the pick loop](pipeline.md#the-pick-loop), step 3). Lowering `tau_q` lets the next run
[re-gate](pipeline.md#re-gating) the window's low-Quality rejections.

`load_attributes(settings)` wires `ScreenedQuality` and `ReaderInterest` into the daily run.
Each attribute's `update(ctx)` runs once, in Quality then Interest order. Its results go under
`attributes.<name>`. LLM usage from an attribute, when present, goes under `llm` and is added to
the run's totals. `RunContext` holds the database, settings, profile, run date and Membership
snapshot. The `values(ctx, topic_id, paper_ids)` interface returns each requested paper's
attribute value. Quality returns scores for screened papers on the 1–5 scale. Interest
returns probabilities on the 0–1 scale, with `topic_id=None` for Explore. Its `scores` method
also reports the prior and evidence weight.

## Quality

`ScreenedQuality` composes the Screening's sub-scores and refits a calibration per contribution profile from the
reader's Quality scores of that profile's papers. The [Screening rubrics](../rubrics.md#how-quality-is-composed) describe composition.
The raw score is stored on the Screening. The calibrated score is compared with `tau_q`, and a
negative-constraint hit also rejects a paper.

## Interest

`ReaderInterest` estimates the probability of engagement from feedback on published Cards
through the run date. An explicit Interest rating takes precedence over a deep mark.

| Feedback | Example | `interest.weights` default |
|---|---|---|
| Interest 4–5 or deep-marked without an Interest rating | Positive | `positive` 1.0 |
| Marked read with neither a rating nor a deep mark | Weak negative | `weak_negative` 0.5 |
| Interest 1–2 | Negative | `negative` 1.0 |
| Interest 3 or unread without other feedback | Omitted | |

The similarity is the Explore kernel K, the pool-centred cosine floored at zero. A neighbour
contributes its feedback weight times `K ** 2`. The prior has strength s = 2.

```
I(i) = (s * prior(i) + positive evidence) / (s + positive evidence + negative evidence)
```

- **Topic Member.** Use the ten most similar Cards across both paths. Its prior is the
  Topic's engagement rate on Interest-path Cards, `(1 + pos) / (2 + pos + neg)`, where pos and
  neg are weighted feedback totals.
- **Other paper.** Use up to ten Explore Cards and up to ten Interest-path Cards. Scale the
  weighted evidence from the Interest path proportionally when it exceeds four in total. The
  prior uses Explore Cards in the paper's Cluster group. For core and adjacent together it is
  `(2 + pos) / (4 + pos + neg)`. For far and papers without a Cluster it is
  `(1 + pos) / (3 + pos + neg)`.

The constants `NEIGHBOURS`, `SIMILARITY_POWER`, `PRIOR_STRENGTH` and `INTEREST_PATH_CAP` live in
`paperglean/attributes/interest.py`. The calculation runs on stored feedback. A paper without an
embedding uses its prior. Feedback from a Card without an embedding contributes to its group
prior and has zero similarity evidence.

### Validation and storage

Each path uses stratified five-fold cross-validation with five fixed shuffles. When a class
has fewer than five examples, use the largest feasible fold count, down to two.
Each fold uses its path's training Cards and every Card of the other path. The gate AUC
counts pairs only within one fold and, for Interest, within the same Topic. Explore counts
pairs across its entire path within each fold. Each Interest Topic is gated on its own: its
Slots rank by I once the Cards its own Slots picked (`screenings.queue_topic`, whatever Topic
Screening named) hold at least `interest.min_examples` examples in each outcome class and its
own same-fold AUC is `select.min_interest_auc` or higher (`interest.topic_gate`). Every Card
still serves as a neighbour for every Topic's scores; only the gate is per Topic. A Topic that
does not pass, including a newly activated one without feedback, makes untiered picks from its
prior. Explore is gated as a whole: its Slots rank by I once all Explore Cards reach the same
thresholds, and otherwise by the Cluster-group prior. `interest.enabled: false` uses the priors
regardless of validation. A tiered Slot uses its ranking to build nested windows. High and
medium start at the top of the ranking, and low includes the whole Slot.

`user/<user_id>/data/interest.json` stores a versioned validation report, refreshed each run.
The regression format from earlier runs is ignored. `paperglean status` exposes the report as
`interest`, with gate summaries in `interest_tiers` (`topics` gives each Topic's gate at the current
thresholds). `by_topic` holds each active Topic's validation: `examples` (the outcomes of its own Cards),
`cv_auc`, `ranked` and, when not ranked, `reason`. The Interest path's overall `cv_auc` and its pooled
`cv_auc_within_topic` describe the whole path and gate nothing; `examples` and `state` give its feedback
counts and minimum-example check, and `components` is null. `explore_cv_auc` is the Explore gate metric,
`explore_validated` its outcome, with `explore_examples` and `explore_state`. Reports stored before the
per-Topic gate have a `validated` key and no `by_topic`; status then reports no Topic as ranked until the
next run validates.
