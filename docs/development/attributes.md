# Attributes: what Diversity, Quality and Interest provide to Select

On the Interest path a daily run reads first and selects afterwards. Every Member of a topic is screened once and
kept in the topic's Reserve; Select then fills each slot from the Reserve, one card at a time, with the paper of
the highest score:

```
score = Diversity factor × Quality factor × Interest factor
```

Each factor comes from one *attribute* of the paper. An attribute is a module behind a small interface
(`paperglean/attributes/`). The module returns a raw value; Select alone turns raw values into factors and
combines them (`paperglean/pipeline/scoring.py`, settings `select`). So a module can be replaced without touching
the others, and the combination can change without touching any module.

## What a module must provide

Subclass one of the three bases in `paperglean/attributes/base.py` and implement:

| Attribute | Methods | Raw value |
|---|---|---|
| `Diversity` | `labels(ctx, topic_id, paper_ids) -> {paper_id: Label}`, `shown(ctx, topic_id) -> {label_id: count}` | n: cards the topic already published with the paper's label. Select computes it as `shown[label.id]` plus the cards it selects with that label in this run, across all of the topic's slots. An unlabelled paper (left out of `labels`) has n = 0 |
| `Quality` | `values(ctx, topic_id, paper_ids) -> {paper_id: float}` | 1 to 5, for every paper with a Screening. A paper left out is never selected |
| `Interest` | `values(ctx, topic_id, paper_ids) -> {paper_id: float}` | A probability, 0 to 1, for any paper with a vector, read or not. Do not rescale it. A paper left out counts as the lowest value of the topic's Reserve |

Every attribute also has, with neutral defaults in the base class:

- `update(ctx) -> dict`: the module's work in a daily run (label new papers, refit a calibration, train a model).
  The run calls it once, after the read stage and before Select, for Diversity, Quality and Interest in that
  order. The dict it returns is stored in the run's statistics under `attributes.<name>`; LLM usage goes under its
  key `llm` as `{calls, tokens_in, tokens_cached, tokens_out}` and is added to the run's totals. Storage and
  migrations are the module's own.
- `estimate(ctx, topic_id, paper_ids) -> {paper_id: float}`: the raw value expected *before* a paper is read. The
  read stage passes the estimates to `read_order` (`paperglean/pipeline/reading.py`). Full mode, the only mode
  built, ignores them; a later budget mode will order reading by the same product as Select. Return `{}` when the
  module cannot estimate: the default.

`ctx` is a `RunContext`: the database, settings, profile, run date, and for a daily run each active topic's
Reserve (`ctx.reserve[topic_id]`, paper ids) and published cards (`ctx.cards[topic_id]`, oldest first). Outside a
daily run (in `paperglean status`, say) both mappings are empty and a module answers from its storage.

A module does not decide membership, exclusions or order. Select never selects a paper with a negative-constraint
hit or with Quality under the profile's floor (`tau_q`), whatever the attributes say.

## The built-in defaults

`paperglean/attributes/defaults.py` holds neutral modules, so the core runs on its own:

| Attribute | Default | Effect |
|---|---|---|
| Diversity | `NoLabels`: no paper has a label | n = 0 for every paper |
| Quality | `ScreeningScore`: the score stored with the paper's Screening | as before the refactor |
| Interest | `ConstantInterest`: 0.5 for every paper, also as its estimate | every paper gets the middle of the Interest range, so the order does not change |

`load_attributes` uses `ScreenedQuality` (`paperglean/quality/`) for Quality: the screening's sub-scores
composed in code, through the calibration its `update` refits from the reader's quality scores
([Screening rubrics](../rubrics.md#how-quality-is-composed)). `ScreeningScore` stays as the neutral fallback.

## Interest

`ReaderInterest` (`paperglean/attributes/interest.py`) replaces `ConstantInterest` while `interest.enabled` is true,
the default. Its `update` trains one logistic regression per reader on the reader's Interest-path cards and stores it
in `user/<user_id>/data/interest.json`, replacing the previous one; `values` and `estimate` both return its
probability for any paper with a vector, and 0.5 for a paper without one.

| Card | Example | Weight (`interest.weights`) |
|---|---|---|
| Rated 4-5 for Interest, or deep-marked without an Interest rating | positive | `positive` (1.0) |
| Marked read with neither | weak negative | `weak_negative` (0.5) |
| Rated 1-2 for Interest | negative | `negative` (1.0) |
| Rated 3, or not read | none | |

An Interest rating wins over a deep mark. The features are the first 16 principal components of the pool's unit
vectors (fitted on up to 20,000 of them, drawn with a fixed seed); the regression has C = 1. The cards of every
topic train the one model; it reads no seeds and does not decide membership.

With fewer than `interest.min_examples` (10) engaged or not-engaged examples the model is neutral: every paper gets
0.5. The report in `paperglean status` (`interest`) gives the examples of each kind, when the model was trained,
whether it is neutral, and with enough data a cross-validated AUC over all examples (`cv_auc`) and over pairs of
examples from one topic scored by the same fold's model (`cv_auc_within_topic`): Select compares papers
inside one topic only, so that is the figure that matters.

## Wiring a module in

`load_attributes(settings)` in `paperglean/attributes/__init__.py` builds the three modules, one line each.
Replace that attribute's line with your module (behind your own settings switch if it has one). Nothing else in the
core changes.

## From raw values to a score

| Attribute | Factor | Settings (`select`) | Default |
|---|---|---|---|
| Diversity | `step ^ n` | `diversity_step` | 0.5: the largest weight |
| Quality | linear from 1..5 onto a range | `quality_range` | [0.5, 1.0] |
| Interest | linear from the probability onto a range: `low + (high - low) × probability`; nothing is rescaled over the Reserve | `interest_range` | [0.9, 1.0]: the smallest weight |

`combine` multiplies the factors. Each factor function and `combine` are separate pure functions; replace one to try
another rule.
