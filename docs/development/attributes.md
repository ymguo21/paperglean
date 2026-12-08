# Attributes: what Quality and Interest provide to the Interest path

On the Interest path a daily run screens each slot's unread Members one at a time, best pick first: the paper that
covers most of its topic that the topic's recent cards do not, weighted by a prior on quality the venue gives before
reading ([The Interest loop](pipeline.md#the-interest-loop), `paperglean/pipeline/coverage.py`). Two *attributes*
of a paper take part, each a module behind a small interface (`paperglean/attributes/`):

- **Quality** is the screening's verdict. A screened paper whose Quality (calibrated) is under the profile's floor
  (`tau_q`) is not a card.
- **Interest** is how likely the reader is to engage with a paper. When it ranks papers within a topic well enough,
  the loop cuts each slot's unread Members into Interest tiers and draws a tier for each pick.

A module returns raw values; the loop alone decides what is screened and shown. So a module can be replaced
without touching the other, and the loop can change without touching any module.

## What a module must provide

Subclass one of the two bases in `paperglean/attributes/base.py` and implement:

| Attribute | Methods | Raw value |
|---|---|---|
| `Quality` | `values(ctx, topic_id, paper_ids) -> {paper_id: float}` | 1 to 5, for every paper with a Screening; a paper left out has none |
| `Interest` | `values(ctx, topic_id, paper_ids) -> {paper_id: float}`; `within_topic_auc(ctx) -> float \| None` | A probability, 0 to 1, for any paper with a vector, screened or not. A paper left out counts as the lowest value among the slot's unread Members. `within_topic_auc` says how well the values rank papers within one topic (a cross-validated AUC), or None when they rank nothing; the base class returns None |

Every attribute also has, with a neutral default in the base class:

- `update(ctx) -> dict`: the module's work in a daily run (refit a calibration, train a model). The run calls it
  once, before the Interest loop, for Quality and then Interest. The dict it returns is stored in the run's
  statistics under `attributes.<name>`; LLM usage goes under its key `llm` as
  `{calls, tokens_in, tokens_cached, tokens_out}` and is added to the run's totals. Storage and migrations are the
  module's own.

`ctx` is a `RunContext`: the database, settings, profile and run date. Outside a daily run (in
`paperglean status`, say) a module answers from its storage.

A module does not decide membership, exclusions or order. The loop never shows a paper with a negative-constraint
hit or with Quality under the profile's floor (`tau_q`), whatever the attributes say.

## The built-in defaults

`paperglean/attributes/defaults.py` holds neutral modules, so the core runs on its own:

| Attribute | Default | Effect |
|---|---|---|
| Quality | `ScreeningScore`: the score stored with the paper's Screening | the floor applies to the stored score |
| Interest | `ConstantInterest`: 0.5 for every paper, no AUC | no Interest tiers |

`load_attributes` uses `ScreenedQuality` (`paperglean/quality/`) for Quality: the screening's sub-scores
composed in code, through the calibration its `update` refits from the reader's quality scores
([Screening rubrics](../rubrics.md#how-quality-is-composed)). `ScreeningScore` stays as the neutral fallback.

## Interest

`ReaderInterest` (`paperglean/attributes/interest.py`) replaces `ConstantInterest` while `interest.enabled` is true,
the default. Its `update` trains one logistic regression per reader on the reader's Interest-path cards and stores it
in `user/<user_id>/data/interest.json`, replacing the previous one; `values` returns its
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
examples from one topic scored by the same fold's model (`cv_auc_within_topic`). The loop compares papers inside one
slot only, so `cv_auc_within_topic` is the figure that matters: it is `within_topic_auc`, and the loop draws Interest
tiers only once it reaches `select.min_interest_auc` (0.65). `paperglean status` says whether it does
(`interest_tiers`).

## Wiring a module in

`load_attributes(settings)` in `paperglean/attributes/__init__.py` builds the two modules, one line each.
Replace that attribute's line with your module (behind your own settings switch if it has one). Nothing else in the
core changes.
