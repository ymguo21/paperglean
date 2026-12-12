# Screening rubrics

Every candidate paper is screened by the configured language model against a **rubric**: the
instructions that say how to summarize the paper, assign it to a topic and rate its quality, and
the JSON schema the answer must match. PaperGlean core targets machine-learning research and ships
one rubric, `ml`.

A rubric offers the model one or more **contribution profiles**. A profile describes one field: when
to choose it, where the ratings sit for that field (its calibration), its contribution types (the
`classification` values, such as `Theory` or `Method`) with rating guidance, and optional extra
soundness checks. The model first picks the profile that fits the paper, then a contribution type of
that profile, and rates the paper with that profile's guidance. The `ml` rubric has one profile of
its own, also called `ml`.

Plugins extend screening in two ways:

| You want to | Write |
|---|---|
| Score another field's papers on its own terms, with the rest of the ML prompt unchanged | A contribution profile: `register_profile(ContributionProfile(...))` |
| Change the whole instruction text or output schema | A rubric: `register_rubric(Rubric(...))` |

A profile is about fifteen lines of Python and never copies the prompt, so prefer it.

## Select a rubric and profiles

```yaml
# user/<user_id>/settings.yaml
screening:
  rubric: ml                       # default; or a plugin rubric
  profiles: [ai4science]           # extra profiles from plugins, in prompt order (default: none)
```

The rubric's own profiles always come first; `profiles` adds others registered for the same rubric.
An unknown rubric or profile, a profile listed twice or one registered for another rubric, and any
other key under `screening` are rejected with the registered names and the plugins that failed to
load. `paperglean check` prints the rubric and every profile with the file it came from:

```text
PASS Rubric — ml (built-in), profiles ml (built-in), ai4science (ai4science.py)
```

### AI4Science

AI4Science papers, where the scientific object and its evidence chain are central and the bar is a
strong journal rather than an ML venue, are a profile in
[`paperglean/resources/plugins/ai4science.py`](../paperglean/resources/plugins/ai4science.py).
PaperGlean does not load it by default. To enable it:

1. Copy the file to `user/shared/plugins/ai4science.py` (or `$PAPERGLEAN_HOME/shared/plugins/`).
2. Add `screening: {profiles: [ai4science]}` to `user/<user_id>/settings.yaml`.
3. Run `paperglean check`.

With it enabled, the model is offered the AI4Science profile beside `ml`, with the profile's own
calibration, contribution types and soundness check (`tests/test_screen.py` compares the
instructions and output schema with a reviewed snapshot). Without it, the model sees only the `ml` profile, and papers it would have scored as AI4Science are
scored against the ML calibration.

## Write a contribution profile

```python
# user/shared/plugins/statistics.py
from paperglean.plugin import ContributionProfile, ContributionType, register_profile

register_profile(ContributionProfile(
    id="statistics",                 # stored with every screening: permanent
    rubric="ml",                     # the rubric it joins (default ml)
    choice="new statistical methodology or theory is the main contribution.",
    calibration="Calibrate so score 4 = solid work in a top statistics journal.",
    types=(
        ContributionType("Methodology", "estimator, test, or inference procedure.", (
            "`originality` high: a new principle of estimation or testing; tuning an existing one is low.",
            "`significance` high: valid under assumptions practitioners can check.",
        )),
        ContributionType("Theory", "asymptotic or finite-sample result.", (
            "`significance` high: explains when a widely used procedure works or fails.",
        )),
    ),
    soundness=("asymptotic guarantees claimed from simulations alone.",),
))
```

Each field lands in the `ml` template here:

| Field | Rendered as | Under |
|---|---|---|
| `choice` | ``- `statistics`: new statistical methodology ...`` | `**profile:**` |
| `soundness` | ``  - (`statistics`) asymptotic guarantees ...`` | the `soundness` checks |
| `calibration` and `types` | `## statistics`, the calibration line, then `- **Methodology:** ...` with indented guidance | `# Contribution types` |

Rules:

- `id` uses lowercase letters, digits and `_`, and is unique across all rubrics. It is written into
  every screening's output, so never rename it.
- `choice`, `calibration`, each type's name and definition and each guidance or soundness line are
  single lines.
- Type names are unique within a profile. Two profiles may share one (`Method`, say); the schema
  lists it once, and PaperGlean checks that the classification belongs to the chosen profile.
- Registering a profile changes nothing until a user lists it in `screening.profiles`.

## Write a whole rubric

```python
import json

from paperglean.plugin import ContributionProfile, ContributionType, Rubric, register_rubric


def check_endpoints(output, paper, profile):
    if output["classification"] == "Trial" and "endpoint" not in output["quality"]["central_claim"]:
        raise ValueError("a trial screening must name the primary endpoint")


register_rubric(Rubric(
    name="clinical",
    template=open(__file__.replace(".py", ".md"), encoding="utf-8").read(),
    schema=json.load(open(__file__.replace(".py", ".schema.json"), encoding="utf-8")),
    profiles=(ContributionProfile(id="clinical_trial", rubric="clinical", choice="...", calibration="...",
                                  types=(ContributionType("Trial", "..."),)),),
    validate=check_endpoints,        # optional: (output, paper, profile) -> None; raise ValueError to retry
))
```

The template is plain text with these placeholders, each filled once:

| Placeholder | Filled with |
|---|---|
| `{output_language}` | The profile's output language, e.g. `English`. Use it only for prose fields people read; keep IDs, enum values and topic text as they are |
| `{topics: id, name, description for each active topic}` | One `- id \| name \| description` line per active topic |
| `{negative_constraints}` | One bullet per negative constraint, or `(none)` |
| `{quality_preferences.prefer, one bullet per line}`, `{quality_preferences.avoid, one bullet per line}` | The researcher's preferences, or `(none)` |
| `{profile choices}` (required) | One ``- `id`: choice`` line per profile |
| `{contribution types}` (required) | One `## id` section per profile |
| `{profile soundness checks}` | The profiles' soundness lines; when there are none, the line holding the placeholder is removed |

Copy [`screen.md`](../paperglean/resources/screen.md) and
[`screen.schema.json`](../paperglean/resources/screen.schema.json) as a starting point.

### Output fields PaperGlean reads

Decisions, cards, deep reads and quality review read these fields, so a rubric's schema must keep
each one required (registration fails otherwise):

| Field | Used for |
|---|---|
| `profile` (string with an `enum`) | Card metadata, deep reads, quality review by profile. PaperGlean fills the enum |
| `classification` (string with an `enum`) | The card's contribution chip, deep reads, quality review by classification. PaperGlean fills the enum |
| `summary.background`, `summary.idea`, `summary.result`, `summary.gist` | The card text: the gist first, then Background, Idea and Result |
| `topic.reason`, `topic.topic_id`, `topic.suggested_topic` | Topic assignment and the card's "why" panel |
| `negative_hits` (array of strings) | Rejection by negative constraint |
| `quality.originality.rating`, `quality.significance.rating` (integers 1–5) | The base of the paper's Quality |
| `quality.soundness.rating` (`no_concerns`, `minor_concerns`, `major_concerns`) | Points off for minor concerns; `major_concerns` caps Quality at 2 |
| `quality.presentation.rating` (`high`, `medium`, `low`) | Points off when `low` |
| `quality.preferences.prefer`, `quality.preferences.avoid` (arrays of strings) | Points on or off for the researcher's `quality_preferences` |
| `quality.reason` | The card's screening rationale |

The two ratings must be integer scales from 1 to 5 (an `enum` of 1–5 or `"type": "integer"` with
`minimum` 1 and `maximum` 5). The model computes no total score: PaperGlean composes Quality from
these fields (see [How Quality is composed](#how-quality-is-composed)). `quality.originality`,
`quality.significance` and `quality.presentation` are also shown in the quality disagreements of `paperglean health`.
Other fields are stored but not read.

Whatever the rubric, PaperGlean validates every reply against the filled schema, checks that the
classification belongs to the chosen profile, that `negative_hits` copies real constraints and that
`topic.topic_id` is an active topic, keeps only matched preferences that are the profile's own
(compared without case or extra spaces; others are dropped with a warning), and composes Quality,
refusing ratings outside their scales. `validate` runs after these.

### Rubrics written before the 1–5 ratings

A rubric whose schema still requires the model's total `quality.score` (integer 1–5) keeps
registering and screening: its score, capped at 2 for `major_concerns`, is the paper's Quality, as
it was before. It gets none of the finer scale. To move such a rubric to it, replace the
`high`/`medium`/`low` ratings of `originality` and `significance` with 1–5 levels and an anchor for
each, add `presentation` and `preferences` if missing, drop `score` and the scoring table from the
template, and tell the model not to compute a total. Contribution profiles need no change: their
guidance may keep saying high, medium or low, which the `ml` template maps to 4–5, 3 and 1–2, and
their calibration line now says what a rating of 4 means.

### Rubrics written before the card text was renamed

A rubric whose schema still requires `summary.problem`, `summary.idea`, `summary.contribution` and
`summary.gist` keeps registering and screening. Its answers are stored as the model writes them,
and wherever PaperGlean reads the card text (the Cards page, `paperglean cards`, deep reads),
`problem` is read as `background` and `contribution` as `result`. To move such a rubric to the
current names, rename the two fields in its schema and its template; the `ml` template's
`**summary:**` block shows what each part asks for. A schema must offer one set or the other in
full: one with `background` but `contribution`, say, is refused at registration.

### What the built-in calibration means

The `ml` profile calibrates against papers accepted at top ML venues: 3 is a typical accepted paper,
4 is clearly stronger than typical (about the top quarter of accepted papers), 5 is among the best
few percent, and 1–2 is below what such venues accept. The bundled AI4Science profile does the same
against its field's top journals. Earlier the line read "score 4 = solid contribution at a top ML
venue"; since almost every paper in a pool of conference papers is one, 4 was the expected answer
and ratings fell on 3 and 4. A paper screened under the new line therefore gets a lower rating than
it would have before, and the two are not comparable: review `tau_q` with `paperglean
health` (its `quality` section) once papers have been screened under it. A plugin profile's own calibration line is
not changed; write it relative to the papers its field's pool holds, for the same reason.

## How Quality is composed

Quality is a number from 1 to 5 that the quality bar `tau_q` applies to on both paths: a screened paper
under it (after calibration) is not a card. `paperglean/quality/compose.py` computes it from the screening's
fields, with weights and points in the `quality` section of `settings.yaml`:

| Step | Default |
|---|---|
| Base: weighted mean of `originality` and `significance` (`quality.weights`) | equal weights |
| `minor_concerns` in soundness (`quality.minor_concerns`) | −0.5 |
| `presentation` rated `low` (`quality.weak_presentation`) | −0.5 |
| A `prefer` match only (`quality.preference`) | +0.5 |
| An `avoid` match only | −0.5; both or neither: 0 |
| Clip to 1–5, then cap at 2 for `major_concerns` | |

The reader's own quality scores then calibrate it (`paperglean/quality/calibrate.py`): the Quality
rating on a card, and the score a deep read ends with (`paperglean deep-read score`), which counts
`quality.calibration.deep_read_weight` times (default 2) and replaces the card's rating of the same
paper. Each daily run fits a correction `Quality = composed + offset + (slope − 1) × (composed − 3)`
by weighted least squares with `quality.calibration.prior_weight` (default 10) pseudo-scores that
hold the offset at 0 and the slope at 1, keeps the slope between 0.5 and 2 so Quality rises with the
composed value, and clips to 1–5. With no scores Quality is the composed value; n scores that agree
move it by about n / (n + 10) of their difference; an unscored paper is corrected by its composed
value, so papers with similar sub-scores get similar corrections. The card shows the composed value
and its sub-scores; `paperglean health` reports the calibration under `quality`.

## Test offline

No network is needed: render the instructions, or screen through a fake backend.

```python
from paperglean.screen import rubrics
from paperglean.testing import plugin_scope


def test_statistics_profile():
    with plugin_scope() as scope:
        scope.load("user/shared/plugins/statistics.py")
        active = rubrics.select("ml", ["statistics"])
        assert active.schema()["properties"]["profile"]["enum"] == ["ml", "statistics"]
        text = active.render({
            "output_language": "English", "negative_constraints": "(none)",
            "topics: id, name, description for each active topic": "(none)",
            "quality_preferences.prefer, one bullet per line": "(none)",
            "quality_preferences.avoid, one bullet per line": "(none)",
        })
        assert "## statistics\nCalibrate so score 4" in text
```

To run `screen_paper` end to end, register a backend whose client returns canned `LLMResult`s, as
`tests/test_llm_rubrics.py` does ([LLM backends](llm-backends.md)).

## What changes for stored screenings

- **Nothing already screened is screened again.** A paper with a stored screening never becomes a
  candidate again, whatever changes later. Selecting another rubric, or enabling or disabling a
  profile, changes only papers screened from then on.
- **Stored screenings keep displaying.** Cards, deep reads and `paperglean cards` show the stored
  `classification` and `profile` as plain strings, so a screening classified under `ai4science`
  still shows `Scientific resource` after the plugin is removed.
- **Stored screenings in the old format keep their Quality.** A screening stored before the 1–5
  ratings carries the model's total `quality.score`; its Quality is that score, capped at 2 for
  `major_concerns`, exactly the value it was carded with. It has no sub-scores on the card.
- **Stored card text keeps its words under the new names.** Schema version 7 renamed every stored
  `summary.problem` to `summary.background` and `summary.contribution` to `summary.result`, with
  the text untouched, so a Card written before the rename shows its old text under Background and
  Result.
- **Quality review keeps counting them.** Agreement is grouped by the stored profile
  (`by_profile`) and classification (`by_classification`), not by the currently selected ones, and
  every rated card counts in the overall agreement and the `tau_q` suggestion. After a rubric
  change, compare `by_profile` groups to see whether the new rubric scores differently.
- **`profile_hash`** in the `screenings` table is the SHA-256 of `user/<user_id>/profile.yaml` at
  screening time. It records the researcher's profile, not the rubric or the profiles offered, and
  nothing reads it to decide what to screen. The stored `output.profile` says which contribution
  profile scored a paper.
