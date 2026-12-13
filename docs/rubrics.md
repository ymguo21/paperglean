# Screening rubrics

Every candidate paper is screened by the configured language model against a **rubric**: the
instructions that say how to summarize the paper, assign it to a topic and rate its quality, and
the JSON schema the answer must match. PaperGlean ships one rubric, `ml`.

A rubric offers the model one or more **contribution profiles**. A profile describes one field: when
to choose it, where the ratings sit for that field (its calibration), its contribution types (the
`classification` values, such as `Theory` or `Method`) with rating guidance, and optional extra
soundness checks, and its **card rules**: who reads the Card and what each part of the card text
says. The model first picks the profile that fits the paper, then a contribution type of that
profile, writes the card text by that profile's card rules, and rates the paper with that profile's
guidance. The `ml` rubric has two profiles of its own, always offered:

| Profile | Chosen when | Calibrated against | Contribution types |
|---|---|---|---|
| `ml` | A general method, theorem, empirical finding or reusable ML artifact, including one tested only on biological data | Papers accepted at top ML venues | `Theory`, `Method`, `Empirical analysis`, `Infrastructure` |
| `ai4bio` | The main conclusion is about biological data or a biological question and has to be judged by evidence from biology (a split by biological group, the field's baselines, laboratory measurements) | The field's top journals, such as Nature Methods, Nature Biotechnology, Nature Genetics and Genome Biology | `Computational method`, `Foundation model`, `Evaluation study`, `Resource`, `Biological discovery` |

The `ai4bio` types are the deep read's, with the same names, so a paper keeps its type from Card to
deep read. Its card rules write for an AI researcher moving into biology: the data are described as
an ML dataset (what one sample is, its features, what a value means), and the Evidence part names
what the main result was trained and tested on, with its evidence level (`benchmark split`,
`held-out group`, `independent dataset`, `retrospective assay`, `prospective assay`). Papers from
other sciences, such as chemistry or physics, are screened under `ml`.

### The card text

Every profile's card text is a **gist** and four parts, written in this order: `background`,
`idea`, `result` and `evidence`, then the `gist`, which is written last and shown first.
`evidence` says what the main result rests on, as the visible text (title, abstract, outline,
introduction and conclusion) states it, without grading it: for `ml`, one or two sentences on a
theorem's assumptions or what the experiments cover; for `ai4bio`, two or three sentences on what
the model was trained and tested on, what it is compared against and whether laboratory validation
checked it. When the visible text does not say something a part needs, the card says so at most
once and never says the paper lacks it.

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
  profiles: [statistics]           # extra profiles from plugins, in prompt order (default: none)
```

The rubric's own profiles (`ml` and `ai4bio` for the built-in rubric) always come first; `profiles` adds others registered for the same rubric.
An unknown rubric or profile, a profile listed twice or one registered for another rubric, and any
other key under `screening` are rejected with the registered names and the plugins that failed to
load. `paperglean check` prints the rubric and every profile with the file it came from:

```text
PASS Rubric — ml (built-in), profiles ml (built-in), ai4bio (built-in), statistics (statistics.py)
```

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
    card=(                           # optional: its own card rules, one line each
        "Reader: a statistician outside this subfield reads the card ...",
        "`background`: ...", "`idea`: ...", "`result`: ...", "`evidence`: ...",
    ),
))
```

Each field lands in the `ml` template here:

| Field | Rendered as | Under |
|---|---|---|
| `choice` | ``- `statistics`: new statistical methodology ...`` | `**profile:**` |
| `soundness` | ``  - (`statistics`) asymptotic guarantees ...`` | the `soundness` checks |
| `calibration` and `types` | `## statistics`, the calibration line, then `- **Methodology:** ...` with indented guidance | `# Contribution types` |
| `card` | ``Card rules for `statistics`:`` with one bullet per line; without `card`, ``Card rules for `statistics`: those for `ml`.`` | `**summary:**` |

Rules:

- `id` uses lowercase letters, digits and `_`, and is unique across all rubrics. It is written into
  every screening's output, so never rename it.
- `choice`, `calibration`, each type's name and definition and each guidance, soundness or card line
  are single lines.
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
| `{quality_preferences: prefer and avoid for each offered profile}` | A `## id` section per offered profile with its `Prefer:` and `Avoid:` bullets, or `(none)`; a preference list for a profile the rubric does not offer stops screening with an error |
| `{profile choices}` (required) | One ``- `id`: choice`` line per profile |
| `{contribution types}` (required) | One `## id` section per profile |
| `{profile soundness checks}` | The profiles' soundness lines; when there are none, the line holding the placeholder is removed |
| `{profile card rules}` | One ``Card rules for `id`:`` block per profile; removed with its line when no profile has card rules |

Copy [`screen.md`](../paperglean/resources/screen.md) and
[`screen.schema.json`](../paperglean/resources/screen.schema.json) as a starting point.

### Output fields PaperGlean reads

Decisions, cards, deep reads and quality review read these fields, so a rubric's schema must keep
each one required (registration fails otherwise):

| Field | Used for |
|---|---|
| `profile` (string with an `enum`) | Card metadata, deep reads, quality review by profile. PaperGlean fills the enum |
| `classification` (string with an `enum`) | The card's contribution chip, deep reads, quality review by classification. PaperGlean fills the enum |
| `summary.background`, `summary.idea`, `summary.result`, `summary.evidence`, `summary.gist` | The card text: the gist first, then Background, Idea, Result and Evidence |
| `topic.reason`, `topic.topic_id`, `topic.suggested_topic` | Topic assignment and the card's "why" panel |
| `negative_hits` (array of strings) | Rejection by negative constraint |
| `quality.originality.rating`, `quality.significance.rating` (integers 1–5) | The base of the paper's Quality |
| `quality.soundness.rating` (`no_concerns`, `minor_concerns`, `major_concerns`) | Points off for minor concerns; `major_concerns` caps Quality at 2 |
| `quality.presentation.rating` (`high`, `medium`, `low`) | Points off when `low` |
| `quality.preferences.prefer`, `quality.preferences.avoid` (arrays of strings) | Points on or off for the researcher's `quality_preferences` of the chosen profile |
| `quality.reason` | The card's screening rationale |

The two ratings must be integer scales from 1 to 5 (an `enum` of 1–5 or `"type": "integer"` with
`minimum` 1 and `maximum` 5). The model computes no total score: PaperGlean composes Quality from
these fields (see [How Quality is composed](#how-quality-is-composed)). `quality.originality`,
`quality.significance` and `quality.presentation` are also shown in the quality disagreements of `paperglean health`.
Other fields are stored but not read.

Whatever the rubric, PaperGlean validates every reply against the filled schema, checks that the
classification belongs to the chosen profile, that `negative_hits` copies real constraints and that
`topic.topic_id` is an active topic, keeps only matched preferences that are the researcher's own for
the chosen profile (compared without case or extra spaces; others are dropped with a warning), and
composes Quality,
refusing ratings outside their scales. `validate` runs after these.

### Rubrics written before 1.6.0

A rubric whose schema lacks any field above is refused at registration with the field it misses.
That includes rubrics written for earlier versions: one that asks for the model's total
`quality.score` instead of the 1–5 sub-scores, one whose card text is `problem`, `idea`,
`contribution` and `gist`, and one without `summary.evidence`. To bring such a rubric up to date,
copy the current [`screen.md`](../paperglean/resources/screen.md) and
[`screen.schema.json`](../paperglean/resources/screen.schema.json) and carry your changes over.
Its template must also replace `{quality_preferences.prefer, one bullet per line}` and
`{quality_preferences.avoid, one bullet per line}` with `{quality_preferences: prefer and avoid for each
offered profile}`.

### What the built-in calibration means

The `ml` profile calibrates against papers accepted at top ML venues: 3 is a typical accepted paper,
4 is clearly stronger than typical (about the top quarter of accepted papers), 5 is among the best
few percent, and 1–2 is below what such venues accept. The `ai4bio` profile does the same against
its field's top journals, and rates a paper from an ML venue against that same bar. "4 = a solid
contribution" would not work: almost every paper in a pool of accepted papers is one, so 4 would be
the expected answer. Write a plugin profile's calibration line in the same form, relative to the
papers its field's pool holds. Because the profiles sit on different bars, Quality is calibrated to
your scores separately for each (below).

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
composed value, and clips to 1–5. It fits one correction per contribution profile, each from the
scores of papers screened under that profile only, because `ml` ratings sit on the bar of ML venues
and `ai4bio` ratings on the bar of the field's journals. A profile with no scores keeps the composed
value; n scores that agree move it by about n / (n + 10) of their difference, so a profile with
little feedback moves little. An unscored paper is corrected by its profile's correction at its
composed value, so papers with similar sub-scores get similar corrections. The card shows the
composed value and its sub-scores; `paperglean health` reports each profile's calibration under
`quality.calibration.profiles`.

## Test offline

No network is needed: render the instructions, or screen through a fake backend.

```python
from paperglean.screen import rubrics
from paperglean.testing import plugin_scope


def test_statistics_profile():
    with plugin_scope() as scope:
        scope.load("user/shared/plugins/statistics.py")
        active = rubrics.select("ml", ["statistics"])
        assert active.schema()["properties"]["profile"]["enum"] == ["ml", "ai4bio", "statistics"]
        text = active.render({
            "output_language": "English", "negative_constraints": "(none)",
            "topics: id, name, description for each active topic": "(none)",
            "quality_preferences: prefer and avoid for each offered profile": "(none)",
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
  `classification` and `profile` as plain strings, so a screening classified under a plugin profile
  still shows its type after the plugin is removed. Its Quality keeps that profile's calibration
  while the profile has scores.
- **Screenings from before 1.6.0 are not read.** They lack the Evidence part, and some carry a
  total `quality.score` or the old card text; PaperGlean refuses to open a database that holds any
  and asks for the reader's data to be set up again (CHANGELOG 1.6.0).
- **Quality review keeps counting them.** Agreement is grouped by the stored profile
  (`by_profile`) and classification (`by_classification`), not by the currently selected ones, and
  every rated card counts in the overall agreement and the `tau_q` suggestion. After a rubric
  change, compare `by_profile` groups to see whether the new rubric scores differently.
- **`profile_hash`** in the `screenings` table is the SHA-256 of `user/<user_id>/profile.yaml` at
  screening time. It records the researcher's profile, not the rubric or the profiles offered, and
  nothing reads it to decide what to screen. The stored `output.profile` says which contribution
  profile scored a paper.
