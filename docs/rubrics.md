# Screening rubrics

Every candidate paper is screened by the configured language model against a **rubric**: the
instructions that say how to summarize the paper, assign it to a topic and score its quality, and
the JSON schema the answer must match. PaperGlean core targets machine-learning research and ships
one rubric, `ml`.

A rubric offers the model one or more **contribution profiles**. A profile describes one field: when
to choose it, what score 4 means there (its calibration), its contribution types (the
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

With it enabled, the instructions and output schema sent to the model are byte for byte those
PaperGlean sent before AI4Science left core (`tests/test_screen.py` compares them with a snapshot).
Without it, the model sees only the `ml` profile, and papers it would have scored as AI4Science are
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
| `summary.problem`, `summary.idea`, `summary.contribution`, `summary.gist` | The card text |
| `topic.reason`, `topic.topic_id`, `topic.suggested_topic` | Topic assignment and the card's "why" panel |
| `negative_hits` (array of strings) | Rejection by negative constraint |
| `quality.score` (integer 1–5), `quality.reason` | The quality bar `tau_q` and the card |
| `quality.soundness.rating` | `major_concerns` caps the score at 2 |

`quality.originality`, `quality.significance` and `quality.presentation` are shown in quality-review
disagreements when present. Other fields are stored but not read.

Whatever the rubric, PaperGlean validates every reply against the filled schema, checks that the
classification belongs to the chosen profile, that `negative_hits` copies real constraints and that
`topic.topic_id` is an active topic, and caps `major_concerns` at 2. `validate` runs after these.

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

## Thesis labels

For a paper an Interest queue picked, and whose topic has theses (the claims that summarise the lines of work its
cards belong to), PaperGlean adds a `<known_theses>` block after the paper in the request's input and a `thesis`
object to the output schema: the known thesis the paper's main claim is an instance of (or a new one it proposes),
its relation (`new`, `advance`, `variant`, `repeat`) and what the paper adds. A repeat, a variant over the
thesis's limit, or a paper on a thesis the reader has seen enough of, is withheld and does not become a card
(`paperglean theses withheld` lists it). The rubric's instructions are untouched, so the prompt's cached prefix
stays the same, and Explore papers and topics with no theses get exactly the request they always did.

A plugin rubric needs no change: its schema gets the same `thesis` property, so it must be a JSON object schema
with `properties`, which registration already requires. Its `validate` function sees the output with `thesis` in
it when one was asked for. A rubric cannot reword the block today; open an issue if it needs to.

## What changes for stored screenings

- **Nothing already screened is screened again.** A paper with a stored screening never becomes a
  candidate again, whatever changes later. Selecting another rubric, or enabling or disabling a
  profile, changes only papers screened from then on.
- **Stored screenings keep displaying.** Cards, deep reads and `paperglean cards` show the stored
  `classification` and `profile` as plain strings, so a screening classified under `ai4science`
  still shows `Scientific resource` after the plugin is removed.
- **Quality review keeps counting them.** Agreement is grouped by the stored profile
  (`by_profile`) and classification (`by_classification`), not by the currently selected ones, and
  every rated card counts in the overall agreement and the `tau_q` suggestion. After a rubric
  change, compare `by_profile` groups to see whether the new rubric scores differently.
- **`profile_hash`** in the `screenings` table is the SHA-256 of `user/<user_id>/profile.yaml` at
  screening time. It records the researcher's profile, not the rubric or the profiles offered, and
  nothing reads it to decide what to screen. The stored `output.profile` says which contribution
  profile scored a paper.
