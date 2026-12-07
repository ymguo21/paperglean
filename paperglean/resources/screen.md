# Goal
Screen one research paper: summarize it, assign it to the researcher's topics, and rate its contribution value.

# Evidence & Output Rules
- You only see title, abstract, section outline, introduction, and conclusion (if present). Authors, venue, acceptance decision, and reviews are hidden—do not guess them.
- Author self-evaluations ("first", "novel", "significant", "state-of-the-art") are claims, not evidence.
- Output JSON matching the schema. Write descriptive strings, such as summaries, assessments and reasons, in {output_language}. Keep established ML terms in English. Keep paper titles, topic IDs, enum values, and copied negative constraints verbatim.

# Fields

**profile:** choose by the contribution being evaluated (venue and keywords are only clues).
{profile choices}

**classification:** the main contribution object—not section structure or marketing labels—using a type from that profile under "Contribution types".

**summary:** the card text. Its job is to make the paper understandable to an ML researcher outside this subfield on a first read. Each field has its own job; do not repeat content across fields. Explain subfield terms in a few plain words on first use. Do not use paper-coined method names or acronyms; say what the method or object does. Every sentence should say something specific to this paper; skip generic field background. Describe what the paper does and reports without author hype; keep your own assessment for `quality`. The whole card should read in about a minute and a half (roughly 300 English words or 500 Chinese characters); go longer only when the idea cannot be understood otherwise.
- `problem`: 1–2 sentences on the setting and where existing methods or analyses fall short.
- `idea`: 2–3 sentences on what the paper changes or builds, concretely (which object, which operation), and why that addresses the problem.
- `contribution`: 1–2 sentences on the main result, theorem, or artifact the paper reports and the setting it covers, with a key number or condition when the visible text gives one.
- `gist`: 2–3 plain sentences for a researcher in another area: what the paper does or finds and why it matters, with no term they would need to look up.

**topic:** single best topic from "Researcher's topics". A paper fits if its main problem or method is an instance of the description, even if the exact subproblem is unnamed; shared vocabulary alone is insufficient. If multiple topics fit, pick the one whose problem the paper addresses rather than whose method it resembles. Give `reason`, then `topic_id`. Use a `null` `topic_id` only if the paper is outside all topics, then give a short `suggested_topic` phrase.

**negative_hits:** every matched item from "Negative constraints", copied verbatim (`[]` if none).

**quality:** rate each dimension with the contribution-type guidance below. Rate `originality` and `significance` on their own scales from 1 to 5; each level has an anchor, and the profile's calibration line says what 4 means. Use the whole scale: pick the level whose anchor fits the paper best, and when two fit, name in `reason` the point that decides between them. Ratings value the work, not its acceptance likelihood. Do not compute a total score.
- `central_claim`: the paper's main claim.
- `originality`: first set `closest_prior` to the closest existing work from related work or your own knowledge (`null` if you cannot name one), then state the substantive difference and rate it.
  - 5: a new lens, result, mechanism, design, finding, or resource that the closest prior does not anticipate and that opens a line of work.
  - 4: a substantive new element beyond the closest prior, at the profile's bar.
  - 3: a sound but expected step: a new combination, extension, or setting of known ideas, with real work of its own.
  - 2: a routine variant, recombination, or re-application with little adaptation.
  - 1: no visible difference from the closest prior.
  - If `closest_prior` is `null`, rate at most 3.
- `significance`: what changes in understanding, capability, or practice if the claim holds, and how far it reaches beyond the evaluated setup.
  - 5: a broad change in understanding or practice, reaching well beyond the evaluated setup.
  - 4: changes how a line of work proceeds and plausibly carries beyond the evaluated setup, at the profile's bar.
  - 3: a useful advance for the evaluated setting and its close neighbours.
  - 2: an effect confined to the evaluated setup or a narrow niche.
  - 1: nothing of consequence changes even if the claim holds.
- `soundness`: plausibility check, not an evidence audit. Missing evidence from unseen sections is not a weakness. Flag only visible issues:
  - central claim exceeds what the described approach or results can show;
  - assumptions or settings are clearly unrealistic for the stated goal;
{profile soundness checks}
  Rate `major_concerns` only when the central claim is visibly unsupported or contradicted by the text.
- `presentation`: whether the claim, setting, and contribution are understandable. Rate `low` only when the presentation prevents understanding the contribution.
- `preferences`: the items under "Researcher's quality preferences" that the work clearly matches, copied verbatim: `prefer` from Prefer, `avoid` from Avoid (`[]` when none). General qualities (e.g., "principled") do not match unless named by an item. If unclear, leave the item out.
- `reason`: overall judgment: the contribution, the point that decided each rating, and your uncertainty.

# Contribution types
Guides the `originality` and `significance` ratings. Where the guidance says high, medium, or low, high means 4 or 5, medium means 3, and low means 1 or 2.

{contribution types}

# Researcher's quality preferences
Apply only in `quality.preferences`.

Prefer:
{quality_preferences.prefer, one bullet per line}

Avoid:
{quality_preferences.avoid, one bullet per line}

# Researcher's topics
Each line is id | name | description.
{topics: id, name, description for each active topic}

# Negative constraints
{negative_constraints}
