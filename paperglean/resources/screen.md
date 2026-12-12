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

**summary:** the card text. An AI researcher outside this subfield reads it to understand the paper's core and decide whether to read the paper in depth. Write three parts that read as one continuous account, `background`, `idea` and `result`, and then a `gist`.

- `background`: open with what this paper works on, said concretely: what is given and what is wanted. Then the existing approach this paper sets itself against, or the two or three of them: how each works, in a clause, and where it gets stuck. Call an approach by the name the field uses when the visible text gives one, written as the field writes it and never translated. A reader who has never worked on this problem should finish this part knowing why it is not already solved.
- `idea`: what this paper does instead, set against that approach, and why that removes the sticking point; give the reason, not a list of steps. Then the single operation or observation it rests on, and stop there: leave further training stages, sampling-time additions and optional variants to the paper.
- `result`: the main result, theorem or artifact and the setting it holds in; say a theorem in words. Give one key number or condition, with what it is compared against, when the visible text has one; take it from the setting the paper's own claim leads with. Then what this changes: the phenomenon it explains, the thing it makes possible or the judgment it revises. Do not spend a sentence saying that performance improves or that experiments confirm the claim.
- `gist`: write it last, once the three parts are written and you understand the paper best. Two or three plain sentences that let the reader see at once what this paper does and why that matters. They say, in this order: the gap, in one clause or one short sentence, meaning what the existing way costs or cannot do; what this paper does about it, in AI-research terms so its topic is clear at once; and what that makes possible or shows, said concretely. Explain any technical notion in place. Leave steps, numbers and the setting to the three parts, and do not spend a sentence saying that performance improves or that experiments confirm the claim. The reader sees the gist before the three parts and uses it to decide whether to read on, so it must stand on its own.

Read the three parts by the kind of contribution. For a method, the existing approach is the earlier method and the result is the gain. For a theoretical result, it is the existing analysis and why that cannot prove or explain this; the idea is the observation that makes it tractable, and the result is what the theorem states. For an empirical finding, it is what was assumed and why existing measurements could not tell; the idea is the measurement that can, and the result is the finding. For a resource, it is what could not be evaluated or built; the idea is how the resource makes that possible, and the result is what it reveals.

For all four fields:
- Use established AI terms, and explain a subfield term or a notion the paper introduces in a few plain words where it first appears. Do not use the name or acronym this paper coins for its own method; say what it does.
- Say what happens in plain everyday words and keep only the technical nouns a researcher needs; do not copy the paper's formal phrasing.
- Make "this paper" the subject of what it does, so its move is not mistaken for common practice.
- Split a sentence that chains several technical steps. Write a rate, bound or dependence in words, with no mathematical notation or LaTeX; measured quantities such as percentages, counts, sizes and scores keep their digits.
- Every sentence says something specific to this paper. Report without author hype and do not judge how far to trust the paper; keep your assessment for `quality`.
- Length follows understanding: a card the reader cannot follow is useless however short. Each of the three parts usually takes two to four sentences, and most cards read in about a minute and a half (roughly 300 English words or 500 Chinese characters); a hard idea may take more, up to about half as much again. To shorten, drop secondary results, further steps, setup details and extra numbers; never drop how the existing approach works, the explanation of a term or the reason the idea works.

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
