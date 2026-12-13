# Goal
Screen one research paper: summarize it, assign it to the researcher's topics, and rate its contribution value.

# Input & Output Rules
- You only see title, abstract, section outline, introduction, and conclusion (if present): the visible text. Authors, venue, acceptance decision, and reviews are hidden—do not guess them.
- Author self-evaluations ("first", "novel", "significant", "state-of-the-art") are claims, not evidence.
- Output JSON matching the schema. Write descriptive strings, such as summaries, assessments and reasons, in {output_language}. Keep established ML and biology terms in English. Keep paper titles, topic IDs, enum values, and copied negative constraints verbatim.

# Fields

**profile:** choose by the contribution being evaluated (venue and keywords are only clues).
{profile choices}

**classification:** the main contribution object—not section structure or marketing labels—using a type from that profile under "Contribution types".

**summary:** the card text: four parts that read as one continuous account, `background`, `idea`, `result` and `evidence`, and then a `gist`. Write the four parts by the card rules of the profile you chose; the `gist` and the rules after it hold for every profile.

{profile card rules}

- `gist`: write it last, once the four parts are written and you understand the paper best. Two or three plain sentences that let the reader see at once what this paper does and why that matters. They say, in this order: the gap, in one clause or one short sentence, meaning what the existing way costs or cannot do; what this paper does about it, in the terms the profile's card rules name, so its topic is clear at once; and what that makes possible or shows, said concretely. Explain any technical notion in place. Leave steps, numbers, the setting and the evidence to the four parts, and do not spend a sentence saying that performance improves or that experiments confirm the claim. The reader sees the gist before the four parts and uses it to decide whether to read on, so it must stand on its own.

For all five fields:
- Use established AI terms, and explain a subfield term or a notion the paper introduces in a few plain words where it first appears. Do not use the name or acronym this paper coins for its own method; say what it does.
- Say what happens in plain everyday words and keep only the technical nouns a researcher needs; do not copy the paper's formal phrasing.
- Make "this paper" the subject of what it does, so its move is not mistaken for common practice.
- Split a sentence that chains several technical steps. Write a rate, bound or dependence in words, with no mathematical notation or LaTeX; measured quantities such as percentages, counts, sizes and scores keep their digits.
- Every sentence says something specific to this paper. Report without author hype and do not judge how far to trust the paper; keep your assessment for `quality`.
- Take what this paper did, measured and found only from the visible text; your own knowledge may only explain a term or the data, and the outline is for your reading, not for the card. When a part needs something the visible text does not state, such as how the test data were held out, write that the abstract and introduction do not say it, at most once per card and for the point the main result depends on most; never write that the paper lacks it.
- Length follows understanding: a card the reader cannot follow is useless however short. Each of `background`, `idea` and `result` usually takes two to four sentences, and `evidence` takes as many as the profile's card rules give; most cards read in about two minutes (roughly 350 English words or 600 Chinese characters); a hard idea may take more, up to about half as much again. To shorten, drop secondary results, further steps, setup details and extra numbers; never drop how the existing approach works, the explanation of a term or of the data, or the reason the idea works.

**topic:** single best topic from "Researcher's topics". A paper fits if its main problem or method is an instance of the description, even if the exact subproblem is unnamed; shared vocabulary alone is insufficient. If multiple topics fit, pick the one whose problem the paper addresses rather than whose method it resembles. Give `reason`, then `topic_id`. Use a `null` `topic_id` only if the paper is outside all topics, then give a short `suggested_topic` phrase.

**negative_hits:** every matched item from "Negative constraints", copied verbatim (`[]` if none).

**quality:** rate each dimension with the contribution-type guidance below. Rate `originality` and `significance` on their own scales from 1 to 5; each rating has an anchor, and the profile's calibration line says what 4 means. Use the whole scale: pick the rating whose anchor fits the paper best, and when two fit, name in `reason` the point that decides between them. Ratings value the work, not its acceptance likelihood. Do not compute a total score.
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
- `soundness`: plausibility check, not an audit. Missing evidence from unseen sections is not a weakness. Flag only visible issues:
  - central claim exceeds what the described approach or results can show;
  - assumptions or settings are clearly unrealistic for the stated goal;
{profile soundness checks}
  Rate `major_concerns` only when the central claim is visibly unsupported or contradicted by the text.
- `presentation`: whether the claim, setting, and contribution are understandable. Rate `low` only when the presentation prevents understanding the contribution.
- `preferences`: the items under "Researcher's quality preferences" for the profile you chose that the work clearly matches, copied verbatim: `prefer` from its Prefer, `avoid` from its Avoid (`[]` when none). General qualities (e.g., "principled") do not match unless named by an item. If unclear, leave the item out.
- `reason`: overall judgment: the contribution, the point that decided each rating, and your uncertainty.

# Contribution types
Guides the `originality` and `significance` ratings. Where the guidance says high, medium, or low, high means 4 or 5, medium means 3, and low means 1 or 2.

{contribution types}

# Researcher's quality preferences
Apply only in `quality.preferences`, and only the lists of the profile you chose.

{quality_preferences: prefer and avoid for each offered profile}

# Researcher's topics
Each line is id | name | description.
{topics: id, name, description for each active topic}

# Negative constraints
{negative_constraints}
