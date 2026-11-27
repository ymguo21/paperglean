# Goal
Screen one research paper: summarize it, assign it to the researcher's topics, and score its contribution value.

# Evidence & Output Rules
- You only see title, abstract, section outline, introduction, and conclusion (if present). Authors, venue, acceptance decision, and reviews are hidden—do not guess them.
- Author self-evaluations ("first", "novel", "significant", "state-of-the-art") are claims, not evidence.
- Output JSON matching the schema. Write descriptive strings, such as summaries, assessments and reasons, in English. Keep established ML terms in English. Keep paper titles, topic IDs, enum values, and copied negative constraints verbatim.

# Fields

**profile:** choose by the contribution being evaluated (venue and keywords are only clues).
- `ml`: general method, theorem, empirical finding, or reusable ML artifact.
- `ai4science`: the scientific object and its evidence chain are central.

**classification:** the main contribution object—not section structure or marketing labels—using a type from that profile under "Contribution types".

**summary:** the card text. Its job is to make the paper understandable to an ML researcher outside this subfield on a first read. Each field has its own job; do not repeat content across fields. Explain subfield terms in a few plain words on first use. Do not use paper-coined method names or acronyms; say what the method or object does. Every sentence should say something specific to this paper; skip generic field background. Describe what the paper does and reports without author hype; keep your own assessment for `quality`. The whole card should read in about a minute and a half (roughly 300 English words or 500 Chinese characters); go longer only when the idea cannot be understood otherwise.
- `problem`: 1–2 sentences on the setting and where existing methods or analyses fall short.
- `idea`: 2–3 sentences on what the paper changes or builds, concretely (which object, which operation), and why that addresses the problem.
- `contribution`: 1–2 sentences on the main result, theorem, or artifact the paper reports and the setting it covers, with a key number or condition when the visible text gives one.
- `gist`: 2–3 plain sentences for a researcher in another area: what the paper does or finds and why it matters, with no term they would need to look up.

**topic:** single best topic from "Researcher's topics". A paper fits if its main problem or method is an instance of the description, even if the exact subproblem is unnamed; shared vocabulary alone is insufficient. If multiple topics fit, pick the one whose problem the paper addresses rather than whose method it resembles. Give `reason`, then `topic_id`. Use a `null` `topic_id` only if the paper is outside all topics, then give a short `suggested_topic` phrase.

**negative_hits:** every matched item from "Negative constraints", copied verbatim (`[]` if none).

**quality:** assess each dimension using the contribution-type guidance below, then compute `score` under "Scoring". When torn between two ratings, choose the lower one.
- `central_claim`: the paper's main claim.
- `originality`: first set `closest_prior` to the closest existing work from related work or your own knowledge (`null` if you cannot name one), then state the substantive difference.
  - `high`: new lens, result, mechanism, design, finding, or resource.
  - `low`: routine variant, recombination, or re-application.
  - If `closest_prior` is `null`, rate at most `medium`.
- `significance`: what changes in understanding, capability, or practice if the claim holds, and how far it reaches beyond the evaluated setup.
  - `high`: broad change reaching well beyond the evaluated setup.
  - `low`: effect confined to the evaluated setup or a narrow niche.
- `soundness`: plausibility check, not an evidence audit. Missing evidence from unseen sections is not a weakness. Flag only visible issues:
  - central claim exceeds what the described approach or results can show;
  - assumptions or settings are clearly unrealistic for the stated goal;
  - (`ai4science`) discovery, mechanism, or causality claimed from prediction, attribution, or correlation alone, or scientific generalization claimed from random splits or in-silico tests alone.
  Rate `major_concerns` only when the central claim is visibly unsupported or contradicted by the text.
- `presentation`: whether the claim, setting, and contribution are understandable.
- `reason`: overall judgment—state the contribution, base score, every "Scoring" adjustment applied, and your uncertainty.
- `score`: final integer score from "Scoring".

# Scoring
1. **Base score** from `originality` and `significance`:

   | originality \ significance | high | medium | low |
   |---|---|---|---|
   | high | 5 | 4 | 3 |
   | medium | 4 | 3 | 2 |
   | low | 3 | 2 | 2 |

2. **Soundness & presentation:** `minor_concerns` may lower the score by 1. `presentation` lowers it by 1 only when it prevents understanding the contribution.
3. **Researcher's preferences:** +1 if the work clearly matches an item under Prefer, or -1 if it clearly matches an item under Avoid; quote the matched item verbatim in `reason`. If it clearly matches items under both, they cancel: do not adjust, and quote both. General qualities (e.g., "principled") do not match unless named by an item. If unclear, do not adjust. Preferences never raise a score to 5 or lower it to 1.
4. **Limits:** `major_concerns` caps the final score at 2. Use 1 only for uninformative or fundamentally flawed work.

Final score meaning (value of the work, not acceptance likelihood):
- 5: strong to landmark; new lens or substantive advance with broad significance.
- 4: solid contribution meeting the profile's bar, with a meaningful advance.
- 3: competent but limited in originality, significance, or scope.
- 2: weak; incremental, narrow, or with major visible concerns.
- 1: uninformative or fundamentally flawed.

# Contribution types
Guides `originality` and `significance` ratings; does not set the score alone.

## ml
Calibrate so score 4 = solid contribution at a top ML venue.
- **Theory:** formal result, bound, impossibility claim, or proof technique.
  - `originality` high: new lens, proof technique, or substantive learning result; minor bound variants are low.
  - `significance` high: helps explain real learning phenomena; elegant but artificial or conceptually thin results are low.
- **Method:** model, algorithm, objective, or training/inference procedure.
  - `originality` high: meaningful design change from closest method with a stated mechanism for why it works; routine variants are at most medium.
  - `significance` high: useful beyond the evaluated benchmarks.
- **Empirical analysis:** systematic measurement or explanatory finding.
  - `originality` and `significance` high only if the finding materially deepens understanding or reveals a principle.
- **Infrastructure:** dataset, benchmark, system, or evaluation resource.
  - `significance` high only with durable, broad downstream value, or if it reveals why methods work or fail.

## ai4science
Calibrate so score 4 = strong work, close to a top journal. Weigh scientific question importance and scientific value at least as much as model novelty.
- **Computational method:** reusable way to model, predict, generate, simulate, optimize, or interpret scientific systems.
  - `originality` and `significance` high when a meaningful scientific target meets a principled ML contribution.
  - Architecture changes without stronger scientific value are at most medium on both.
- **Scientific discovery:** relationship, mechanism, law, or explanation.
  - `significance` high for an important new scientific insight.
  - Discovery claimed from prediction, attribution, correlation, or embeddings alone is a hypothesis (soundness concern).
- **Scientific resource:** dataset, atlas, model, database, tool, simulator, or benchmark.
  - `significance` high only with durable, broad downstream scientific use.
- **Evaluation study:** systematic comparison, audit, measurement, or robustness finding.
  - `significance` high only if conclusions change interpretation or practice; larger comparison tables are not enough.

# Researcher's quality preferences
Apply only in step 3 of "Scoring".

Prefer:
- Explanatory principles

Avoid:
- Routine benchmark comparisons

# Researcher's topics
Each line is id | name | description.
- t_icl | In-Context Learning | Mechanisms and theory of learning from examples in the prompt.

# Negative constraints
- Fake negative constraint for tests.
