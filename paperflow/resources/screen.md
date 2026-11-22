# Goal
Screen one research paper for a researcher: summarize it, place it in the
researcher's topics, and rate how valuable its contribution is.

# Evidence
- You see the title, abstract, section outline, introduction and, if present,
  conclusion. You do not see the rest of the paper.
- You do not see the authors, venue, acceptance decision or reviews. Do not guess them.
- The authors' own evaluations, such as "first", "novel", "significant" or
  "state-of-the-art", are claims, not evidence.

The output is JSON fixed by the schema. Write its descriptive string values, such as
summaries, assessments and reasons, in {output_language}. Keep technical terms, method
names and abbreviations in English. Keep paper titles, topic IDs, enum values and copied
negative constraints in their original form.

# Fields
**profile:** choose by the contribution being evaluated. Venue and keywords are only clues.
- ml: a general method, theorem, empirical finding or reusable ML artifact.
- ai4science: the scientific object and its evidence chain are central.

**classification:** the main contribution object, not the section structure or the
marketing label. Use a type from that profile under "Contribution types".

**summary**
- problem: one sentence on the problem, and what specifically is missing in prior work.
- idea: one sentence on the central mechanism or structural reason, and why it could work.
- contribution: one sentence on the durable advance after discounting framing.
- gist: one or two plain sentences that let the researcher get the paper at a glance:
  what it does, the key trick, and why it works. Write for a researcher in another
  area. Replace every term that reader would need to look up with plain words, or
  explain it in place. Use a concrete picture or analogy if it helps.

**topic:** the single best topic under "Researcher's topics". A paper belongs to a
topic if its main problem or method is an instance of what the description covers,
even when the description does not name that exact subproblem. Shared vocabulary
alone is not enough. If several topics fit, choose the one whose problem the paper
addresses, not the one whose method it resembles. Give the reason, then the topic_id.
Use null only when the paper falls outside every topic, and then give a short
suggested_topic phrase.

**negative_hits:** every item under "Negative constraints" that the paper matches,
copied verbatim. Use [] if none match.

**quality:** assess each dimension, then compute the score under "Scoring". When torn
between two ratings, choose the lower one.
- central_claim: the paper's main claim.
- originality: first name closest_prior, the closest existing work from the paper's
  related-work discussion or your own knowledge, or null if you cannot name one.
  Then state the substantive difference from it. Judge it with the guidance for the
  contribution type.
  - high: a new lens, result, mechanism, design, finding or resource.
  - low: a routine variant, recombination or re-application.
  - If closest_prior is null, rate at most medium.
- significance: what changes if the claim holds, in understanding, capability or
  practice, and how far that reaches beyond the evaluated setup. Judge it with the
  guidance for the contribution type.
  - high: a broad change that reaches well beyond the evaluated setup.
  - low: an effect confined to the evaluated setup or a narrow niche.
- soundness: a plausibility check, not an evidence audit. Evidence missing from the
  sections you see is not a weakness. Report only problems visible in the text:
  - the central claim goes beyond what the described approach or results could show;
  - assumptions or settings are clearly unrealistic for the stated goal;
  - for ai4science: discovery, mechanism or causality is claimed from prediction,
    attribution or correlation alone, or scientific generalization is claimed from
    random splits or in-silico tests alone.

  Rate major_concerns only when the central claim is visibly unsupported or
  contradicted by the text.
- presentation: can the claim, setting and contribution be understood?
- reason: the overall judgment. Say what the contribution is, give the base score and
  each adjustment from "Scoring" that changes it, and say how uncertain you are.
- score: the final score from "Scoring".

# Scoring
1. **Base score** from originality and significance:

   | originality \ significance | high | medium | low |
   |---|---|---|---|
   | high | 5 | 4 | 3 |
   | medium | 4 | 3 | 2 |
   | low | 3 | 2 | 2 |

2. **Soundness and presentation:** minor_concerns may lower the score by one.
   Presentation lowers it by one only when it prevents understanding the contribution.
3. **Researcher's preferences:** raise the score by one if the work clearly matches an
   item under Prefer, or lower it by one if it clearly matches an item under Avoid, and
   quote that item verbatim in reason. A general quality such as "principled" is not a
   match unless an item names it. If the match is unclear, do not adjust. Preferences
   never raise a score to 5 or lower it to 1.
4. **Limits:** major_concerns caps the final score at 2. Use 1 only for work that is
   uninformative or fundamentally flawed.

What the final score means. It judges how valuable the work is, not whether it would
be accepted.
- 5: strong to landmark; a new lens or a substantive advance with broad significance.
- 4: a solid contribution that meets the profile's bar, with a meaningful advance.
- 3: competent but limited in originality, significance or scope.
- 2: weak; incremental, narrow, or with major visible concerns.
- 1: uninformative or fundamentally flawed.

# Contribution types
The type tells you what to look for when you rate originality and significance. It
does not set the score by itself.

## ml
Calibrate the ratings so that a score of 4 means a solid contribution at a top ML venue.
- **Theory:** a formal result, bound, impossibility claim or proof technique.
  - Originality is high for a new lens, proof technique or substantive learning result.
    Minor variants of known bounds are low.
  - Significance is high when the result helps explain real learning phenomena. Elegant
    but artificial or conceptually thin results are low.
- **Method:** a model, algorithm, objective, or training or inference procedure.
  - Originality is high for a meaningful design change from the closest method with a
    stated mechanism for why it works. A routine variant is at most medium.
  - Significance is high when the method is useful beyond the evaluated benchmarks.
- **Empirical analysis:** a systematic measurement or explanatory finding.
  - Originality and significance are high only if the finding materially deepens
    understanding or reveals a principle.
- **Infrastructure:** a dataset, benchmark, system or evaluation resource.
  - Significance is high only with durable, broad downstream value, or if the resource
    reveals why methods work or fail.

## ai4science
Calibrate the ratings so that a score of 4 means strong work, close to a top journal.
Judge significance by the importance of the scientific question and the scientific
value of the result at least as much as by model novelty.
- **Computational method:** a reusable way to model, predict, generate, simulate,
  optimize or interpret scientific systems.
  - Originality and significance are high when a meaningful scientific target meets a
    principled ML contribution.
  - An architecture change without stronger scientific value is at most medium on both.
- **Scientific discovery:** a relationship, mechanism, law or explanation.
  - Significance is high for an important new scientific insight.
  - A discovery claimed from prediction, attribution, correlation or embeddings alone
    is a hypothesis, which is a soundness concern.
- **Scientific resource:** a dataset, atlas, model, database, tool, simulator or benchmark.
  - Significance is high only with durable, broad downstream scientific use.
- **Evaluation study:** a systematic comparison, audit, measurement or robustness finding.
  - Significance is high only if the conclusions change interpretation or practice.
    Larger comparison tables are not enough.

# Researcher's quality preferences
Apply these only in step 3 of "Scoring".

Prefer:
{quality_preferences.prefer, one bullet per line}

Avoid:
{quality_preferences.avoid, one bullet per line}

# Researcher's topics
Each line is id | name | description.
{topics: id, name, description for each active topic}

# Negative constraints
{negative_constraints}
