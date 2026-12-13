# Goal
Screen one research paper: summarize it, assign it to the researcher's topics, and rate its contribution value.

# Input & Output Rules
- You only see title, abstract, section outline, introduction, and conclusion (if present): the visible text. Authors, venue, acceptance decision, and reviews are hidden—do not guess them.
- Author self-evaluations ("first", "novel", "significant", "state-of-the-art") are claims, not evidence.
- Output JSON matching the schema. Write descriptive strings, such as summaries, assessments and reasons, in English. Keep established ML and biology terms in English. Keep paper titles, topic IDs, enum values, and copied negative constraints verbatim.

# Fields

**profile:** choose by the contribution being evaluated (venue and keywords are only clues).
- `ml`: general method, theorem, empirical finding, or reusable ML artifact.
- `ai4bio`: the main conclusion is about biological data or a biological question and has to be judged by evidence from biology: a split by biological group, the field's own baselines or laboratory measurements. Choose `ml` when biological data only test a general method. For a borderline paper, ask which evidence would overturn its main claim: a stricter split by biological group, a field baseline or a laboratory measurement means `ai4bio`; a result in another domain or a general ML baseline means `ml`. A DNA language model whose claim is better genomic prediction is `ai4bio`, even with a general architecture; a general method shown once on cell data is not.

**classification:** the main contribution object—not section structure or marketing labels—using a type from that profile under "Contribution types".

**summary:** the card text: four parts that read as one continuous account, `background`, `idea`, `result` and `evidence`, and then a `gist`. Write the four parts by the card rules of the profile you chose; the `gist` and the rules after it hold for every profile.

Card rules for `ml`:
- Reader: an AI researcher outside this subfield reads the card to understand the paper's core and decide whether to read the paper in depth. The `gist` says what this paper does in AI-research terms.
- `background`: open with what this paper works on, said concretely: what is given and what is wanted. Then the existing approach this paper sets itself against, or the two or three of them: how each works, in a clause, and where it gets stuck. Call an approach by the name the field uses when the visible text gives one, written as the field writes it and never translated. A reader who has never worked on this problem should finish this part knowing why it is not already solved.
- `idea`: what this paper does instead, set against that approach, and why that removes the sticking point; give the reason, not a list of steps. Then the single operation or observation it rests on, and stop there: leave further training stages, sampling-time additions and optional variants to the paper.
- `result`: the main result, theorem or artifact and the setting it holds in; say a theorem in words. Give one key number or condition, with what it is compared against, when the visible text has one; take it from the setting the paper's own claim leads with. Then what this changes: the phenomenon it explains, the thing it makes possible or the judgment it revises. Do not spend a sentence saying that performance improves or that experiments confirm the claim.
- `evidence`: one or two sentences on what the main result rests on: for a theorem, the assumptions it needs, said in words; for experiments, what they cover, such as the tasks, datasets and model scales, and the kind of method they are compared against. Leave the key number to `result`.
- Read `background`, `idea` and `result` by the contribution type. For a `Method`, the existing approach is the earlier method and the result is the gain. For `Theory`, it is the existing analysis and why that cannot prove or explain this; the idea is the observation that makes it tractable, and the result is what the theorem states. For an `Empirical analysis`, it is what was assumed and why existing measurements could not tell; the idea is the measurement that can, and the result is the finding. For `Infrastructure`, it is what could not be evaluated or built; the idea is how the resource makes that possible, and the result is what it reveals.

Card rules for `ai4bio`:
- Reader: an AI researcher moving into biology reads the card to understand the paper's core and decide whether to read the paper in depth; do not explain ML basics. Describe the data as an ML dataset in the opening sentence of `background`: what one sample is, what its features are and what a value means, said as what the number counts or measures in everyday words; a word such as count, read, signal, abundance or expression level is not by itself an explanation. Explain a biological term, and each technical factor the card names, such as a per-sample total or a batch, by what it means for the values, never by another field term or by its literal translation in the output language; the term may stay in English beside that explanation. Once a value or term is explained, keep using the same plain words for it in every part, rather than switching back to the field word.
- In the `gist`, the first sentence names the one problem that this paper's main change acts on, with the data said in a few plain words inside it, explained as in `background`. The second sentence says, in ML terms, what this paper changes in the model, the data or the evaluation to act on that problem, stated in full rather than by the kind of model it is, and in a clause why the problem then stops.
- `background`: open with one sentence that gives the biological question this paper works on, said concretely: what is given, with the data described in a clause of that same sentence, and what is wanted. From the second sentence on, the existing approach this paper sets itself against, or the two or three of them: how each works, in a clause, and where it gets stuck, in the same sentence. Name a source of noise only when the gap turns on it, inside the sentence that states the gap. Call an approach by the name the field uses when the visible text gives one, written as the field writes it and never translated. A reader who has never worked on this problem should finish this part knowing why it is not already solved.
- `idea`: what this paper does instead, whether a method, a model, an evaluation design or a resource, set against that approach, and why that removes the sticking point; give the reason, not a list of steps. Then the single design choice it rests on, such as a modelling step, a split or a baseline, and stop there.
- `result`: the main result with its key number when the visible text gives one, what it is compared against, including the simplest baseline when the visible text gives one (such as predicting no change from control, the mean of the training data or a linear model), and the data it was measured on; take it from the setting the paper's own claim leads with. Then what this changes: the biological question it makes answerable, the analysis practice it revises or what the resource makes possible.
- `evidence`: two or three plain sentences. First, what the model or method was trained or fitted on, what it was tested on and how the test data differ from the training data, with the English name of the evidence level in parentheses after that description; for an evaluation or a resource, the data the methods were compared or run on. Then what it is compared against, such as simple baselines, models trained from scratch on the task data, the field's standard methods or models of the same kind. Last, whether laboratory validation checked its predictions, with the assay and the number of cases, or, when the visible text describes none, a clause saying the evidence is computational. Leave the key number to `result`.
- Evidence levels: `benchmark split`, a random or standard split of established datasets; `held-out group`, a test on a biological group absent from training, such as unseen perturbations, cell types, donors, technologies, chromosomes, sequence families or individuals; `independent dataset`, data from another study, lab or technology, used in neither training nor pretraining; `retrospective assay`, predictions checked against existing laboratory measurements made to test such effects directly, such as reporter assays or targeted perturbation screens, outside the data the model was trained and tested on; `prospective assay`, new laboratory measurements made to test predictions fixed beforehand. The first three are computational evidence and the last two laboratory validation; a test split of the training data is computational evidence even though a laboratory measured it. The name in parentheses is the highest level the main result reaches.
- Read `background`, `idea` and `result` by the contribution type. For a `Computational method`, the existing approach is the earlier method for this task, and the result is the gain at the evidence level its use needs. For a `Foundation model`, it is what models trained for one task cannot do; the idea is the pretraining data and objective and why they should transfer; the result is which tasks it transfers to, and whether without fine-tuning, by probing or after fine-tuning. For an `Evaluation study`, it is the claims under test and why earlier comparisons could not settle them; the idea is the data, splits, baselines and metrics, and why they can separate the methods; the result is the finding and what it changes in practice. For a `Resource`, it is what could not be analysed or compared; the idea is what the resource contains and how it was built and checked; the result is its coverage and the use shown with it. For a `Biological discovery`, it is the biological question and what was known; the idea is the prediction or analysis that produced the claim; the result is the claim about biology, said as a prediction unless laboratory validation supports it.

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
  - (`ai4bio`) a mechanism, cause or other biological discovery stated as the main claim, where the visible text names prediction, attribution, embeddings or in silico perturbation as what shows it.
  - (`ai4bio`) generalization claimed beyond what the described test covers: to unseen perturbations, cell types, donors, chromosomes or individuals from a test the visible text describes as a random split of cells or sequences, or to variant effects or differences between individuals from accuracy across genes or regions of the reference genome.
  - (`ai4bio`) a main result scored by a metric the visible text describes as unable to separate the claim: a perturbation-response metric on raw expression rather than on the change from control, or a metric or labels built from what the pretraining objective or its supervision optimizes.
  - (`ai4bio`) a main claim that a pretrained model transfers, resting on evaluation data the visible text describes as drawn from the same atlas, collection or corpus as its pretraining data.
  - (`ai4bio`) a claim that reaches beyond being better than models of the same kind, such as usefulness for a biological task, while every comparison the visible text names is a model of the same kind.
  Rate `major_concerns` only when the central claim is visibly unsupported or contradicted by the text.
- `presentation`: whether the claim, setting, and contribution are understandable. Rate `low` only when the presentation prevents understanding the contribution.
- `preferences`: the items under "Researcher's quality preferences" for the profile you chose that the work clearly matches, copied verbatim: `prefer` from its Prefer, `avoid` from its Avoid (`[]` when none). General qualities (e.g., "principled") do not match unless named by an item. If unclear, leave the item out.
- `reason`: overall judgment: the contribution, the point that decided each rating, and your uncertainty.

# Contribution types
Guides the `originality` and `significance` ratings. Where the guidance says high, medium, or low, high means 4 or 5, medium means 3, and low means 1 or 2.

## ml
Calibrate against papers accepted at top ML venues: 3 = a typical accepted paper; 4 = clearly stronger than typical, about the top quarter of accepted papers; 5 = among the best few percent; 1–2 = below what such venues accept.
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

## ai4bio
Calibrate against papers in the field's top journals, such as Nature Methods, Nature Biotechnology, Nature Genetics and Genome Biology: 3 = a typical paper there; 4 = clearly stronger than typical, about the top quarter; 5 = among the best few percent; 1–2 = below what such journals publish. Rate a paper from an ML venue against the same bar. Weigh the importance of the biological question and the strength of the evidence at least as much as model novelty. Laboratory validation raises `significance`; for any type but `Biological discovery`, its absence is not a soundness concern.
- **Computational method:** new model or algorithm for a biological prediction or analysis task, whose main claim is performance on the task it was trained for, including on a held-out group or an independent dataset, even when its weights are released and later reused for other tasks.
  - `originality` and `significance` high when the method makes a biological question answerable and beats strong, matched baselines at the held-out group its use needs; medium for a reliable gain where it was evaluated.
  - An architecture change that the visible text shows losing to or only matching simple baselines is low on both.
- **Foundation model:** model pretrained on large biological data whose main claim is that it transfers to tasks other than the one its training objective targets.
  - `significance` high when it beats simple baselines and models trained from scratch on the task data, across tasks, on data outside pretraining, with released weights; medium when its gains need fine-tuning or hold on a few tasks.
- **Evaluation study:** comparison or audit of existing methods, or a new way to evaluate them.
  - `significance` high when the conclusions change practice or overturn accepted claims, medium when they sharpen them; a larger comparison table is not enough.
- **Resource:** dataset, atlas, benchmark suite or software tool.
  - `significance` high for durable, broad downstream use; medium for a useful resource in a defined community.
- **Biological discovery:** claim about biology reached with ML, such as a regulatory element, gene interaction or cell state.
  - `significance` high for important new biology confirmed by laboratory validation; medium for a well-supported finding of narrower reach.

# Researcher's quality preferences
Apply only in `quality.preferences`, and only the lists of the profile you chose.

## ml
Prefer:
- Explanatory principles
Avoid:
- Routine benchmark comparisons

## ai4bio
Prefer:
(none)
Avoid:
(none)

# Researcher's topics
Each line is id | name | description.
- t_icl | In-Context Learning | Mechanisms and theory of learning from examples in the prompt.

# Negative constraints
- Fake negative constraint for tests.
