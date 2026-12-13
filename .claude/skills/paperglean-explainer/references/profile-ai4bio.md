# AI4Bio Profile

Use when the main conclusion is about biological data or a biological question and has to be judged by evidence from biology: a split by biological group, comparison with the field's own baselines, or laboratory measurements.
Use the ML profile when biological data only test a general method.
To decide a borderline paper, such as a single-cell or genomics paper at an ML venue, ask which evidence would overturn its main claim: if it is a stricter split by biological group, a field baseline or a laboratory measurement, use this profile; if it is a result on another domain or a general ML baseline, use the ML profile.
A DNA language model whose claim is better genomic prediction belongs here, even with a general architecture; a general method shown once on cell data does not.

The rules below apply to any biological data; the items marked single-cell or genomics cover those two directions only.
Single-cell means models of measured single-cell data, such as cell representations, integration across batches, perturbation-response prediction and foundation models trained on cell atlases.
Genomics means models of DNA and RNA sequence, such as nucleotide language models, sequence-to-function models of gene regulation and prediction of gene expression from sequence.

## Explaining the biology

The reader knows ML but not this field.
Where each first matters, explain the experimental system: the assay and what it measures, the unit of observation and the main sources of noise; introduce each biological term by what it does.

- **Single-cell:** single-cell sequencing assays that count mRNA molecules per gene in each cell, and perturbation screens that read out such counts after perturbing chosen genes, where count depth varies for technical reasons and many zeros come from sampling; the cell as the unit of observation, and the perturbation, averaged over its cells, as the unit a perturbation model is scored on; batch effects between samples, labs and technologies; cells from one donor are not independent replicates.
- **Genomics:** genome-wide assays that measure chromatin accessibility, transcription-factor binding, histone marks or expression as tracks along the genome, each in one cell type, which a model predicts from a DNA sequence window; the window, the bin or the gene as the unit of observation, and the variant or individual for variant effects; homology between regions of the genome, and the reference genome showing only variation that evolution selected.

Name the standard datasets and benchmarks a result rests on, and what each one contains.

## Evidence levels

Every main finding names its evidence level, the strongest one that bears on it:

- `benchmark split`: a random or standard split of established datasets.
- `held-out group`: a test on a biological group absent from training, such as unseen perturbations, cell types, donors, technologies, chromosomes, sequence families or individuals.
- `independent dataset`: data from another study, lab or technology, used in neither training nor pretraining.
- `retrospective assay`: predictions compared with existing laboratory measurements made to test such effects directly, such as reporter assays, outside the data the model was trained and tested on.
- `prospective assay`: new laboratory measurements made to test predictions fixed beforehand.

The first three are computational evidence; the last two are laboratory validation.
A test split of the training data is computational evidence even though a laboratory measured it.
Within each kind the order is not strict: an independent dataset split at random can be weaker than a held-out group.
An assay that intervenes, such as a perturbation screen or a reporter assay, bears on cause; an observational one, such as population expression data, bears on association.

An assay is orthogonal when it measures something other than the data the model was trained on, such as a reporter assay for a model trained on genome-wide tracks.
Report laboratory validation with what was tested, the assay, how many cases, whether it was retrospective or prospective and orthogonal, and what came out.

## Contribution types

Choose the main contribution, not the architecture, the venue or the paper's own label.

| Classification | Contribution object | What the explanation must make clear |
| --- | --- | --- |
| `Computational method` | A new model or algorithm for a biological prediction or analysis task | The biological task and data; what the method changes from the approach it sets itself against; the held-out group and baselines of its evaluation; the evidence level of its main result |
| `Foundation model` | A model pretrained on large biological data and released for many downstream tasks | Pretraining data and objective; which tasks use it zero-shot, by probing or after fine-tuning; how it compares with simple baselines and from-scratch baselines; overlap between pretraining and test data |
| `Evaluation study` | A comparison or audit of existing methods, or a new way to evaluate them | The claims under test; the data, splits, baselines and metrics, and why they can separate the methods; the finding and what it changes in practice |
| `Resource` | A dataset, atlas, benchmark suite or software tool | Construction, quality control and coverage; who uses it and for what; demonstrated downstream use |
| `Biological discovery` | A claim about biology reached with ML, such as a regulatory element, gene interaction or cell state | The prediction or analysis that produced it; the evidence level reached; what laboratory validation showed and what was only predicted |

The main claim separates the first two types.
It is a `Foundation model` when the main claim is that one pretrained model transfers to tasks other than the one its training objective targets; it is a `Computational method` when the main claim is performance on the task the model was trained for, including on a held-out group or an independent dataset, even when its weights are released and later reused for other tasks.

## Core checks

Run these in every first explanation, on the main claim only: they target the few points most likely to overturn it.
Answer them from what the reading rules allow; skip an item that does not apply.
The simple baselines of each direction are the ones the single-cell items and genomics items under Audit checks name; a first explanation may name them.

- **Computational method:** whether the held-out group matches the claim; whether simple baselines and the field's standard methods are compared under matched data and tuning; whether the metric measures what the claim needs, such as the change from control rather than raw expression.
- **Foundation model:** whether test data overlap the pretraining data; whether it beats simple baselines and from-scratch baselines, models trained only on the task data, without fine-tuning or only after it; whether the evaluation metric or labels are independent of the pretraining objective and its supervision; whether model size and pretraining data vary together where a scaling claim is made.
- **Evaluation study:** whether tuning effort is equal across the methods compared; whether the datasets, splits and metrics cover the claim, and whether the conclusion holds across them.
- **Resource:** the most serious quality or coverage risk, such as batch structure or biased sampling; whether downstream use is demonstrated rather than asserted.
- **Biological discovery:** whether the evidence is computational only or includes laboratory validation, and whether that is orthogonal or prospective; whether a technical confound or known biology could produce the same prediction.

## Audit checks

Run these only in a full audit the user asks for.
Apply the checks for the paper's type, and for any secondary type that carries part of the claim; skip an item that does not apply.

- **Computational method:** independence at the held-out group the claim concerns, and no test data in feature selection, preprocessing or tuning; the gap to the strongest fair baseline matched on data, tuning and compute; seeds, splits and intervals; results on an independent dataset.
- **Foundation model:** the pretraining corpus against every evaluation dataset; zero-shot or probing results next to fine-tuned ones; random or untrained embeddings as a control for the value of pretraining; compute against the from-scratch baseline.
- **Evaluation study:** neutral design, including whether the original authors could check their method's setup; whether a metric rewards predictions close to the control or the average; sensitivity to the choice of datasets, metrics and splits.
- **Resource:** provenance, quality control and batch structure; coverage and its gaps; availability of data, code and exact splits.
- **Biological discovery:** the chain from prediction or attribution to the claimed biology; alternative explanations such as batch, count depth, selection bias or correlation shaped by evolution; laboratory validation, its number of cases, and whether it was orthogonal and prospective.

Single-cell items:

- The held-out group for perturbation prediction is an unseen perturbation or an unseen combination, not randomly split cells; cell type or cell-line transfer needs a held-out cell type or line.
- Simple baselines: no change from control and the mean over training perturbations; for combinations, the sum of the single-perturbation effects; a linear model on gene embeddings.
- Metrics on the change from control or on differentially expressed genes, not only on expression, and a check that systematic differences between perturbed and control cells do not explain the score.
- For representations and integration: both batch removal and conservation of biological variation; selection of highly variable genes, Harmony and scVI among the baselines; a batch that is a different technology or study, not only another run.
- Statistics whose replicates are donors or samples, not cells.

Genomics items:

- Test regions on held-out chromosomes, and homology between training and test sequences controlled; for RNA structure or function, a split between sequence families.
- Variant-effect claims tested across individuals or on measured variants, including the direction of effect, and not only across genes on the reference genome.
- Tuned from-scratch baselines on one-hot sequence for a pretrained language model; probing results that separate the pretraining from the fine-tuning.
- For claims about long-range regulation, performance by distance from the gene and comparison with measured effects of distal elements.

## Biological claim discipline

Distinguish prediction, association, mechanism and cause.
Prediction accuracy, attribution maps, embedding structure and in silico perturbation are computational evidence; a claim about biology resting on them alone is a hypothesis: call it one.
Agreement with a known regulator or known biology is a sanity check, not a discovery.
Random splits, broad pretraining and benchmark scores do not by themselves show generalization to new biology.
Say what laboratory validation showed, what was shown computationally, and what was only predicted or read into it.

## Rating guidance

Medium originality and significance describe solid work at a top journal of the field, such as Nature Methods, Nature Biotechnology, Nature Genetics or Genome Biology, which scores 4; high needs clearly more.
Rate a paper from an ML venue against the same bar.
Weigh the importance of the biological question and the strength of the evidence at least as much as model novelty.

- **Computational method:** originality and significance are high when the method makes a biological question answerable and beats strong, matched baselines at the held-out group its use needs; medium for a reliable gain where it was evaluated; an architecture change that does not beat simple baselines is low on both.
- **Foundation model:** significance is high when it beats simple baselines and from-scratch baselines across tasks on data outside pretraining, with released weights; medium when its gains need fine-tuning or hold on a few tasks.
- **Evaluation study:** significance is high when the conclusions change practice or overturn accepted claims, and medium when they sharpen them; a larger comparison table is not enough.
- **Resource:** significance is high for durable, broad downstream use, and medium for a useful resource in a defined community.
- **Biological discovery:** significance is high for important new biology confirmed by laboratory validation, and medium for a well-supported finding of narrower reach.

Laboratory validation raises the evidence; its absence is not a soundness concern for a method, a foundation model, an evaluation study or a resource.
A biological discovery or mechanism that is the main claim and rests on prediction alone is a soundness concern; claimed as interpretation, it is a caveat.
Leakage across the held-out group, pretraining overlap and a metric that rewards predicting the control are soundness concerns when the main result rests on them.
Missing simple baselines are decided by the claim: when the paper claims only to be better than models of the same kind, such as other foundation models, they are a caveat; otherwise, when the main result rests on the comparison, they lower the score by 1.
Missing code, weights or data lower significance; they are not soundness concerns.
