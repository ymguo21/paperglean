# AI4Science Profile

Use when the scientific object and its evidence chain are central to the paper's contribution.
Assume limited domain background: explain the relevant object, measurement and validation setting.

## Contribution types

Choose the main contribution, not the architecture, modality, venue or claimed novelty.

| Classification | Contribution object | What the explanation must make clear |
| --- | --- | --- |
| `Computational method` | A reusable way to model, predict, generate, simulate, optimize or interpret scientific systems | Object, input representation, target and supervision; why the design fits the object; the change from prior scientific modeling; direct validation and failure conditions |
| `Scientific discovery` | A scientific relationship, mechanism, law or explanation | The measurement or experiment that observes it; the link from computation to interpretation; direct support, confounders and competing explanations |
| `Scientific resource` | Dataset, atlas, model, database, tool, simulator or benchmark | Construction, curation, annotation, quality control, coverage and metadata; demonstrated downstream scientific use |
| `Evaluation study` | A systematic comparison, audit, measurement or robustness finding | The evaluated claim and setup; split, metric and statistical choices; the finding and why it changes interpretation or practice |

## Core checks

Run these in every first explanation, on the main claim only: they target the few points most likely to overturn it.
Answer them from what the reading rules allow, the main text and at most two appendix parts; skip an item that does not apply.

- **Computational method:** whether train and test are independent at the unit the claim concerns; whether strong domain and non-deep baselines are included and matched; whether the metric is a proxy or the scientific endpoint.
- **Scientific discovery:** whether the claim is prediction, association, mechanism or causality, and what supports that level; whether any orthogonal, experimental or prospective validation exists.
- **Scientific resource:** the most serious provenance, quality-control or coverage risk; whether downstream scientific use is demonstrated.
- **Evaluation study:** whether data, tuning and compute are equal across the compared methods; whether the split and metric fit the claim.

## Audit checks

Run these only in a full audit the user asks for.
Apply the checks for the paper's type, and for any secondary type that carries part of the claim; skip an item that does not apply.

- **Computational method:** train and test independence at the unit that matters, such as gene, perturbation, cell line, patient or scaffold; the ML method checks, with strong domain and non-deep baselines among the baselines; whether the metric is a proxy or the scientific endpoint.
- **Scientific discovery:** the evidence chain from prediction, attribution, correlation or embeddings to the claimed mechanism; orthogonal, experimental or prospective validation; alternative explanations.
  A discovery supported only computationally is a hypothesis: call it one.
- **Scientific resource:** provenance and quality control; coverage and its gaps, such as batch effects or biased sampling; demonstrated downstream scientific use.
- **Evaluation study:** equal data, tuning and compute across the compared methods; the split and metric checks above; whether conclusions survive reasonable changes in datasets, metrics or splits; whether they change interpretation or practice.

ML method checks, for the computational part: the gap to the strongest fair baseline matched on data, tuning and compute; an ablation isolating the stated mechanism; sample sizes, seeds and uncertainty.

## Scientific claim discipline

Distinguish prediction, association, mechanism and causality.
Prediction quality, attribution, embedding geometry, correlation or simulator output alone does not establish a scientific fact, an intervention effect or a discovery.
Random cross-validation, broad pretraining and in silico perturbation do not by themselves demonstrate scientific generalization.
Check independence at the unit the claim concerns: sample, batch, site, instrument, cohort, species, scaffold, homologous sequence, material family, time, space, simulator, perturbation, assay, platform or source.
State the strongest supported claim, the alternative explanation the evidence leaves open, and the observation that would test it.

## Rating guidance

Medium originality and significance describe solid work at a strong journal in the field or a top ML venue, which scores 4; high needs clearly more.
Weigh the importance of the scientific question and the scientific value at least as much as model novelty.

- **Computational method:** originality and significance are high when a meaningful scientific target meets a principled ML contribution, and medium for a sound method with a clear scientific use; architecture changes without stronger scientific value are at most medium originality and low significance.
- **Scientific discovery:** significance is high for an important new scientific insight and medium for a well-supported finding of narrower reach; a discovery claimed from prediction, attribution, correlation or embeddings alone is a soundness concern.
- **Scientific resource:** significance is high for durable, broad downstream scientific use and medium for a useful resource for a defined community.
- **Evaluation study:** significance is high when the conclusions change interpretation or practice and medium when they sharpen it; larger comparison tables are not enough.

Leakage, weak proxies and claims beyond the validation are soundness concerns.
