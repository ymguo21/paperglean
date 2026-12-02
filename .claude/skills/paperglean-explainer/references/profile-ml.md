# Machine Learning Profile

Use when the primary contribution is general ML knowledge or capability.

## Contribution types

Choose the main contribution, not the venue, section structure or marketing label.

| Classification | Contribution object | What the explanation must make clear |
| --- | --- | --- |
| `Theory` | Formal result, bound, impossibility claim or proof technique | Setting and assumptions; the exact claim; the proof route and its key step; what the result explains |
| `Method` | Model, algorithm, objective, or training or inference procedure | Change from the closest method; the essential design choices; the claimed mechanism and the evidence that separates it from alternatives |
| `Empirical analysis` | Systematic measurement or explanatory finding | Construction and measurement choices; the pattern established; its uncertainty; where observation ends and interpretation begins |
| `Infrastructure` | Reusable dataset, benchmark, system or evaluation resource | Construction and quality control; intended users; demonstrated downstream value; coverage and durability limits |

## Core checks

Run these in every first explanation, on the main claim only: they target the few points most likely to overturn it.
Answer them from what the reading rules allow, the main text and at most two appendix parts; skip an item that does not apply.

- **Theory:** whether the assumptions are too strong for the stated goal; whether the key step holds, judged from the main-text sketch and the statement of the lemma it uses; whether the result holds only in an artificial setting.
- **Method:** whether the strongest baseline is matched on data, tuning and real compute; whether an ablation isolates the stated mechanism; whether the gain is large against the reported variation across seeds or runs.
- **Empirical analysis:** whether the measurements separate the stated explanation from the most obvious alternative; how many settings the finding holds across.
- **Infrastructure:** the most serious quality risk, such as leakage, contamination or coverage bias; whether downstream value is demonstrated rather than asserted.

## Audit checks

Run these only in a full audit the user asks for.
Apply the checks for the paper's type, and for any secondary type that carries part of the claim.
They point at what can change the conclusion; skip an item that does not apply.

- **Theory:** how restrictive the assumptions are for the stated goal; the step that makes the proof work; tightness, such as a matching lower bound; whether the result explains a real learning phenomenon or only an artificial setting.
  Keep quantifiers and the constants or asymptotic conditions that matter, and separate proved statements from conjecture or intuition.
- **Method:** the gap to the strongest fair baseline, matched on data, training cutoff, tuning effort and real compute rather than a proxy count; an ablation that isolates the stated mechanism; sample sizes, seeds and uncertainty; whether gains hold beyond the evaluated benchmarks.
- **Empirical analysis:** whether the measurements separate the stated explanation from plausible alternatives; controls for confounds such as scale, data and hyperparameters; how many settings the finding holds across.
- **Infrastructure:** for data, label quality, leakage or contamination, and coverage; for systems, speed and memory against strong baselines at matched accuracy, across workloads and hardware; whether the resource separates methods or shows why they work or fail; evidence of downstream value.

Across types, also watch leakage, split construction, proxy mismatch, sensitivity and distribution shift, and say when evidence is synthetic, narrow, selected or too weak to separate the claimed mechanism.

## Rating guidance

Medium originality and significance describe a solid paper at a top ML venue, which scores 4; high needs clearly more.

- **Theory:** originality is high for a new lens or a proof technique others can reuse, medium for a sound new result in an established framework, and low for minor bound variants; significance is high when the result explains a real learning phenomenon, medium when it clarifies a stylized but informative setting, and low for elegant but conceptually thin results.
- **Method:** originality is high for a meaningful design change from the closest method with a stated mechanism for why it works, medium for a well-motivated adaptation or combination, and low for routine variants; significance is high when the method is useful beyond the evaluated benchmarks, and medium for a clear, reliable gain where it was evaluated.
- **Empirical analysis:** originality and significance are high when the finding materially deepens understanding or reveals a principle, medium for a careful, controlled finding that sharpens a known picture, and low when it restates known results.
- **Infrastructure:** significance is high for durable, broad downstream value, or when the resource reveals why methods work or fail, and medium for a useful resource in a defined niche.

A larger results table or engineering scale alone does not make significance high.
Unsupported mechanisms and overclaiming are soundness concerns; narrow validation lowers significance, and becomes a soundness concern only when the main claim reaches beyond it.
