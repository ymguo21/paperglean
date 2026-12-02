# Idea Card

This file owns the idea card that Paper Idea Advisor emits and Paper Archiver files verbatim: its fields, versions and format.
The idea review standard owns the verdicts, obstacle types and review decisions the card uses.

## Fields

Emit the fields in this order with these exact English labels, and write their content in the resolved output language.
Keep each field concise; when a field is not yet established, say so with the reason instead of omitting it.

| Field | Content |
| --- | --- |
| `Title` | Short working title |
| `Version` | `v1`, `v2` and so on |
| `Route` | `ml_method`, `ml_theory` or `ai4science` |
| `Venue` | Target lens, and whether the user chose it or it is the profile default |
| `Claim` | One falsifiable sentence: in a setting, a named mechanism or assumption change moves a target quantity, for a stated reason |
| `Bottleneck` | The problem and bottleneck addressed, with its opportunity type |
| `Mechanism` | The lever and the key insight that explains why it should work |
| `Formalization` | Target quantity, assumptions, estimand, objective or theorem statement |
| `Weak version → Repair` | The weak version and how the repair changes research value |
| `Closest work` | Nearest work per facet, the difference that matters, and search coverage |
| `Contribution` | Expected contribution and why it beats the strongest simple alternative |
| `Validation or proof plan` | Data, baselines, metrics and splits, or proof route and key lemma |
| `De-risk checks` | Ordered checks, each with its prediction and probability |
| `Kill criterion` | The observable result that stops or downgrades the idea |
| `Risks and gaps` | Main risks and evidence gaps, each labelled with its obstacle type |
| `Review` | Independent, direct or not performed; `pass`, `repair` or `fail`; the reviewed version |
| `Verdict` | One verdict and its reason |
| `User decision` | The user's own decision when stated, kept separate from the verdict |
| `Next decision` | The next concrete decision |
| `Changes` | What changed since the previous version and why |

## Versions and format

Start at `v1`; increase the version only after new evidence or a substantive repair, and do not repeat an unchanged card.
Mark claims as sourced, inferred or conjectured where the distinction matters.
Use `\(...\)` for inline math and `\[...\]` for display math.
