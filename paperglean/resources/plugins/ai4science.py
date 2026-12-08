"""AI4Science contribution profile for the built-in ML rubric.

With this profile enabled, the model may screen a paper as `ai4science` when the scientific object and its
evidence chain are central, and scores it against journal-level scientific value instead of ML-venue novelty.
Its contribution types and soundness check are the ones core used before AI4Science became a plugin; its
calibration line was re-anchored together with the `ml` profile's, so a copy made before that rates on the
older, more generous scale: copy this file again to keep the two profiles comparable.

Enable it:

1. Copy this file to `user/shared/plugins/ai4science.py` (or `$PAPERGLEAN_HOME/shared/plugins/`).
2. Select it in `user/<user_id>/settings.yaml`:

       screening:
         profiles: [ai4science]

3. Run `paperglean check`: the Rubric line lists `ai4science`.

It changes only papers screened from then on; see docs/rubrics.md.
"""

from paperglean.plugin import ContributionProfile, ContributionType, register_profile

register_profile(ContributionProfile(
    id="ai4science",
    rubric="ml",
    choice="the scientific object and its evidence chain are central.",
    calibration="Calibrate against papers in the field's top journals: 3 = a typical paper there; 4 = clearly "
                "stronger than typical, about the top quarter; 5 = among the best few percent; 1–2 = below what such "
                "journals publish. Weigh scientific question importance and scientific value at least as much as "
                "model novelty.",
    soundness=(
        ("discovery, mechanism, or causality claimed from prediction, attribution, or correlation alone, or "
         "scientific generalization claimed from random splits or in-silico tests alone."),
    ),
    types=(
        ContributionType(
            "Computational method",
            "reusable way to model, predict, generate, simulate, optimize, or interpret scientific systems.",
            (("`originality` and `significance` high when a meaningful scientific target meets a principled ML "
             "contribution."),
             "Architecture changes without stronger scientific value are at most medium on both."),
        ),
        ContributionType(
            "Scientific discovery", "relationship, mechanism, law, or explanation.",
            ("`significance` high for an important new scientific insight.",
             ("Discovery claimed from prediction, attribution, correlation, or embeddings alone is a hypothesis "
              "(soundness concern).")),
        ),
        ContributionType(
            "Scientific resource", "dataset, atlas, model, database, tool, simulator, or benchmark.",
            ("`significance` high only with durable, broad downstream scientific use.",),
        ),
        ContributionType(
            "Evaluation study", "systematic comparison, audit, measurement, or robustness finding.",
            (("`significance` high only if conclusions change interpretation or practice; larger comparison tables "
             "are not enough."),),
        ),
    ),
))
