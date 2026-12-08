"""The `ml` contribution profile of the built-in ML rubric (template `resources/screen.md`)."""

from paperglean.screen.rubrics import ContributionProfile, ContributionType

ML_PROFILE = ContributionProfile(
    id="ml",
    choice="general method, theorem, empirical finding, or reusable ML artifact.",
    calibration=("Calibrate against papers accepted at top ML venues: 3 = a typical accepted paper; 4 = clearly "
                 "stronger than typical, about the top quarter of accepted papers; 5 = among the best few percent; "
                 "1–2 = below what such venues accept."),
    types=(
        ContributionType("Theory", "formal result, bound, impossibility claim, or proof technique.", (
            ("`originality` high: new lens, proof technique, or substantive learning result; minor bound variants "
             "are low."),
            ("`significance` high: helps explain real learning phenomena; elegant but artificial or conceptually "
             "thin results are low."),
        )),
        ContributionType("Method", "model, algorithm, objective, or training/inference procedure.", (
            ("`originality` high: meaningful design change from closest method with a stated mechanism for why it "
             "works; routine variants are at most medium."),
            "`significance` high: useful beyond the evaluated benchmarks.",
        )),
        ContributionType("Empirical analysis", "systematic measurement or explanatory finding.", (
            ("`originality` and `significance` high only if the finding materially deepens understanding or reveals "
             "a principle."),
        )),
        ContributionType("Infrastructure", "dataset, benchmark, system, or evaluation resource.", (
            ("`significance` high only with durable, broad downstream value, or if it reveals why methods work or "
             "fail."),
        )),
    ),
)
