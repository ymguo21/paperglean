"""The `ml` contribution profile of the built-in ML rubric (template `resources/screen.md`).

Its card rules are the wording settled through blind tests, moved here from the template, with the `evidence` part
added.
"""

from paperglean.screen.rubrics import ContributionProfile, ContributionType

ML_PROFILE = ContributionProfile(
    id="ml",
    choice="general method, theorem, empirical finding, or reusable ML artifact.",
    calibration=("Calibrate against papers accepted at top ML venues: 3 = a typical accepted paper; 4 = clearly "
                 "stronger than typical, about the top quarter of accepted papers; 5 = among the best few percent; "
                 "1–2 = below what such venues accept."),
    card=(
        ("Reader: an AI researcher outside this subfield reads the card to understand the paper's core and decide "
         "whether to read the paper in depth. The `gist` says what this paper does in AI-research terms."),
        ("`background`: open with what this paper works on, said concretely: what is given and what is wanted. Then "
         "the existing approach this paper sets itself against, or the two or three of them: how each works, in a "
         "clause, and where it gets stuck. Call an approach by the name the field uses when the visible text gives "
         "one, written as the field writes it and never translated. A reader who has never worked on this problem "
         "should finish this part knowing why it is not already solved."),
        ("`idea`: what this paper does instead, set against that approach, and why that removes the sticking point; "
         "give the reason, not a list of steps. Then the single operation or observation it rests on, and stop "
         "there: leave further training stages, sampling-time additions and optional variants to the paper."),
        ("`result`: the main result, theorem or artifact and the setting it holds in; say a theorem in words. Give "
         "one key number or condition, with what it is compared against, when the visible text has one; take it "
         "from the setting the paper's own claim leads with. Then what this changes: the phenomenon it explains, the "
         "thing it makes possible or the judgment it revises. Do not spend a sentence saying that performance "
         "improves or that experiments confirm the claim."),
        ("`evidence`: one or two sentences on what the main result rests on: for a theorem, the assumptions it "
         "needs, said in words; for experiments, what they cover, such as the tasks, datasets and model scales, and "
         "the kind of method they are compared against. Leave the key number to `result`."),
        ("Read `background`, `idea` and `result` by the contribution type. For a `Method`, the existing approach is "
         "the earlier method and the result is the gain. For `Theory`, it is the existing analysis and why that "
         "cannot prove or explain this; the idea is the observation that makes it tractable, and the result is what "
         "the theorem states. For an `Empirical analysis`, it is what was assumed and why existing measurements "
         "could not tell; the idea is the measurement that can, and the result is the finding. For "
         "`Infrastructure`, it is what could not be evaluated or built; the idea is how the resource makes that "
         "possible, and the result is what it reveals."),
    ),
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
