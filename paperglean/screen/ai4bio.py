"""The `ai4bio` contribution profile of the built-in ML rubric (template `resources/screen.md`).

For papers whose main conclusion is about biological data or a biological question and has to be judged by evidence
from biology. Its contribution types are the deep read's, with the same names, so a paper keeps its type from Card to
deep read. Screening sees only the title, abstract, outline, introduction and conclusion, so each soundness line
fires on what that text claims or describes, never on what it leaves unmentioned.
"""

from paperglean.screen.rubrics import ContributionProfile, ContributionType

AI4BIO_PROFILE = ContributionProfile(
    id="ai4bio",
    choice=("the main conclusion is about biological data or a biological question and has to be judged by evidence "
            "from biology: a split by biological group, the field's own baselines or laboratory measurements. Choose "
            "`ml` when biological data only test a general method. For a borderline paper, ask which evidence would "
            "overturn its main claim: a stricter split by biological group, a field baseline or a laboratory "
            "measurement means `ai4bio`; a result in another domain or a general ML baseline means `ml`. A DNA "
            "language model whose claim is better genomic prediction is `ai4bio`, even with a general architecture; "
            "a general method shown once on cell data is not."),
    calibration=("Calibrate against papers in the field's top journals, such as Nature Methods, Nature Biotechnology, "
                 "Nature Genetics and Genome Biology: 3 = a typical paper there; 4 = clearly stronger than typical, "
                 "about the top quarter; 5 = among the best few percent; 1–2 = below what such journals publish. Rate "
                 "a paper from an ML venue against the same bar. Weigh the importance of the biological question and "
                 "the strength of the evidence at least as much as model novelty. Laboratory validation raises "
                 "`significance`; for any type but `Biological discovery`, its absence is not a soundness concern."),
    soundness=(
        ("a mechanism, cause or other biological discovery stated as the main claim, where the visible text names "
         "prediction, attribution, embeddings or in silico perturbation as what shows it."),
        ("generalization claimed beyond what the described test covers: to unseen perturbations, cell types, donors, "
         "chromosomes or individuals from a test the visible text describes as a random split of cells or sequences, "
         "or to variant effects or differences between individuals from accuracy across genes or regions of the "
         "reference genome."),
        ("a main result scored by a metric the visible text describes as unable to separate the claim: a "
         "perturbation-response metric on raw expression rather than on the change from control, or a metric or "
         "labels built from what the pretraining objective or its supervision optimizes."),
        ("a main claim that a pretrained model transfers, resting on evaluation data the visible text describes as "
         "drawn from the same atlas, collection or corpus as its pretraining data."),
        ("a claim that reaches beyond being better than models of the same kind, such as usefulness for a biological "
         "task, while every comparison the visible text names is a model of the same kind."),
    ),
    card=(
        ("Reader: an AI researcher moving into biology reads the card to understand the paper's core and decide "
         "whether to read the paper in depth; do not explain ML basics. Describe the data as an ML dataset in the "
         "opening sentence of `background`: what one sample is, what its features are and what a value means, said "
         "as what the number counts or measures in everyday words; a word such as count, read, signal, abundance or "
         "expression level is not by itself an explanation. Explain a biological term, and each technical factor "
         "the card names, such as a per-sample total or a batch, by what it means for the values, never by another "
         "field term or by its literal translation in the output language; the term may stay in English beside "
         "that explanation. Once a value or term is explained, keep using the same plain words for it in every "
         "part, rather than switching back to the field word."),
        ("In the `gist`, the first sentence names the one problem that this paper's main change acts on, with the "
         "data said in a few plain words inside it, explained as in `background`. The second sentence says, in ML "
         "terms, what this paper changes in the model, the data or the evaluation to act on that problem, stated "
         "in full rather than by the kind of model it is, and in a clause why the problem then stops."),
        ("`background`: open with one sentence that gives the biological question this paper works on, said "
         "concretely: what is given, with the data described in a clause of that same sentence, and what is wanted. "
         "From the second sentence on, the existing approach this paper sets itself against, or the two or three of "
         "them: how each works, in a clause, and where it gets stuck, in the same sentence. Name a source of noise only when the gap "
         "turns on it, inside the sentence that states the gap. Call an approach by the name the field uses when "
         "the visible text gives one, written as the field writes it and never translated. A reader who has never "
         "worked on this problem should finish this part knowing why it is not already solved."),
        ("`idea`: what this paper does instead, whether a method, a model, an evaluation design or a resource, set "
         "against that approach, and why that removes the sticking point; give the reason, not a list of steps. "
         "Then the single design choice it rests on, such as a modelling step, a split or a baseline, and stop "
         "there."),
        ("`result`: the main result with its key number when the visible text gives one, what it is compared against, including the simplest "
         "baseline when the visible text gives one (such as predicting no change from control, the mean of the "
         "training data or a linear model), and the data it was measured on; take it from the setting the paper's "
         "own claim leads with. Then what this changes: the biological question it makes answerable, the analysis "
         "practice it revises or what the resource makes possible."),
        ("`evidence`: two or three plain sentences. First, what the model or method was trained or fitted on, what "
         "it was tested on and how the test data differ from the training data, with the English name of the "
         "evidence level in parentheses after that description; for an evaluation or a resource, the data the "
         "methods were compared or run on. Then what it is compared against, such as simple baselines, models "
         "trained from scratch on the task data, the field's standard methods or models of the same kind. Last, "
         "whether laboratory validation checked its predictions, with the assay and the number of cases, or, when "
         "the visible text describes none, a clause saying the evidence is computational. Leave the key number to "
         "`result`."),
        ("Evidence levels: `benchmark split`, a random or standard split of established datasets; `held-out group`, "
         "a test on a biological group absent from training, such as unseen perturbations, cell types, donors, "
         "technologies, chromosomes, sequence families or individuals; `independent dataset`, data from another "
         "study, lab or technology, used in neither training nor pretraining; `retrospective assay`, predictions "
         "checked against existing laboratory measurements made to test such effects directly, such as reporter "
         "assays or targeted perturbation screens, outside the data the model was trained and tested on; "
         "`prospective assay`, new laboratory measurements made to test predictions fixed beforehand. The first "
         "three are computational evidence and the last two laboratory validation; a test split of the training "
         "data is computational evidence even though a laboratory measured it. The name in parentheses is the "
         "highest level the main result reaches."),
        ("Read `background`, `idea` and `result` by the contribution type. For a `Computational method`, the existing "
         "approach is the earlier method for this task, and the result is the gain at the evidence level its use "
         "needs. For a `Foundation model`, it is what models trained for one task cannot do; the idea is the "
         "pretraining data and objective and why they should transfer; the result is which tasks it transfers to, "
         "and whether without fine-tuning, by probing or after fine-tuning. For an `Evaluation study`, it is the "
         "claims under test and why earlier comparisons could not settle them; the idea is the data, splits, "
         "baselines and metrics, and why they can separate the methods; the result is the finding and what it "
         "changes in practice. For a `Resource`, it is what could not be analysed or compared; the idea is what the "
         "resource contains and how it was built and checked; the result is its coverage and the use shown with it. "
         "For a `Biological discovery`, it is the biological question and what was known; the idea is the "
         "prediction or analysis that produced the claim; the result is the claim about biology, said as a "
         "prediction unless laboratory validation supports it."),
    ),
    types=(
        ContributionType(
            "Computational method",
            ("new model or algorithm for a biological prediction or analysis task, whose main claim is performance on "
             "the task it was trained for, including on a held-out group or an independent dataset, even when its "
             "weights are released and later reused for other tasks."),
            (("`originality` and `significance` high when the method makes a biological question answerable and beats "
              "strong, matched baselines at the held-out group its use needs; medium for a reliable gain where it was "
              "evaluated."),
             "An architecture change that the visible text shows losing to or only matching simple baselines is low on both."),
        ),
        ContributionType(
            "Foundation model",
            ("model pretrained on large biological data whose main claim is that it transfers to tasks other than the "
             "one its training objective targets."),
            (("`significance` high when it beats simple baselines and models trained from scratch on the task data, "
              "across tasks, on data outside pretraining, with released weights; medium when its gains need "
              "fine-tuning or hold on a few tasks."),),
        ),
        ContributionType(
            "Evaluation study", "comparison or audit of existing methods, or a new way to evaluate them.",
            (("`significance` high when the conclusions change practice or overturn accepted claims, medium when they "
              "sharpen them; a larger comparison table is not enough."),),
        ),
        ContributionType(
            "Resource", "dataset, atlas, benchmark suite or software tool.",
            ("`significance` high for durable, broad downstream use; medium for a useful resource in a defined community.",),
        ),
        ContributionType(
            "Biological discovery",
            "claim about biology reached with ML, such as a regulatory element, gene interaction or cell state.",
            (("`significance` high for important new biology confirmed by laboratory validation; medium for a well-supported "
              "finding of narrower reach."),),
        ),
    ),
)
