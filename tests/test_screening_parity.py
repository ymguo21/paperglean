"""Screening reads the same sections after its heading rules moved to the shared parser.

`fixtures/extract/screening_parity.json` was recorded from the screening extractor as it was before
`paperglean/papers/sections.py` existed (commit 78c4c6e). Every case must still produce exactly that
outline, introduction and conclusion, or the same error, because they are what the screening LLM reads.
Re-record it only for an intended change to screening's input:

    uv run python tests/test_screening_parity.py --record
"""

import gzip
import json
import sys
from pathlib import Path

import pytest

from fixtures.extract.make_pdf import make_pdf
from paperglean.extract.markdown import markdown_sections
from paperglean.models import ExtractionMethod
from paperglean.papers.download import ExtractionError
from paperglean.papers.html import html_markdown
from paperglean.papers.pdf import page_markdown, pdf_parser

FIXTURES = Path(__file__).parent / "fixtures" / "extract"
GOLDEN = FIXTURES / "screening_parity.json"
JOURNAL_ABSTRACT = (
    "Enzymes used in industry must stay folded at high temperatures. Here we show that a protein language "
    "model fine-tuned on a small set of measurements predicts melting temperatures across families it has "
    "not seen, and that its errors concentrate on proteins with long disordered regions."
)
INLINE = {
    "inline-numbered-and-run-in": """
# A Synthetic Paper

1. **Introduction.** The opening starts on the heading line.

| Label | Value |
| ----- | ----- |
| Noise | 42 |

Figure 2. An unrelated caption.

The opening continues.

### 1.1 Background

A subsection of the introduction.

## 2 Results

Some results.

**3 Conclusion:** The finding stays with its heading.

## References

[1] A citation that must be discarded.

## Appendix A

Some supporting details.
""",
    "inline-first-body-paragraph": (
        "The body starts with prose.\n\n## 1 Results\n\nSome results.\n\n## References\n\n[1] Citation."
    ),
    "inline-abstract-then-unheaded-body": (
        "## Abstract\n\nThis text is the abstract.\n\nThe unheaded body begins here.\n\n## Results\n\nSome results."
    ),
    "inline-abstract-only": "## Abstract\n\nA detailed abstract.\n\nMore abstract text.",
    "inline-run-in-abstract-only": "**Abstract.** A detailed abstract.",
    "inline-running-header": (
        "## 1 Introduction\n\nThe introduction begins.\n\n## PAPER 2\n\n"
        "The introduction continues.\n\n## 2 Results\n\nSome results.\n\n## PAPER 3"
    ),
    "inline-no-headings": "Just one paragraph of text without any heading at all.",
    "inline-empty": "",
}
# name -> (markdown loader, title, abstract, whether the body may open without an Introduction heading)
CASES = {
    "html-2411.15771": (
        "2411.15771.html.gz", "A semi-supervised framework for diverse multiple hypothesis testing scenarios", "", None,
    ),
    "html-2412.02866": ("2412.02866.html.gz", "A note on the no-$(d+2)$-on-a-sphere problem", "", False),
    "html-2404.02965-run-in-intro": (
        "2404.02965.html.gz", "Quantum thermodynamics of nonequilibrium processes in lattice gauge theories", "", None,
    ),
    "pdf-synthetic-liteparse": ("make_pdf", "A Synthetic Paper", "", False),
    "pdf-theory-appendix-after-references": (
        "screening/pdf-theory-appendix-after-references.md",
        "Learning Sparse Linear Maps with Shallow Attention: Critical Points and Limits", "", None,
    ),
    "pdf-appendix-before-references": (
        "screening/pdf-appendix-before-references.md", "A Note on Step Sizes for Noisy Quadratics", "", None,
    ),
    "journal-methods-after-references": (
        "screening/journal-unnumbered-methods-after-references.md",
        "Protein language models predict enzyme stability", JOURNAL_ABSTRACT, None,
    ),
    "journal-without-abstract-nature-venue": (
        "screening/journal-unnumbered-methods-after-references.md",
        "Protein language models predict enzyme stability", "", True,
    ),
    "journal-without-metadata": ("screening/journal-unnumbered-methods-after-references.md", "", "", False),
    "ieee-roman-no-references": (
        "screening/ieee-roman-no-references.md", "Robust Control of Quadrotors in Gusty Wind", "", None,
    ),
    "run-in-bold-headings": ("screening/run-in-bold-headings.md", "A Short Workshop Paper on Sampling", "", False),
    **{name: (f"inline:{name}", "A Synthetic Paper" if "run-in" in name else "", "", False) for name in INLINE},
}


def load(source: str) -> str:
    if source == "make_pdf":
        return page_markdown(pdf_parser().parse(make_pdf()).pages)
    if source.startswith("inline:"):
        return INLINE[source.removeprefix("inline:")]
    path = FIXTURES / source
    if path.suffix == ".gz":
        return html_markdown(gzip.decompress(path.read_bytes()))
    return path.read_text(encoding="utf-8")


def screening(name: str) -> dict:
    source, title, abstract, untitled_intro = CASES[name]
    try:
        result = markdown_sections(
            load(source), 1, ExtractionMethod.PDF, title=title, abstract=abstract, untitled_intro=untitled_intro,
        )
    except ExtractionError as exc:
        return {"error": str(exc)}
    return {"outline": list(result.outline), "intro": result.intro, "conclusion": result.conclusion}


@pytest.mark.parametrize("name", sorted(CASES))
def test_screening_input_matches_the_recorded_extractor(name):
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert screening(name) == expected[name]


def test_every_recorded_case_still_runs():
    assert set(json.loads(GOLDEN.read_text(encoding="utf-8"))) == set(CASES)


if __name__ == "__main__" and sys.argv[1:] == ["--record"]:
    GOLDEN.write_text(
        json.dumps({name: screening(name) for name in sorted(CASES)}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
