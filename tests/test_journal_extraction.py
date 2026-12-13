"""Screening extraction for journal layouts on the ai4bio route (synthetic Markdown shaped like their PDFs)."""

from pathlib import Path

from paperglean.extract.markdown import markdown_sections
from paperglean.models import ExtractionMethod

JOURNALS = Path(__file__).parent / "fixtures" / "extract" / "journals"


def extract(name: str, *, title: str, abstract: str = "", untitled_intro: bool = True):
    text = (JOURNALS / name).read_text(encoding="utf-8")
    return markdown_sections(text, 1, ExtractionMethod.PDF, title=title, abstract=abstract,
                             untitled_intro=untitled_intro)


def test_a_bmc_background_section_is_the_introduction_after_a_structured_abstract():
    result = extract("bmc-structured-abstract.md", title="A synthetic organoid atlas resolves off-target cell types")
    assert result.intro.startswith("Kidney organoids model the developing kidney")
    assert "Open Access" not in result.intro and "Correspondence" not in result.intro
    assert result.conclusion == "Early patterning in vitro is stochastic."
    assert result.outline[:3] == ("Background", "Results", "Off-target cells follow the axes")


def test_a_brief_communication_without_headings_reads_its_body_as_the_introduction():
    result = extract("nature-brief-communication.md", title="A synthetic trap for single molecules",
                     abstract="Single molecules move too fast to weigh for long. Here we trap them on a patterned "
                              "bilayer so that each can be measured for minutes, and we follow binding events one at "
                              "a time.")
    assert result.intro.startswith("Technologies that study single molecules")
    assert "Department of Examples" not in result.intro and "Time (min)" not in result.intro
    assert "two millisecond resolution" in result.intro
    assert result.conclusion is None


def test_a_split_abstract_is_skipped_and_the_first_heading_ends_the_introduction():
    abstract = ("Scientific discovery poses the same expensive question: which candidate to test next under time and "
                "resource constraints. Bayesian optimization provides principled answers but depends on domain "
                "expertise that rarely transfers. We fine-tune a language model so that its embeddings carry "
                "calibrated uncertainty, and it ranks first on average across twenty tasks.")
    result = extract("nature-split-abstract.md", title="Large language models as calibrated optimizers for "
                     "experimental discovery", abstract=abstract)
    assert result.intro.startswith("Artificial intelligence can now propose millions")
    assert "Bayesian optimization provides" not in result.intro and "60%" not in result.intro
    assert result.intro.endswith("which is the gap this work addresses.")
    assert result.conclusion.startswith("Calibrated uncertainty")
