"""The shared section parser: outline ids, kinds and line ranges, and reading sections under a cap."""

import json
from pathlib import Path

import pytest

from paperglean.cli import main
from paperglean.papers import sections
from paperglean.papers.listing import review_status

SCREENING = Path(__file__).parent / "fixtures" / "extract" / "screening"


def fixture(name: str) -> str:
    return (SCREENING / name).read_text(encoding="utf-8")


def rows(outline: sections.Outline) -> list[tuple[str, str, int]]:
    return [(section.id, section.kind, section.level) for section in outline.sections]


def test_pdf_outline_numbers_kinds_and_line_ranges():
    text = fixture("pdf-theory-appendix-after-references.md")
    outline = sections.outline(text, title="Learning Sparse Linear Maps with Shallow Attention")
    assert rows(outline) == [
        ("front", "front", 1), ("1", "main", 1), ("2", "main", 1), ("3", "main", 1), ("4", "main", 1),
        ("5", "main", 1), ("acknowledgments", "back", 1), ("references", "references", 1),
        ("A", "appendix", 1), ("B", "appendix", 1),
    ]
    lines = text.split("\n")
    for entry in outline.to_dict()["sections"][1:]:
        first, last = entry["lines"]
        assert lines[first - 1].startswith("## ")  # each section opens on its heading line
        assert entry["chars"] == len("\n".join(lines[first - 1:last])) + 1
        assert entry["offset"] == len("\n".join(lines[:first - 1])) + 1
    assert outline.by_id["A"].title == "PROOF OF THEOREM 1"
    assert outline.to_dict()["main_lines"] == [[1, outline.by_id["5"].end]]
    assert json.loads(outline.to_json()) == outline.to_dict()


def test_journal_outline_keeps_methods_after_references_in_the_main_text():
    outline = sections.outline(
        fixture("journal-unnumbered-methods-after-references.md"),
        title="Protein language models predict enzyme stability",
    )
    assert rows(outline) == [
        ("front", "front", 1), ("results", "main", 1), ("fine-tuning-on", "main", 2),
        ("errors-concentrate-on", "main", 2), ("discussion", "main", 1), ("references", "references", 1),
        ("methods", "main", 1), ("data-availability", "back", 1),
        ("competing-interests", "back", 1),
    ]
    main, methods = outline.main_ranges()
    assert main[1] == outline.by_id["references"].start and methods[0] == outline.by_id["methods"].start


def test_appendix_before_references_and_a_contents_list_keep_the_real_ids():
    outline = sections.outline(fixture("pdf-appendix-before-references.md"), title="A Note on Step Sizes")
    assert rows(outline) == [
        ("front", "front", 1), ("1", "main", 1), ("2", "main", 1), ("3", "main", 1), ("4", "main", 1),
        ("appendix-contents", "appendix", 1), ("A", "appendix", 1), ("B", "appendix", 1),
        ("references", "references", 1),
    ]
    assert outline.text.split("\n")[outline.by_id["A"].start] == "#### A PROOFS"


def test_roman_numbered_all_caps_headings_are_sections_and_repeated_letters_get_suffixes():
    outline = sections.outline(fixture("ieee-roman-no-references.md"))
    assert [section.id for section in outline.sections] == ["front", "I", "A", "II", "A-2", "B", "III", "IV"]
    assert outline.by_id["I"].title == "Introduction" and outline.by_id["front"].own_end == outline.by_id["I"].start
    assert {section.kind for section in outline.sections} == {"front", "main"}


def headings(markdown: str) -> list[str]:
    return [part.text for part in sections.parse(markdown) if part.level > 0]


def test_running_author_lines_are_still_dropped():
    ieee = "## I. INTRODUCTION\n\nText.\n\nI. NEWTON\n\nMore.\n\n## II. METHOD\n\nText.\n\nI. NEWTON\n\nEnd."
    assert headings(ieee) == ["I. Introduction", "II. METHOD"]  # the repeated running header stays out
    unnumbered = "## Introduction\n\nText.\n\n## V. SMITH\n\nJ. SMITH\n\nMore.\n\nJ. SMITH"
    assert headings(unnumbered) == ["Introduction"]  # no I./II. sequence, so author lines stay running headers
    alone = "## I. INTRODUCTION\n\nText.\n\n## 2 Method\n\nText."
    assert headings(alone) == ["2 Method"]  # a lone "I." is not a numbered sequence


def test_a_heading_after_the_reference_list_never_joins_the_section_before_it():
    text = (
        "## 1 Introduction\n\nIntro.\n\n## 2 Conclusion\n\nDone.\n\n## References\n\n- A reference.\n\n"
        "### Proof details for the main theorem\n\nThe proof.\n"
    )
    outline = sections.outline(text)
    proof = outline.sections[-1]
    assert (proof.id, proof.kind, proof.parent) == ("proof-details-for", "appendix", None)
    assert outline.by_id["2"].end == outline.by_id["references"].start
    assert sections.resolve(outline, ["2"]) == ["2#1"]


PAPER = (
    "# Title\n\n###### Abstract\n\nAbstract text.\n\n## 1 Introduction\n\nIntro.\n\n## 2 Method\n\n"
    + "".join(f"Paragraph {index}. " + "x" * 2_000 + "\n\n" for index in range(15))
    + "### 2.1 Detail\n\nDetail.\n\n## 3 Conclusion\n\nEnd.\n\n## Acknowledgements\n\nThanks.\n\n"
    "## References\n\n- Ref.\n\n## Appendix A Proofs\n\nProof.\n"
)


def test_long_sections_split_into_stable_parts():
    outline = sections.outline(PAPER, title="Title")
    method = outline.by_id["2"]
    assert outline.units(method) == ["2#1", "2#2"]
    first, second = (outline.unit_span(unit) for unit in outline.units(method))
    assert first[1] == second[0] and first[1] - first[0] <= sections.PART_CHARS
    assert outline.text[first[1]:].startswith("Paragraph ")  # cut between paragraphs
    selection = sections.read(outline, ["2#2"], 40_000)
    assert selection.sections == ["2#2"] and selection.text.startswith("[2 continued, part 2 of 2]\n\nParagraph")
    assert sections.read(outline, ["2"], 40_000).sections == ["2"]


def test_resolve_presets_ranges_and_the_reference_list():
    outline = sections.outline(PAPER, title="Title")
    assert sections.resolve(outline, ["main"]) == ["front#1", "1#1", "2#1", "2#2", "2.1#1", "3#1"]
    assert "references#1" not in sections.resolve(outline, ["1..A"])
    assert sections.resolve(outline, ["references"]) == ["references#1"]
    assert sections.resolve(outline, ["A", "1"]) == ["1#1", "A#1"]
    with pytest.raises(ValueError, match="No section 'Z'"):
        sections.resolve(outline, ["Z"])


def test_budget_cuts_at_section_boundaries_and_names_the_rest():
    outline = sections.outline(PAPER, title="Title")
    partial = sections.read(outline, ["main"], 25_000)
    assert partial.sections == ["front", "1", "2#1"] and partial.next_sections == ["2#2", "2.1", "3"]
    assert partial.chars <= 25_000
    rest = sections.read(outline, partial.next_sections, 40_000)
    assert rest.next_sections == [] and rest.text.endswith("End.\n\n")


def test_first_look_reads_front_matter_and_introduction_and_names_the_rest():
    outline = sections.outline(PAPER, title="Title")
    first = sections.read(outline, None, 40_000)
    assert first.sections == ["front", "1"] and first.next_sections == ["2", "3"]
    assert sections.read(outline, ["main"], 25_000).sections == ["front", "1", "2#1"]
    no_intro = sections.outline("## Abstract\n\nShort.\n\nUnheaded body.\n\n## Results\n\nResults.\n")
    assert [section.id for section in no_intro.sections] == ["front", "results"]
    assert sections.first_units(no_intro) == ["front#1"]
    no_front = sections.outline("## 2 Results\n\nResults.\n\n## 3 Discussion\n\nMore.\n")
    assert sections.first_units(no_front) == ["2#1"]
    only_appendix = sections.outline("## Appendix A Proofs\n\nProof.\n")
    assert sections.read(only_appendix, None, 40_000).sections == ["A"]
    assert sections.read(sections.outline(""), None, 40_000).text == ""


@pytest.mark.parametrize(("data", "status"), [
    ({"decision": "ICLR 2026 Poster"}, "accepted"),
    ({"decision": "Submitted to ICLR 2026"}, "submitted (under review, or not accepted)"),
    ({"decision": "ICLR 2025 Conference Withdrawn Submission"}, "withdrawn"),
    ({"decision": "Rejected"}, "rejected"),
    ({"venue": "Nature Machine Intelligence"}, "published"),
    ({"venue": "arXiv.org"}, "preprint (no venue or decision found)"),
    ({}, "preprint (no venue or decision found)"),
])
def test_review_status(data, status):
    assert review_status(data) == status


def test_cli_prints_chosen_sections_from_an_existing_copy(capsys, tmp_path):
    (tmp_path / "paper.md").write_text(PAPER, encoding="utf-8")
    (tmp_path / "meta.json").write_text(json.dumps({"title": "Title"}), encoding="utf-8")
    assert main(["paper", "fetch", "arxiv:2212.07677", "--route", "ml", "--out", str(tmp_path), "--sections", "3", "A"]) == 0
    output = capsys.readouterr().out
    assert output.startswith(f"{tmp_path.resolve()}\nSections: 3 A\n\n## 3 Conclusion\n\nEnd.\n\n[…]\n\n## Appendix A")
    assert "Next sections" not in output

    assert main(["paper", "fetch", "x", "--route", "ml", "--out", str(tmp_path), "--sections", "main", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["sections"] == ["front", "1", "2#1"] and data["next_sections"] == ["2#2", "2.1", "3"]
    assert len(data["text"]) <= 25_000
