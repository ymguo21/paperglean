import gzip
from pathlib import Path

import httpx
import pytest

from fixtures.extract.make_pdf import make_pdf
from paperglean.config import PDFSettings
from paperglean.extract.markdown import markdown_parts, markdown_sections
from paperglean.extract.sections import ExtractionError, _extract_parts
from paperglean.models import ExtractionMethod
from paperglean.papers.download import download_pdf
from paperglean.papers.html import html_markdown
from paperglean.papers.pdf import page_markdown, pdf_parser


FIXTURES = Path(__file__).parent / "fixtures" / "extract"


def html_sections(document: bytes, **metadata):
    return markdown_sections(html_markdown(document), 11, ExtractionMethod.HTML, **metadata)


@pytest.mark.parametrize(
    ("identifier", "title", "count", "intro_length", "conclusion_length"),
    [
        ("2411.15771", "A semi-supervised framework for diverse multiple hypothesis testing scenarios",
         78, 2732, 5504),
        ("2412.02866", "A note on the no-$(d+2)$-on-a-sphere problem", 4, 2983, 2488),
    ],
)
def test_real_arxiv_html(identifier, title, count, intro_length, conclusion_length):
    document = gzip.decompress((FIXTURES / f"{identifier}.html.gz").read_bytes())
    result = html_sections(document, title=title)

    assert result.paper_id == 11
    assert result.outline[0] == "1 Introduction"
    assert len(result.outline) == count
    assert len(result.intro) == intro_length
    assert len(result.conclusion) == conclusion_length
    assert "$" in result.intro


def test_real_arxiv_html_with_run_in_introduction():
    document = gzip.decompress((FIXTURES / "2404.02965.html.gz").read_bytes())
    result = html_sections(
        document, title="Quantum thermodynamics of nonequilibrium processes in lattice gauge theories",
    )

    assert result.outline == ("Introduction",)
    assert result.intro.startswith("An overarching goal in nuclear and high-energy physics")
    assert len(result.intro) > 20_000
    assert not result.has_conclusion


def test_html_unheaded_introduction_excludes_front_matter_and_never_truncates():
    preamble = "First paragraph. " * 30_000 + "Last sentence of unheaded introduction."
    document = f"""
    <article>
      <h1 class="ltx_title_document">Title</h1>
      <div class="ltx_authors">Author names</div>
      <div class="ltx_abstract"><h6 class="ltx_title_abstract">Abstract</h6><p>Source abstract</p></div>
      <nav><h2>Contents</h2></nav>
      <p>{preamble}</p>
      <h2>1 Results</h2><p>Results text.</p>
      <h2>2 Discussion</h2><p>Earlier discussion.</p>
      <h2>3 Conclusion, Limitations and Future Work</h2><p>Final paragraph.</p>
      <h3>3.1 Future work</h3><p>Concluding subsection.</p>
      <h2>Appendix A</h2><p>Supporting details.</p>
    </article>
    """.encode()
    result = html_sections(document, title="Title", abstract="Source abstract")

    assert result.intro == preamble.strip()
    assert result.conclusion == "Final paragraph.\n\n3.1 Future work\n\nConcluding subsection."
    assert result.outline == (
        "Introduction", "1 Results", "2 Discussion", "3 Conclusion, Limitations and Future Work",
        "3.1 Future work", "Appendix A",
    )


def test_html_abstract_only_has_no_introduction():
    document = b"""
    <article><div class="ltx_abstract"><h6 class="ltx_title_abstract">Abstract</h6>
    <p>A detailed abstract.</p></div><h2>Results</h2><p>Results text.</p></article>
    """
    with pytest.raises(ExtractionError, match="No introduction"):
        html_sections(document)


def test_markdown_numbered_and_run_in_headings():
    markdown = """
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
"""
    result = _extract_parts(
        7, ExtractionMethod.PDF, markdown_parts(markdown, title="A Synthetic Paper")
    )
    assert result.outline == ("1. Introduction", "1.1 Background", "2 Results", "3 Conclusion", "Appendix A")
    assert result.intro == (
        "The opening starts on the heading line.\n\nThe opening continues.\n\n"
        "1.1 Background\n\nA subsection of the introduction."
    )
    assert result.conclusion == "The finding stays with its heading."


def test_markdown_first_body_paragraph_and_optional_conclusion():
    markdown = "The body starts with prose.\n\n## 1 Results\n\nSome results.\n\n## References\n\n[1] Citation."
    result = _extract_parts(7, ExtractionMethod.PDF, markdown_parts(markdown))
    assert result.intro == "The body starts with prose."
    assert result.outline == ("1 Results",)
    assert result.conclusion is None


def test_markdown_skips_abstract_before_unheaded_body():
    markdown = (
        "## Abstract\n\nThis text is the abstract.\n\nThe unheaded body begins here.\n\n"
        "## Results\n\nSome results."
    )
    result = _extract_parts(7, ExtractionMethod.PDF, markdown_parts(markdown))
    assert result.intro == "The unheaded body begins here."
    assert result.outline == ("Introduction", "Results")


@pytest.mark.parametrize("markdown", [
    "## Abstract\n\nA detailed abstract.\n\nMore abstract text.",
    "**Abstract.** A detailed abstract.",
])
def test_markdown_rejects_abstract_only(markdown):
    with pytest.raises(ExtractionError, match="No introduction"):
        _extract_parts(7, ExtractionMethod.PDF, markdown_parts(markdown))


def test_markdown_running_header_does_not_end_section():
    markdown = (
        "## 1 Introduction\n\nThe introduction begins.\n\n## PAPER 2\n\n"
        "The introduction continues.\n\n## 2 Results\n\nSome results.\n\n## PAPER 3"
    )
    result = _extract_parts(7, ExtractionMethod.PDF, markdown_parts(markdown))
    assert result.intro == "The introduction begins.\n\nThe introduction continues."
    assert result.outline == ("1 Introduction", "2 Results")


@pytest.mark.parametrize(
    ("headers", "body", "error"),
    [
        ({"Content-Type": "text/html"}, b"%PDF", "content type"),
        ({"Content-Type": "application/pdf"}, b"<html>", "PDF signature"),
        ({"Content-Length": "17"}, b"%PDF", "exceeds 16 bytes"),
        ({"Content-Length": "12"}, b"%PDF" + b"x" * 16, "exceeds 16 bytes"),
    ],
)
def test_download_rejects_non_pdf_or_oversize_response(headers, body, error):
    def respond(request):
        assert request.extensions["timeout"]["read"] == 3
        return httpx.Response(200, headers=headers, content=body)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(ExtractionError, match=error):
            download_pdf(client, "https://example.test/paper.pdf", PDFSettings(timeout_seconds=3, max_bytes=16))


def test_liteparse_extracts_sections_from_synthetic_pdf():
    pages = pdf_parser().parse(make_pdf()).pages
    result = markdown_sections(page_markdown(pages), 7, ExtractionMethod.PDF, title="A Synthetic Paper")

    assert result.paper_id == 7
    assert result.method == ExtractionMethod.PDF
    assert result.outline == ("1 Introduction", "2 Results", "3 Conclusion")
    assert result.intro == "This opening explains why we measure the signal."
    assert result.conclusion == "The signal can be measured reliably in this setup."
