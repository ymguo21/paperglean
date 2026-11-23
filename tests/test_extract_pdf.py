import httpx
import pytest

from fixtures.extract.make_pdf import make_pdf
from paperglean.config import PDFSettings
from paperglean.extract.pdf import markdown_parts, parse_pdf
from paperglean.extract.sections import ExtractionError, _extract_parts
from paperglean.models import ExtractionMethod
from paperglean.papers.download import download_pdf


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
    result = parse_pdf(make_pdf(), 7, title="A Synthetic Paper")

    assert result.paper_id == 7
    assert result.method == ExtractionMethod.PDF
    assert result.outline == ("1 Introduction", "2 Results", "3 Conclusion")
    assert result.intro == "This opening explains why we measure the signal."
    assert result.conclusion == "The signal can be measured reliably in this setup."
