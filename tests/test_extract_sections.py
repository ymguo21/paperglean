import gzip
from pathlib import Path

import pytest

from paperglean.extract.sections import ExtractionError, parse_html
from paperglean.models import ExtractionMethod


FIXTURES = Path(__file__).parent / "fixtures" / "extract"


@pytest.mark.parametrize(
    ("identifier", "count", "intro_length", "conclusion_length"),
    [
        ("2411.15771", 79, 2714, 5486),
        ("2412.02866", 5, 2901, 2366),
    ],
)
def test_real_arxiv_html(identifier, count, intro_length, conclusion_length):
    document = gzip.decompress((FIXTURES / f"{identifier}.html.gz").read_bytes())
    result = parse_html(document, 11, ExtractionMethod.HTML)

    assert result.paper_id == 11
    assert result.outline[0] == "1 Introduction"
    assert result.outline[-1] == "References"
    assert len(result.outline) == count
    assert len(result.intro) == intro_length
    assert len(result.conclusion) == conclusion_length


def test_real_arxiv_html_without_introduction_heading():
    document = gzip.decompress((FIXTURES / "2404.02965.html.gz").read_bytes())
    result = parse_html(document, 11, ExtractionMethod.HTML)

    assert not any("Introduction" in title for title in result.outline)
    assert result.outline[0] == "References"
    assert result.intro.startswith("Introduction.—")
    assert len(result.intro) > 20_000
    assert not result.has_conclusion


def test_unheaded_introduction_excludes_metadata_and_never_truncates():
    preamble = "First paragraph. " * 30_000 + "Last sentence of unheaded introduction."
    document = f"""
    <article>
      <h1 class="ltx_title_document">Title</h1>
      <div class="ltx_authors">Author names</div>
      <div class="ltx_abstract"><p>Source abstract</p></div>
      <nav><h2>Contents</h2></nav>
      <p>{preamble}</p>
      <h2>1 Results</h2><p>Results text.</p>
      <h2>2 Discussion</h2><p>Earlier discussion.</p>
      <h2>3 Conclusion, Limitations and Future Work</h2><p>Final paragraph.</p>
      <h3>3.1 Future work</h3><p>Concluding subsection.</p>
      <h2>Appendix A</h2><p>Appendix text.</p>
    </article>
    """.encode()
    result = parse_html(document, 11, ExtractionMethod.HTML)

    assert result.intro == preamble
    assert result.conclusion == "Final paragraph.\n\n3.1 Future work\n\nConcluding subsection."
    assert result.outline == (
        "1 Results", "2 Discussion", "3 Conclusion, Limitations and Future Work",
        "3.1 Future work", "Appendix A",
    )
    assert result.has_conclusion


def test_empty_intro_rejects_abstract_only_html():
    document = b"""
    <article><div class="ltx_abstract">A detailed abstract.</div>
    <h2>Results</h2><p>Results text.</p></article>
    """
    with pytest.raises(ExtractionError, match="No introduction"):
        parse_html(document, 11, ExtractionMethod.HTML)
