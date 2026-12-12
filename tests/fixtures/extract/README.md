# Extraction fixtures

The gzip files contain the original upstream responses.

- [arXiv:2404.02965v2](https://arxiv.org/html/2404.02965v2), *Quantum thermodynamics of nonequilibrium processes in lattice gauge theories*, by Zohreh Davoudi and colleagues. The introduction begins inline in the body. CC BY 4.0.
- [arXiv:2411.15771v4](https://arxiv.org/html/2411.15771v4), *A semi-supervised framework for diverse multiple hypothesis testing scenarios*, by Jack Freestone, William Stafford Noble, and Uri Keich. CC BY 4.0.
- [arXiv:2412.02866v1](https://arxiv.org/html/2412.02866v1), *A note on the no-$(d+2)$-on-a-sphere problem*, by Andrew Suk and Ethan Patrick White. CC BY 4.0.
The arXiv pages use the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/).

[`make_pdf.py`](make_pdf.py) generates the synthetic PDF in memory for the
LiteParse test. The fixture and generator use the repository's MIT license.

[`journals/`](journals/) holds short synthetic Markdown shaped like the PDFs of the `ai4bio` journals: a BMC
article with a structured abstract and a Background section, a Nature Brief Communication without section
headings, and a Nature article whose abstract the PDF splits. [`../jats/`](../jats/) holds a synthetic Nature-style
JATS article and PMC's full-text availability notice. These files use the repository's MIT license.

[`screening/`](screening/) holds short synthetic Markdown papers shaped like PaperGlean's PDF and
journal conversions (numbered and unnumbered headings, appendix before or after the references, no
references, run-in headings). [`screening_parity.json`](screening_parity.json) records what the
screening extractor read from every case in `tests/test_screening_parity.py` before the shared section
parser existed; that test keeps screening's LLM input unchanged. These files use the repository's MIT
license.
