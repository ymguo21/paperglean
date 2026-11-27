"""Normalize paper titles for matching across sources."""

import re
import unicodedata

_MATH = re.compile(r"(?<!\\)(?:\$\$.*?(?<!\\)\$\$|\$(?!\$).*?(?<!\\)\$)", re.DOTALL)
_LATEX = re.compile(r"\\(?:[A-Za-z]+\*?|[^A-Za-z])")


def normalize_title(title: str) -> str:
    """Apply NFKC, strip LaTeX commands and math, lowercase, and keep alphanumerics."""
    title = unicodedata.normalize("NFKC", title)
    title = _LATEX.sub("", _MATH.sub("", title)).lower()
    return "".join(char for char in title if char.isalnum())
