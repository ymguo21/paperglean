"""The attributes the Interest path uses: Quality and Interest (docs/development/attributes.md).

`load_attributes` is where a module is wired in: each attribute has one line below, and replacing one does not
touch the other.
"""

from paperglean.attributes.base import (  # noqa: F401  (re-exported)
    Attribute,
    Attributes,
    Interest,
    Quality,
    RunContext,
)
from paperglean.attributes.defaults import NEUTRAL_INTEREST, ConstantInterest, ScreeningScore  # noqa: F401
from paperglean.attributes.interest import ReaderInterest


def load_attributes(settings) -> Attributes:
    """The modules a daily run uses, built from the settings."""
    # Imported here: paperglean.quality imports the attribute bases from this package.
    from paperglean.quality import ScreenedQuality

    return Attributes(
        quality=ScreenedQuality(),
        interest=ReaderInterest() if settings.interest.enabled else ConstantInterest(),
    )
