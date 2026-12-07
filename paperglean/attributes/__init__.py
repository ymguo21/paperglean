"""The three attributes Select multiplies: Diversity, Quality and Interest (docs/development/attributes.md).

`load_attributes` is where a module is wired in: each attribute has one line below, and replacing one does not
touch the others.
"""

from paperglean.attributes.base import (  # noqa: F401  (re-exported)
    Attribute,
    Attributes,
    Diversity,
    Interest,
    Label,
    Quality,
    RunContext,
)
from paperglean.attributes.defaults import NEUTRAL_INTEREST, ConstantInterest, NoLabels, ScreeningScore  # noqa: F401
from paperglean.attributes.interest import ReaderInterest


def load_attributes(settings) -> Attributes:
    """The modules a daily run uses, built from the settings."""
    # Imported here: paperglean.quality and paperglean.diversity import the attribute bases from this package.
    from paperglean.diversity import DiversityLabels
    from paperglean.quality import ScreenedQuality

    return Attributes(
        diversity=DiversityLabels() if settings.diversity.enabled else NoLabels(),
        quality=ScreenedQuality(),
        interest=ReaderInterest() if settings.interest.enabled else ConstantInterest(),
    )
