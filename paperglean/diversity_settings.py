"""The `diversity` settings section: how screened papers get their Diversity labels, and how the labels are kept."""

from dataclasses import dataclass

from paperglean.settings import Section, boolean, integer, register


@dataclass(frozen=True, kw_only=True)
class DiversitySettings:
    enabled: bool  # label screened papers; off: no calls, and every paper counts as unlabelled
    batch_size: int  # new papers per labelling call
    first_table_size: int  # papers the call that makes a topic's first table reads, newest first
    upkeep_days: int  # days between upkeep calls that merge labels stating the same insight; 0 = never
    audit_days: int  # days between audits that relabel a sample against the table; 0 = never
    audit_sample: int  # labelled papers one audit relabels


def _load(raw: dict) -> DiversitySettings:
    return DiversitySettings(
        enabled=boolean(raw.get("enabled"), "diversity.enabled"),
        batch_size=integer(raw.get("batch_size"), "diversity.batch_size", 1, 100),
        first_table_size=integer(raw.get("first_table_size"), "diversity.first_table_size", 1, 200),
        upkeep_days=integer(raw.get("upkeep_days"), "diversity.upkeep_days", 0),
        audit_days=integer(raw.get("audit_days"), "diversity.audit_days", 0),
        audit_sample=integer(raw.get("audit_sample"), "diversity.audit_sample", 1, 100),
    )


register(Section(
    "diversity", _load, keys=("enabled", "batch_size", "first_table_size", "upkeep_days", "audit_days", "audit_sample"),
))
