"""The statistics of one daily run, as typed state, and their stored form in `runs.stats_json`."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

# Per-slot counters in their stored order; `quota` and then `adjacent` follow them.
QUEUE_COUNTERS = ("candidates", "extracted", "extract_failed", "screened", "screen_failed",
                  "rejected_negative", "rejected_low_quality", "cards", "permanent_extract_failed")
# Counters refreshed from today's screenings, so they include earlier runs of the same day.
SCREENING_COUNTERS = ("screened", "cards", "rejected_negative", "rejected_low_quality", "adjacent")
# Counters a run carries over from the day's previous run.
CARRIED_COUNTERS = ("screen_failed", "permanent_extract_failed")
USAGE_KEYS = ("calls", "tokens_in", "tokens_cached", "tokens_out")


class Usage(Protocol):
    """LLM usage reported by a screening or a screening error."""

    calls: int
    tokens_in: int
    tokens_cached: int
    tokens_out: int
    first_usage: tuple[int, int, int] | None


@dataclass
class QueueStats:
    """One queue slot's counters.

    `screened`, `cards`, the rejection counts and `adjacent` cover every run of the day; `candidates` and
    `extracted` cover this run. `adjacent` counts the Interest cards that screening placed under another topic
    or none; they stay cards but do not count toward the slot's quota (see `on_topic`). `screen_failed` and
    `permanent_extract_failed` carry over from the day's previous run, and `extract_failed` starts from the carried
    permanent failures.
    """

    quota: int
    candidates: int = 0
    extracted: int = 0
    extract_failed: int = 0
    screened: int = 0
    screen_failed: int = 0
    rejected_negative: int = 0
    rejected_low_quality: int = 0
    cards: int = 0
    permanent_extract_failed: int = 0
    llm_unavailable: int = 0
    adjacent: int = 0

    @property
    def on_topic(self) -> int:
        """Cards that count toward the slot's target: its cards minus the adjacent ones."""
        return self.cards - self.adjacent

    @classmethod
    def open(cls, quota: int, prior: Mapping[str, Any] | None = None) -> "QueueStats":
        """A slot's counters at the start of a run, given the same slot in the day's previous run."""
        entry = cls(quota=quota)
        if prior is not None:
            entry.permanent_extract_failed = prior["permanent_extract_failed"]
            entry.screen_failed = prior["screen_failed"]
        entry.extract_failed = entry.permanent_extract_failed
        return entry

    def to_json(self) -> dict[str, int]:
        return {
            **{key: getattr(self, key) for key in QUEUE_COUNTERS},
            "quota": self.quota, "adjacent": self.adjacent, "llm_unavailable": self.llm_unavailable,
        }


@dataclass
class TopicStats:
    """One active topic's Interest path in a run: its Members and the Interest loop.

    `unread` counts the Members the loop could screen when it started (`eligible` repeats it); `read` those it
    screened, `extract_failed` and `screen_failed` those it could not. `excluded` counts the screened papers that did
    not become cards and why (`below_floor`: Quality under the profile's floor; `negative`: a negative-constraint
    hit), `cards` those that did (including adjacent ones), and `empty` the slots the loop left short, each with
    `missing` and its `reason` (`no_unread`, `ran_out` or `tries_spent`). `covered` is the size of the topic's
    covered set when the loop started, `tiered` whether picks drew Interest tiers, `tiers` the picks per tier and
    `fallback` the picks scored by distance to the covered set because nothing gained coverage. `reserve` is always 0:
    the Reserve is gone, and the key stays for readers of stored statistics.
    """

    members: int = 0
    unread: int = 0
    read: int = 0
    extract_failed: int = 0
    screen_failed: int = 0
    reserve: int = 0
    eligible: int = 0
    excluded: dict[str, int] = field(default_factory=dict)
    cards: int = 0
    empty: dict[str, dict[str, Any]] = field(default_factory=dict)
    covered: int = 0
    tiered: bool = False
    tiers: dict[str, int] = field(default_factory=dict)
    fallback: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "members": self.members, "unread": self.unread, "read": self.read, "extract_failed": self.extract_failed,
            "screen_failed": self.screen_failed, "reserve": self.reserve, "eligible": self.eligible,
            "excluded": self.excluded, "cards": self.cards, "empty": self.empty, "covered": self.covered,
            "tiered": self.tiered, "tiers": self.tiers, "fallback": self.fallback,
        }


@dataclass
class LlmUsage:
    """LLM calls and tokens spent by a run on screening and cluster labels."""

    calls: int = 0
    tokens_in: int = 0
    tokens_cached: int = 0
    tokens_out: int = 0

    def add(self, counts: Mapping[str, int]) -> None:
        for key in USAGE_KEYS:
            setattr(self, key, getattr(self, key) + counts[key])

    def to_json(self) -> dict[str, int]:
        return {key: getattr(self, key) for key in USAGE_KEYS}


@dataclass
class RunStats:
    """Everything a daily or extra run records about itself; `to_json` gives the stored statistics."""

    run_date: str
    # Each feed's entry is filled by `sources.ingest.collect_feed`, plus `error` when collection failed.
    feeds: dict[str, dict[str, Any]]
    queues: dict[str, QueueStats]
    embedded: int = 0
    embedding_cache_hits: int = 0
    embedding_retries: int = 0
    research_map: dict[str, Any] | None = None
    cluster_labels: dict[str, int] | None = None
    llm: LlmUsage = field(default_factory=LlmUsage)
    llm_first_call: dict[str, int] | None = None
    llm_unavailable: int = 0
    # The Interest path per active topic (`TopicStats`), and each attribute's `update` statistics by name.
    topics: dict[str, TopicStats] = field(default_factory=dict)
    attributes: dict[str, dict[str, Any]] | None = None
    # Low-Quality rejections of the coverage window decided again (`checked`) and published (`carded`, `cards`).
    regated: dict[str, Any] | None = None
    # Each topic this run activated for the first time, with the Cards shown as Other it moved to it.
    relabeled: dict[str, int] | None = None
    # Stored statistics list `llm_unavailable` first when an outage came before any LLM call was counted.
    _unavailable_first: bool = field(default=False, repr=False)

    @classmethod
    def start(cls, run_date: str, feed_ids: tuple[str, ...], queues: dict[str, QueueStats]) -> "RunStats":
        return cls(run_date=run_date, feeds={feed_id: {} for feed_id in feed_ids}, queues=queues)

    def count_usage(self, outcome: Usage) -> None:
        """Add a screening's usage; the run's first LLM call also keeps its own token counts."""
        if outcome.calls and not self.llm.calls:
            first_usage = outcome.first_usage
            if first_usage is None:
                first_usage = outcome.tokens_in, outcome.tokens_cached, outcome.tokens_out
            self.llm_first_call = dict(zip(("tokens_in", "tokens_cached", "tokens_out"), first_usage, strict=True))
        self.llm.add({key: getattr(outcome, key) for key in USAGE_KEYS})

    def count_outage(self) -> None:
        """Count a screening the LLM provider could not serve."""
        if not self.llm_unavailable and self.llm_first_call is None:
            self._unavailable_first = True
        self.llm_unavailable += 1

    def refresh_screening_counts(self, counts_by_slot: Iterable[tuple[str, Mapping[str, int]]]) -> None:
        """Copy today's per-slot screening counts into the slots this run tracks."""
        for slot, counts in counts_by_slot:
            if slot in self.queues:
                for key in SCREENING_COUNTERS:
                    setattr(self.queues[slot], key, counts[key])

    def to_json(self) -> dict[str, Any]:
        """The statistics stored in `runs.stats_json` and returned by `run_daily`."""
        discovery = {}
        if self.research_map is not None:
            discovery["map"] = self.research_map
        if self.cluster_labels is not None:
            discovery["labels"] = self.cluster_labels
        data = {
            "run_date": self.run_date,
            "feeds": self.feeds,
            "embedded": self.embedded,
            "embedding_cache_hits": self.embedding_cache_hits,
            "embedding_retries": self.embedding_retries,
            "queues": {slot: entry.to_json() for slot, entry in self.queues.items()},
            "discovery": discovery,
            "llm": self.llm.to_json(),
        }
        late = []
        if self.llm_first_call is not None:
            late.append(("llm_first_call", self.llm_first_call))
        if self.llm_unavailable:
            late.append(("llm_unavailable", self.llm_unavailable))
        if self._unavailable_first:
            late.reverse()
        data.update(late)
        if self.topics:
            data["topics"] = {topic_id: entry.to_json() for topic_id, entry in self.topics.items()}
        if self.attributes is not None:
            data["attributes"] = self.attributes
        if self.regated is not None:
            data["regated"] = self.regated
        if self.relabeled is not None:
            data["relabeled"] = self.relabeled
        return data
