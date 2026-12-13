"""Screen extracted papers with the configured language model and rubric."""

import logging
from typing import Any

from jsonschema import Draft202012Validator, ValidationError

from paperglean.config import Settings
from paperglean.llm import LLMError, LLMOutputError, LLMRequest, Usage, open_llm
from paperglean.models import Extraction, Paper, Screening
from paperglean.profile import OUTPUT_LANGUAGES, Profile, QualityPreferences
from paperglean.quality import compose, quality_settings
from paperglean.screen import rubrics
from paperglean.screen.rubrics import ActiveRubric


logger = logging.getLogger(__name__)
SCHEMA_NAME = "paper_screening"


class ScreeningError(RuntimeError):
    """Screening failed before yielding a validated result."""

    def __init__(
        self, message: str, *, calls: int = 0, tokens: tuple[int, int, int] = (0, 0, 0),
        first_usage: tuple[int, int, int] | None = None, transient: bool = False,
    ):
        super().__init__(message)
        # The provider was unreachable or overloaded, so the paper itself may screen fine later.
        self.transient = transient
        self.calls = calls
        self.tokens_in, self.tokens_cached, self.tokens_out = tokens
        self.first_usage = first_usage


def _single_line(text: str) -> str:
    return " ".join(text.split())


def active_rubric(settings: Settings) -> ActiveRubric:
    """The rubric and contribution profiles selected under `screening` in settings."""
    screening = getattr(settings, "screening", None)
    if screening is None:
        return rubrics.select(rubrics.DEFAULT, ())
    return rubrics.select(screening.rubric, screening.profiles)


def _instructions(profile: Profile, active: ActiveRubric) -> str:
    return active.render({
        "output_language": OUTPUT_LANGUAGES[profile.output_language],
        "topics: id, name, description for each active topic": "\n".join(
            f"- {topic.id} | {_single_line(topic.name)} | {_single_line(topic.description)}"
            for topic in profile.active_topics
        ) or "(none)",
        "negative_constraints": "\n".join(
            f"- {_single_line(constraint)}" for constraint in profile.negative_constraints
        ) or "(none)",
        "quality_preferences: prefer and avoid for each offered profile": _preferences(profile, active),
    })


def _preferences(profile: Profile, active: ActiveRubric) -> str:
    """The researcher's Prefer and Avoid lists under each offered contribution profile, `(none)` when empty."""
    offered = [item.id for item in active.profiles]
    if unknown := [key for key in profile.quality_preferences if key not in offered]:
        raise ValueError(
            f"quality_preferences names profiles that screening does not offer: {', '.join(unknown)} "
            f"(offered: {', '.join(offered)})"
        )
    sections = []
    for profile_id in offered:
        lists = profile.preferences_for(profile_id)
        lines = [f"## {profile_id}"]
        for label, items in (("Prefer", lists.prefer), ("Avoid", lists.avoid)):
            lines += [f"{label}:", "\n".join(f"- {_single_line(item)}" for item in items) or "(none)"]
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _paper_input(paper: Paper, extraction: Extraction) -> str:
    return "\n".join((
        "<paper>",
        f"Title: {paper.title}",
        "",
        "Abstract:",
        paper.abstract,
        "",
        "Outline:",
        *extraction.outline,
        "",
        "Introduction:",
        extraction.intro or "",
        "",
        "Conclusion:",
        extraction.conclusion or "(no conclusion section)",
        "</paper>",
    ))


def _validate_output(
    output: dict[str, Any], paper: Paper, profile: Profile, active: ActiveRubric, validator: Draft202012Validator,
    settings: Settings,
) -> bool:
    validator.validate(output)
    if output["classification"] not in active.types[output["profile"]]:
        raise ValueError("classification does not match profile")
    if set(map(_single_line, output["negative_hits"])).difference(map(_single_line, profile.negative_constraints)):
        raise ValueError("negative_hits contains an unknown constraint")

    topic = output["topic"]
    if topic["topic_id"] is None:
        if not (topic["suggested_topic"] or "").strip():
            topic["suggested_topic"] = paper.title
            logger.warning("Paper %d had no suggested topic. Used the paper title.", paper.id)
    elif topic["topic_id"] not in {entry.id for entry in profile.active_topics}:
        raise ValueError("topic_id is not an active topic")

    quality = output["quality"]
    if "preferences" in quality:
        _keep_known_preferences(quality["preferences"], profile.preferences_for(output["profile"]), paper.id)
    if active.rubric.validate is not None:
        active.rubric.validate(output, paper, profile)
    composition = compose(output, quality_settings(settings))
    if composition.capped:
        logger.warning("Capped paper %d quality at 2 for major concerns.", paper.id)
    return composition.capped


def _keep_known_preferences(matched: dict[str, list[str]], lists: QualityPreferences, paper_id: int) -> None:
    """Keep the matched items that are the chosen contribution profile's own, as the profile writes them; drop others."""
    for key, items in (("prefer", lists.prefer), ("avoid", lists.avoid)):
        known = {_single_line(item).casefold(): item for item in items}
        kept = []
        for item in matched[key]:
            match = known.get(_single_line(item).casefold())
            if match is None:
                logger.warning("Paper %d matched an unknown %s preference; ignored it.", paper_id, key)
            elif match not in kept:
                kept.append(match)
        matched[key] = kept


def screen_paper(
    paper: Paper, extraction: Extraction, profile: Profile, settings: Settings, *,
    max_calls: int | None = None,
) -> Screening:
    """Request and validate a screening. The daily runner owns replay and persistence."""
    if extraction.paper_id != paper.id or extraction.error or not extraction.intro:
        raise ScreeningError(f"Paper {paper.id} has no successful introduction extraction")
    try:
        active = active_rubric(settings)
        instructions = _instructions(profile, active)
        schema = active.schema()
    except (OSError, KeyError, ValueError) as exc:
        raise ScreeningError(f"Cannot load screening instructions: {exc}") from exc

    model = settings.require_llm_model()
    attempts = 1 + settings.llm.invalid_output_retries
    if max_calls is not None:
        attempts = min(attempts, max_calls)
    request = LLMRequest(
        name=SCHEMA_NAME, instructions=instructions, input=_paper_input(paper, extraction), schema=schema,
        effort=settings.llm.reasoning.effort,
    )
    validator = Draft202012Validator(schema)
    used = Usage()
    first_usage = (0, 0, 0)
    try:
        session = open_llm(settings)
    except LLMError as exc:
        raise ScreeningError(str(exc), transient=exc.transient) from None
    with session:
        for attempt in range(attempts):
            try:
                try:
                    result = session.complete(request)
                except LLMError as exc:
                    used += exc.usage
                    raise
                used += result.usage
                output = result.output
                score_capped = _validate_output(output, paper, profile, active, validator, settings)
            except (LLMError, ValueError, ValidationError) as exc:
                if attempt == 0:
                    first_usage = _tokens(used)
                detail = str(exc) if isinstance(exc, LLMError) else type(exc).__name__
                status = getattr(exc, "status_code", None)
                if status is not None:
                    detail += f" (HTTP {status})"
                request_failed = isinstance(exc, LLMError) and not isinstance(exc, LLMOutputError)
                if request_failed or attempt + 1 == attempts:
                    raise ScreeningError(
                        f"Paper {paper.id} screening failed: {detail}", calls=attempt + 1, tokens=_tokens(used),
                        first_usage=first_usage, transient=isinstance(exc, LLMError) and exc.transient,
                    ) from None
                logger.warning("Retrying invalid screening output for paper %d (%s)", paper.id, detail)
            else:
                if attempt == 0:
                    first_usage = _tokens(used)
                tokens_in, tokens_cached, tokens_out = _tokens(used)
                return Screening(
                    paper_id=paper.id, llm_model=model, profile_hash=profile.hash,
                    output=output, score_capped=score_capped, calls=attempt + 1,
                    tokens_in=tokens_in, tokens_cached=tokens_cached, tokens_out=tokens_out,
                    first_usage=first_usage,
                )
    raise AssertionError("Screening requires at least one attempt")


def _tokens(usage: Usage) -> tuple[int, int, int]:
    return usage.input_tokens, usage.cached_tokens, usage.output_tokens
