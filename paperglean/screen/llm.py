"""Screen extracted papers with the configured language model."""

import json
import logging
import re
from typing import Any

from jsonschema import Draft202012Validator, ValidationError
from openai import APIConnectionError, APIError, APIStatusError, OpenAI

from paperglean.config import Settings
from paperglean.models import Extraction, Paper, Screening
from paperglean.paths import RESOURCES
from paperglean.profile import OUTPUT_LANGUAGES, Profile


logger = logging.getLogger(__name__)
_PROMPT_PATH = RESOURCES / "screen.md"
_SCHEMA = json.loads((RESOURCES / "screen.schema.json").read_text(encoding="utf-8"))
_VALIDATOR = Draft202012Validator(_SCHEMA)
_CLASSIFICATIONS = {
    "ml": {"Theory", "Method", "Empirical analysis", "Infrastructure"},
    "ai4science": {"Computational method", "Scientific discovery", "Scientific resource", "Evaluation study"},
}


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


def create_llm_client(settings: Settings) -> OpenAI:
    key_name = settings.llm["api_key_env"]
    if not (api_key := settings.env.get(key_name)):
        raise ScreeningError(f"Missing {key_name}")
    base_url = settings.env.get(settings.llm["base_url_env"]) or None
    return OpenAI(api_key=api_key, base_url=base_url, max_retries=0, timeout=180)


def _single_line(text: str) -> str:
    return " ".join(text.split())


def _instructions(profile: Profile) -> str:
    replacements = {
        "output_language": OUTPUT_LANGUAGES[profile.output_language],
        "topics: id, name, description for each active topic": "\n".join(
            f"- {topic.id} | {_single_line(topic.name)} | {_single_line(topic.description)}"
            for topic in profile.active_topics
        ) or "(none)",
        "negative_constraints": "\n".join(
            f"- {_single_line(constraint)}" for constraint in profile.negative_constraints
        ) or "(none)",
        "quality_preferences.prefer, one bullet per line": "\n".join(
            f"- {_single_line(preference)}" for preference in profile.quality_preferences.prefer
        ) or "(none)",
        "quality_preferences.avoid, one bullet per line": "\n".join(
            f"- {_single_line(preference)}" for preference in profile.quality_preferences.avoid
        ) or "(none)",
    }
    template = _PROMPT_PATH.read_text(encoding="utf-8")
    return re.sub(r"\{([^{}]+)\}", lambda match: replacements[match[1]], template)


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


def _validate_output(output: dict[str, Any], paper: Paper, profile: Profile) -> bool:
    _VALIDATOR.validate(output)
    if output["classification"] not in _CLASSIFICATIONS[output["profile"]]:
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
    score_capped = quality["soundness"]["rating"] == "major_concerns" and quality["score"] > 2
    if score_capped:
        logger.warning("Capped paper %d quality at 2 for major concerns.", paper.id)
        quality["score"] = 2
    return score_capped


def _transient(exc: Exception) -> bool:
    """Connection failures, timeouts, rate limits, and server errors say nothing about the paper."""
    if isinstance(exc, APIConnectionError):
        return True
    return isinstance(exc, APIStatusError) and (exc.status_code == 429 or exc.status_code >= 500)


def screen_paper(
    paper: Paper, extraction: Extraction, profile: Profile, settings: Settings, *,
    max_calls: int | None = None,
) -> Screening:
    """Request and validate a screening. The daily runner owns replay and persistence."""
    if extraction.paper_id != paper.id or extraction.error or not extraction.intro:
        raise ScreeningError(f"Paper {paper.id} has no successful introduction extraction")
    try:
        instructions = _instructions(profile)
    except (OSError, KeyError) as exc:
        raise ScreeningError(f"Cannot load screening instructions: {exc}") from exc

    model = settings.require_llm_model()
    effort = settings.llm["reasoning"]["effort"]
    attempts = 1 + settings.llm["invalid_output_retries"]
    if max_calls is not None:
        attempts = min(attempts, max_calls)
    paper_input = _paper_input(paper, extraction)
    tokens_in = tokens_cached = tokens_out = 0
    first_usage = (0, 0, 0)
    with create_llm_client(settings) as client:
        for attempt in range(attempts):
            try:
                response = client.responses.create(
                    model=model,
                    input=[
                        {"role": "developer", "content": instructions},
                        {"role": "user", "content": paper_input},
                    ],
                    text={"format": {
                        "type": "json_schema", "name": "paper_screening", "strict": True, "schema": _SCHEMA,
                    }},
                    reasoning={"effort": effort},
                    store=False,
                )
                if (usage := response.usage) is not None:
                    tokens_in += usage.input_tokens
                    if usage.input_tokens_details is not None:
                        tokens_cached += usage.input_tokens_details.cached_tokens
                    tokens_out += usage.output_tokens
                    if attempt == 0:
                        first_usage = (tokens_in, tokens_cached, tokens_out)
                if response.status != "completed":
                    raise ValueError(f"response status is {response.status}")
                output = json.loads(response.output_text)
                score_capped = _validate_output(output, paper, profile)
            except (APIError, ValueError, ValidationError) as exc:
                detail = type(exc).__name__
                status = getattr(exc, "status_code", None)
                if status is not None:
                    detail += f" (HTTP {status})"
                if isinstance(exc, APIError) or attempt + 1 == attempts:
                    raise ScreeningError(
                        f"Paper {paper.id} screening failed: {detail}", calls=attempt + 1,
                        tokens=(tokens_in, tokens_cached, tokens_out),
                        first_usage=first_usage, transient=_transient(exc),
                    ) from None
                logger.warning("Retrying invalid screening output for paper %d (%s)", paper.id, detail)
            else:
                return Screening(
                    paper_id=paper.id, llm_model=model, profile_hash=profile.hash,
                    output=output, score_capped=score_capped, calls=attempt + 1,
                    tokens_in=tokens_in, tokens_cached=tokens_cached, tokens_out=tokens_out,
                    first_usage=first_usage,
                )
    raise AssertionError("Screening requires at least one attempt")
