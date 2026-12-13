import json
import os
from dataclasses import replace
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from jsonschema import Draft202012Validator, ValidationError
from openai import APIConnectionError, APIStatusError

from paperglean.config import load_settings
from paperglean.models import Bucket, Extraction, ExtractionMethod, Paper, Status
from paperglean.paths import RESOURCES
from paperglean.profile import QualityPreferences, load_profile
from paperglean.quality import compose
from paperglean.screen import rubrics
from paperglean.screen.llm import ScreeningError, _instructions, screen_paper
from paperglean.screen.settings import ScreeningSettings


_FIXTURES = Path(__file__).parent / "fixtures"
# Re-record prompt_v4.md and schema_v4.json only for a reviewed change to the instructions or the schema.
RECORD = os.environ.get("PAPERGLEAN_RECORD_PROMPT") == "1"


@pytest.fixture
def screen_input(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = replace(load_settings(), env={"LLM_API_KEY": "offline"})
    profile = load_profile(_FIXTURES / "profile_with_seeds.yaml", settings.gate)
    paper = Paper(
        id=1, norm_title="pairedprompts", first_seen_at="", updated_at="", status=Status.EMBEDDED,
        title="Paired prompts", abstract="The abstract.", authors=("Hidden author",),
        bucket=Bucket.CONFERENCE, paper_date=date(2026, 11, 21), url="https://example.test/paper",
        venue="Secret venue", decision_raw="Secret decision", rating_mean=7.8765,
    )
    extraction = Extraction(
        paper_id=paper.id, method=ExtractionMethod.HTML, outline=("Introduction", "Experiments"),
        intro="A full introduction.",
    )
    return paper, extraction, profile, settings


@pytest.fixture
def openai_client(monkeypatch):
    constructor = MagicMock()
    monkeypatch.setattr("paperglean.llm.openai_responses.OpenAI", constructor)
    return constructor, constructor.return_value.responses.create


def _response(output, status="completed"):
    return SimpleNamespace(
        status=status,
        output_text=json.dumps(output),
        usage=SimpleNamespace(
            input_tokens=43, output_tokens=17, input_tokens_details=SimpleNamespace(cached_tokens=12),
        ),
    )


def _output(name="matched"):
    return json.loads((_FIXTURES / "screen" / f"{name}.json").read_text())


def test_bundled_prompt_keeps_reviewed_wording():
    assert sha256((RESOURCES / "screen.md").read_bytes()).hexdigest() == (
        "7c758b67e7852a1e4b245cef6efe6aa78f46deae18d001e9dc3216a7c350cf11"
    )


def test_the_built_in_rubric_sends_the_reviewed_prompt_and_schema(screen_input, openai_client):
    """prompt_v4.md and schema_v4.json are the built-in rubric as reviewed: the `ml` and `ai4bio` profiles, each with
    its own card rules, the card text with `evidence`, and quality preferences by profile.

    schema_v1.json (a model-computed total score) and schema_v2.json (`problem` and `contribution`) are rubrics from
    before 1.7.0, kept to show that such a plugin rubric is refused (tests/test_quality.py).
    """
    paper, extraction, profile, settings = screen_input
    _, create = openai_client
    create.return_value = _response(_output("suggested"))
    screen_paper(paper, extraction, profile, settings)
    request = create.call_args.kwargs
    prompt, schema = _FIXTURES / "screen" / "prompt_v4.md", _FIXTURES / "screen" / "schema_v4.json"
    if RECORD:
        prompt.write_text(request["input"][0]["content"], encoding="utf-8")
        schema.write_text(json.dumps(request["text"]["format"]["schema"], indent=2) + "\n", encoding="utf-8")
    assert request["input"][0]["content"] == prompt.read_text(encoding="utf-8")
    snapshot = json.loads(schema.read_text(encoding="utf-8"))
    # Same keys in the same order, so the SDK serialises the same bytes.
    assert json.dumps(request["text"]["format"]["schema"]) == json.dumps(snapshot)
    assert request["text"]["format"]["name"] == "paper_screening"


def test_the_built_in_rubric_offers_ml_and_ai4bio(screen_input):
    _, _, profile, settings = screen_input
    active = rubrics.select("ml")
    assert settings.screening == ScreeningSettings(rubric="ml", profiles=())
    assert [item.id for item in active.profiles] == ["ml", "ai4bio"]
    schema = active.schema()
    assert schema["properties"]["profile"] == {"enum": ["ml", "ai4bio"], "type": "string"}
    assert schema["properties"]["classification"]["enum"] == [
        "Theory", "Method", "Empirical analysis", "Infrastructure", "Computational method", "Foundation model",
        "Evaluation study", "Resource", "Biological discovery",
    ]
    assert schema["properties"]["summary"]["required"] == ["background", "idea", "result", "evidence", "gist"]
    text = _instructions(profile, active)
    assert text.index("Card rules for `ml`:") < text.index("Card rules for `ai4bio`:") < text.index("- `gist`: ")
    preferences = text[text.index("# Researcher's quality preferences"):text.index("# Researcher's topics")]
    assert preferences == (
        "# Researcher's quality preferences\nApply only in `quality.preferences`, and only the lists of the profile "
        "you chose.\n\n## ml\nPrefer:\n- Explanatory principles\nAvoid:\n- Routine benchmark comparisons\n\n"
        "## ai4bio\nPrefer:\n(none)\nAvoid:\n(none)\n\n"
    )


def test_preferences_for_a_profile_screening_does_not_offer_are_refused(screen_input):
    paper, extraction, profile, settings = screen_input
    profile = replace(profile, quality_preferences={**profile.quality_preferences,
                                                    "statistics": QualityPreferences(prefer=("Valid tests",))})
    with pytest.raises(ScreeningError, match="quality_preferences names profiles that screening does not offer: "
                                             "statistics"):
        screen_paper(paper, extraction, profile, settings)


def test_a_paper_keeps_only_the_preferences_of_the_profile_it_was_screened_under(screen_input, openai_client, caplog):
    paper, extraction, profile, settings = screen_input
    profile = replace(profile, quality_preferences={
        "ml": QualityPreferences(prefer=("Explanatory principles",)),
        "ai4bio": QualityPreferences(prefer=("Field baselines",)),
    })
    _, create = openai_client
    output = _output("suggested")
    output["quality"]["preferences"] = {"prefer": ["Explanatory principles", "Field baselines"], "avoid": []}
    create.return_value = _response(output)
    screening = screen_paper(paper, extraction, profile, settings)
    assert screening.output["quality"]["preferences"]["prefer"] == ["Field baselines"]
    assert "matched an unknown prefer preference" in caplog.text


def test_screen_schema_accepts_hand_written_fixtures_and_is_strict():
    schema = rubrics.select("ml").schema()
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    validator.validate(_output())
    validator.validate(_output("suggested"))
    for part in ("gist", "evidence"):
        invalid = _output()
        del invalid["summary"][part]
        assert not validator.is_valid(invalid)
    invalid = _output()
    invalid["quality"]["originality"]["rating"] = 6
    assert not validator.is_valid(invalid)
    invalid = _output()
    invalid["quality"]["significance"]["rating"] = "high"
    assert not validator.is_valid(invalid)
    invalid = _output()
    invalid["quality"]["score"] = 4
    assert not validator.is_valid(invalid)
    invalid = _output()
    del invalid["quality"]["preferences"]
    assert not validator.is_valid(invalid)
    invalid = _output()
    invalid["quality"]["originality"]["extra"] = "Unexpected"
    with pytest.raises(ValidationError):
        validator.validate(invalid)
    del invalid["quality"]["originality"]["extra"]
    del invalid["quality"]["originality"]["closest_prior"]
    assert not validator.is_valid(invalid)


def test_response_request_excludes_metadata_and_records_usage(screen_input, openai_client):
    constructor, create = openai_client
    create.return_value = _response(_output())
    screening = screen_paper(*screen_input)
    constructor.assert_called_once_with(api_key="offline", base_url=None, max_retries=0, timeout=180)
    create.assert_called_once()
    request = create.call_args.kwargs
    assert set(request) == {"model", "input", "text", "reasoning", "store"}
    assert request["text"]["format"]["name"] == "paper_screening"
    assert request["model"] == "offline-model"
    assert request["reasoning"] == {"effort": "high"}
    assert request["store"] is False
    assert "prompt_cache_key" not in request
    assert "instructions" not in request
    assert request["text"]["format"]["strict"] is True
    assert request["text"]["format"]["type"] == "json_schema"
    developer, user = request["input"]
    assert developer["role"] == "developer"
    assert user["role"] == "user"
    assert "and reasons, in English." in developer["content"]
    assert "t_icl | In-Context Learning" in developer["content"]
    assert "t_inactive" not in developer["content"]
    assert "Fake negative constraint for tests." in developer["content"]
    assert "- Explanatory principles" in developer["content"]
    assert "- Routine benchmark comparisons" in developer["content"]
    assert user["content"] == (
        "<paper>\nTitle: Paired prompts\n\nAbstract:\nThe abstract.\n\nOutline:\nIntroduction\nExperiments"
        "\n\nIntroduction:\nA full introduction.\n\nConclusion:\n(no conclusion section)\n</paper>"
    )
    assert (screening.profile_hash, screening.tokens_in, screening.tokens_cached, screening.tokens_out) == (
        screen_input[2].hash, 43, 12, 17,
    )
    assert screening.output == _output()


def test_render_multiline_profile_entries_as_single_lines(screen_input, openai_client):
    paper, extraction, profile, settings = screen_input
    topic = replace(profile.active_topics[0], description="Topic description\n\twith more detail.")
    profile = replace(
        profile, topics=(topic,), negative_constraints=("Exclude\t\nthis.",),
        quality_preferences={"ml": QualityPreferences(prefer=("Prefer\nthis.",), avoid=("Avoid\nthat.",))},
    )
    _, create = openai_client
    output = _output()
    output["negative_hits"] = ["Exclude this."]
    create.return_value = _response(output)

    assert screen_paper(paper, extraction, profile, settings).output["negative_hits"] == ["Exclude this."]
    developer = create.call_args.kwargs["input"][0]["content"]
    assert f"- {topic.id} | {topic.name} | Topic description with more detail." in developer
    assert all(f"- {text}" in developer for text in ("Exclude this.", "Prefer this.", "Avoid that."))


def test_render_chinese_output_language(screen_input, openai_client):
    paper, extraction, profile, settings = screen_input
    _, create = openai_client
    create.return_value = _response(_output())

    screen_paper(paper, extraction, replace(profile, output_language="zh"), settings)
    developer = create.call_args.kwargs["input"][0]["content"]
    assert "and reasons, in Simplified Chinese." in developer


def test_profile_mismatch_retries_and_repairs_suggestion_and_score(screen_input, openai_client, caplog):
    _, create = openai_client
    wrong_profile = _output()
    wrong_profile["classification"] = "Resource"  # an `ai4bio` type under the `ml` profile
    corrected = _output("suggested")
    corrected["topic"]["suggested_topic"] = " "
    corrected["quality"]["soundness"]["rating"] = "major_concerns"
    create.side_effect = [_response(wrong_profile), _response(corrected)]
    screening = screen_paper(*screen_input)
    assert create.call_count == 2
    assert screening.output["topic"]["suggested_topic"] == "Paired prompts"
    assert compose(screening.output).value == 2
    assert screening.score_capped
    assert (screening.tokens_in, screening.tokens_cached, screening.tokens_out) == (86, 24, 34)
    assert "Retrying invalid screening output for paper 1 (ValueError)" in caplog.text
    assert "Capped paper 1" in caplog.text


def test_api_failure_raises_without_retrying(screen_input, openai_client):
    _, create = openai_client
    create.side_effect = APIConnectionError(request=httpx.Request("POST", "https://example.test/responses"))
    with pytest.raises(ScreeningError, match="Paper 1 screening failed"):
        screen_paper(*screen_input)
    assert create.call_count == 1


def _status_error(code):
    request = httpx.Request("POST", "https://example.test/responses")
    return APIStatusError("error", response=httpx.Response(code, request=request), body=None)


@pytest.mark.parametrize(("error", "transient"), [
    (lambda: APIConnectionError(request=httpx.Request("POST", "https://example.test/responses")), True),
    (lambda: _status_error(429), True),
    (lambda: _status_error(503), True),
    (lambda: _status_error(400), False),
    (lambda: ValueError("not json"), False),
])
def test_provider_outages_are_transient_and_paper_problems_are_not(screen_input, openai_client, error, transient):
    _, create = openai_client
    create.side_effect = error()
    paper, extraction, profile, settings = screen_input
    settings = replace(settings, llm=replace(settings.llm, invalid_output_retries=0))
    with pytest.raises(ScreeningError) as raised:
        screen_paper(paper, extraction, profile, settings)
    assert raised.value.transient is transient


def test_invalid_extraction_does_not_call_api(screen_input, openai_client):
    paper, extraction, profile, settings = screen_input
    constructor, _ = openai_client
    with pytest.raises(ScreeningError, match="no successful introduction"):
        screen_paper(paper, replace(extraction, intro=None), profile, settings)
    constructor.assert_not_called()
