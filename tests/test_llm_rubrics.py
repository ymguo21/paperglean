"""LLM backends and screening rubrics: registries, settings, plugins, check and stored screenings."""

import inspect
import json
import textwrap
from dataclasses import replace
from datetime import date
from pathlib import Path

import httpx
import pytest
import respx
import yaml
from openai import AuthenticationError

from paperglean import check, plugin
from paperglean.config import ConfigError, load_settings
from paperglean.feedback import write_feedback
from paperglean.llm import LLMError, LLMOutputError, LLMRequest, LLMResult, Usage, open_llm
from paperglean.llm import registry as backends
from paperglean.models import Bucket, Extraction, ExtractionMethod, Paper, SourceRecord, Status
from paperglean.papers import plugins
from paperglean.paths import REPO_ROOT, RESOURCES, shared_paths, user_paths
from paperglean.plugin import ContributionProfile, ContributionType, Rubric
from paperglean.profile import load_profile
from paperglean.quality import compose
from paperglean.review import quality_review
from paperglean.screen import rubrics
from paperglean.screen.llm import ScreeningError, _instructions, screen_paper
from paperglean.screen.settings import ScreeningSettings
from paperglean.sources import registry as venue_registry
from paperglean.store.db import Database
from paperglean.testing import plugin_scope

FIXTURES = Path(__file__).parent / "fixtures"
PLUGINS = RESOURCES / "plugins"
CHAT_URL = "http://localhost:11434/v1/chat/completions"


def _user_settings(text: str) -> None:
    user_paths().user_settings.write_text(textwrap.dedent(text))


def _plugin_file(name: str, text: str) -> Path:
    directory = shared_paths().plugins
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.py"
    path.write_text(textwrap.dedent(text))
    return directory


def _output(name: str = "matched") -> dict:
    return json.loads((FIXTURES / "screen" / f"{name}.json").read_text())


def _inputs(settings):
    profile = load_profile(FIXTURES / "profile_with_seeds.yaml", settings.gate)
    paper = Paper(
        id=1, norm_title="x", first_seen_at="", updated_at="", status=Status.EMBEDDED, title="Paired prompts",
        abstract="The abstract.", authors=(), bucket=Bucket.ARXIV, paper_date=date(2026, 11, 21),
        url="https://example.test/paper",
    )
    extraction = Extraction(paper_id=1, method=ExtractionMethod.HTML, outline=("Introduction",), intro="Intro.")
    return paper, extraction, profile


STATISTICS = ContributionProfile(
    id="statistics", rubric="ml",
    choice="new statistical methodology or theory is the main contribution.",
    calibration="Calibrate so score 4 = solid work in a top statistics journal.",
    types=(
        ContributionType("Methodology", "estimator, test, or inference procedure.",
                         ("`significance` high: valid under realistic assumptions.",)),
        ContributionType("Method", "a reusable algorithm for statistical computation."),
    ),
    soundness=("asymptotic claims made from simulations alone.",),
)


STATISTICS_PLUGIN = """
from paperglean.plugin import ContributionProfile, ContributionType, register_profile

register_profile(ContributionProfile(
    id="statistics", rubric="ml", choice="new statistical methodology or theory is the main contribution.",
    calibration="Calibrate so score 4 = solid work in a top statistics journal.",
    types=(ContributionType("Methodology", "estimator, test, or inference procedure."),),
))
"""


class FakeBackend:
    """An in-memory backend: answers from a list of results or errors and records requests."""

    def __init__(self, answers):
        self.answers = iter(answers)
        self.requests: list[LLMRequest] = []
        self.closed = False

    def complete(self, request):
        self.requests.append(request)
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        return LLMResult(answer, Usage(10, 4, 3))

    def close(self):
        self.closed = True


@pytest.fixture
def fake_backend():
    holder = {}

    def register(answers):
        holder["client"] = FakeBackend(answers)
        if backends.get("fake_llm") is None:
            backends.register(backends.LLMBackend(name="fake_llm", factory=lambda ctx: holder["client"],
                                                  needs_api_key=False))
        return holder["client"]

    return register


def _settings_for(monkeypatch, backend="openai_responses", **screening):
    monkeypatch.setenv("LLM_MODEL", "offline-model")
    settings = load_settings()
    return replace(settings, llm=replace(settings.llm, backend=backend),
                   screening=ScreeningSettings(**{"rubric": "ml", **screening}))


# Registry and settings


def test_builtin_backend_and_rubric_are_the_defaults():
    settings = load_settings()
    assert backends.names() == ["openai_responses"]
    assert (settings.llm.backend, settings.llm.options) == ("openai_responses", {})
    assert settings.screening == ScreeningSettings(rubric="ml", profiles=())
    assert rubrics.names() == ["ml"] and [item.id for item in rubrics.get("ml").profiles] == ["ml", "ai4bio"]
    assert rubrics.added_profiles("ml") == []


def test_settings_without_new_blocks_keep_working(tmp_path):
    defaults = yaml.safe_load((RESOURCES / "settings.yaml").read_text())
    del defaults["screening"]
    del defaults["llm"]["backend"], defaults["llm"]["options"]
    path = tmp_path / "old.yaml"
    path.write_text(yaml.safe_dump(defaults))
    with pytest.raises(ConfigError, match=r"llm\.backend must be one of openai_responses \(got None\)"):
        load_settings(path)  # the bundled file always supplies them; a user file merges over it
    _user_settings("llm:\n  reasoning: {effort: medium}\n")
    settings = load_settings()
    assert (settings.llm.backend, settings.llm.reasoning.effort, settings.screening.rubric) == (
        "openai_responses", "medium", "ml",
    )


@pytest.mark.parametrize(("text", "message"), [
    ("llm:\n  backend: anthropic\n", r"llm\.backend must be one of openai_responses \(got 'anthropic'\)"),
    ("llm:\n  options:\n    other: {}\n",
     r"Unknown LLM backend in llm\.options: 'other' \(registered: openai_responses\)"),
    ("llm:\n  options:\n    openai_responses: {timeout: 3}\n", r"llm\.options\.openai_responses: openai_responses "
                                                                r"accepts no options"),
    ("screening:\n  rubric: physics\n", r"screening\.rubric must be one of ml \(got 'physics'\)"),
    ("screening:\n  profiles: [statistics]\n", r"screening\.profiles: unknown profile 'statistics' for rubric ml "
                                               r"\(registered: none\)"),
    ("screening:\n  profiles: [ai4bio]\n", r"profile 'ai4bio' is listed twice or is already part of rubric ml"),
    ("screening:\n  profiles: [ml]\n", r"profile 'ml' is listed twice or is already part of rubric ml"),
    ("screening:\n  profiles: statistics\n", r"screening\.profiles must be a list of strings"),
    ("screening:\n  profile: [statistics]\n", r"screening contains unknown parameters: profile"),
])
def test_invalid_llm_and_screening_settings_are_rejected(text, message):
    _user_settings(text)
    with pytest.raises(ConfigError, match=message):
        load_settings()


def test_unknown_profile_names_failed_plugins_and_registered_ids():
    venue_registry.load_plugins(_plugin_file("broken", "raise ImportError('no module named sciprofile')\n"))
    _user_settings("screening:\n  profiles: [statistics]\n")
    with pytest.raises(ConfigError, match=r"\(registered: none\) \(plugins failed to load: broken\.py: ImportError"):
        load_settings()


def test_a_profile_plugin_is_enabled_by_copying_and_selecting_it():
    directory = shared_paths().plugins
    directory.mkdir(parents=True)
    (directory / "statistics.py").write_text(STATISTICS_PLUGIN)
    assert venue_registry.load_plugins(directory) == []
    _user_settings("screening:\n  profiles: [statistics]\n")
    settings = load_settings()
    assert settings.screening == ScreeningSettings(rubric="ml", profiles=("statistics",))
    added = rubrics.added_profiles("ml")
    assert [item.id for item in added] == ["statistics"] and added[0].origin.endswith("statistics.py")


def test_register_rejects_duplicates_and_malformed_entries():
    with pytest.raises(ValueError, match="already registered"):
        backends.register(backends.LLMBackend(name="openai_responses", factory=lambda ctx: None))
    with pytest.raises(ValueError, match="Invalid LLM backend name"):
        backends.register(backends.LLMBackend(name="Chat-API", factory=lambda ctx: None))
    with pytest.raises(ValueError, match="already part of rubric ml"):
        rubrics.register_profile(replace(STATISTICS, id="ml"))
    with pytest.raises(ValueError, match="lists a contribution type twice"):
        rubrics.register_profile(replace(STATISTICS, types=STATISTICS.types[:1] * 2))
    with pytest.raises(ValueError, match="must be one line"):
        rubrics.register_profile(replace(STATISTICS, choice="two\nlines"))
    rubrics.register_profile(STATISTICS)
    with pytest.raises(ValueError, match="already registered"):
        rubrics.register_profile(STATISTICS)


# Profiles and rubrics


def test_a_profile_plugin_extends_the_ml_prompt_without_copying_it(monkeypatch):
    settings = _settings_for(monkeypatch)
    paper, extraction, profile = _inputs(settings)
    rubrics.register_profile(STATISTICS)
    active = rubrics.select("ml", ["statistics"])
    text = _instructions(profile, active)
    assert "- `ml`: general method" in text
    # A profile without card rules of its own writes the card text by the first offered profile's.
    assert "\n\nCard rules for `statistics`: those for `ml`.\n\n- `gist`: " in text
    assert ("- `statistics`: new statistical methodology or theory is the main contribution.\n\n"
            "**classification:**") in text
    assert "  - (`statistics`) asymptotic claims made from simulations alone.\n  Rate `major_concerns`" in text
    assert text.index("## ml\n") < text.index("## statistics\nCalibrate so score 4 = solid work") < text.index(
        "# Researcher's quality preferences") < text.index("## statistics\nPrefer:\n(none)")
    assert "- **Methodology:** estimator, test, or inference procedure.\n  - `significance` high: valid" in text
    schema = active.schema()
    assert schema["properties"]["profile"]["enum"] == ["ml", "ai4bio", "statistics"]
    # A type may appear in several profiles; the enum lists it once and validation checks the pairing.
    assert schema["properties"]["classification"]["enum"][-1] == "Methodology"
    assert schema["properties"]["classification"]["enum"].count("Method") == 1
    assert active.types["statistics"] == ("Methodology", "Method")


def test_a_whole_rubric_plugin_must_keep_the_fields_paperglean_reads():
    template = "Rate it.\n{profile choices}\n{contribution types}\n{negative_constraints}\n"
    schema = json.loads((RESOURCES / "screen.schema.json").read_text())
    own = replace(STATISTICS, id="stats_core", rubric="stats")
    with pytest.raises(ValueError, match="unknown placeholders: venue"):
        rubrics.register_rubric(Rubric(name="stats", template=template + "{venue}", schema=schema, profiles=(own,)))
    with pytest.raises(ValueError, match=r"needs \{contribution types\}"):
        rubrics.register_rubric(Rubric(name="stats", template="{profile choices}", schema=schema, profiles=(own,)))
    broken = json.loads(json.dumps(schema))
    broken["properties"]["summary"]["required"].remove("gist")
    with pytest.raises(ValueError, match=r"schema must require summary\.gist"):
        rubrics.register_rubric(Rubric(name="stats", template=template, schema=broken, profiles=(own,)))
    calls = []
    rubric = plugin.register_rubric(Rubric(
        name="stats", template=template, schema=schema, profiles=(own,), validate=lambda *args: calls.append(args),
    ))
    assert rubric.origin.endswith("test_llm_rubrics.py") and rubric.profiles[0].origin == rubric.origin
    active = rubrics.select("stats")
    assert active.render({"negative_constraints": "(none)"}) == (
        "Rate it.\n- `stats_core`: new statistical methodology or theory is the main contribution.\n"
        "## stats_core\nCalibrate so score 4 = solid work in a top statistics journal.\n"
        "- **Methodology:** estimator, test, or inference procedure.\n"
        "  - `significance` high: valid under realistic assumptions.\n"
        "- **Method:** a reusable algorithm for statistical computation.\n(none)\n"
    )


def test_screening_uses_the_selected_rubric_and_runs_its_checks(monkeypatch, fake_backend):
    seen = []

    def no_fives(output, paper, profile):
        seen.append(paper.id)
        if output["quality"]["originality"]["rating"] == 5:
            raise ValueError("no fives")

    schema = json.loads((RESOURCES / "screen.schema.json").read_text())
    rubrics.register_rubric(Rubric(
        name="strict", template=(RESOURCES / "screen.md").read_text(), schema=schema,
        profiles=(replace(rubrics.get("ml").profiles[0], id="strict_ml", rubric="strict"),), validate=no_fives,
    ))
    settings = _settings_for(monkeypatch, backend="fake_llm", rubric="strict")
    output = {**_output(), "profile": "strict_ml"}
    five = json.loads(json.dumps(output))
    five["quality"]["originality"]["rating"] = 5
    client = fake_backend([five, output])
    paper, extraction, profile = _inputs(settings)
    # Preferences are kept per offered profile; this rubric offers only `strict_ml`.
    profile = replace(profile, quality_preferences={"strict_ml": profile.preferences_for("ml")})
    screening = screen_paper(paper, extraction, profile, settings)
    assert seen == [1, 1] and screening.calls == 2 and screening.output["profile"] == "strict_ml"
    assert client.requests[0].schema["properties"]["profile"]["enum"] == ["strict_ml"]


# Backend contract in screening


def test_plugin_backend_errors_and_usage_reach_screening(monkeypatch, fake_backend):
    settings = _settings_for(monkeypatch, backend="fake_llm")
    client = fake_backend([LLMOutputError("response status is incomplete", usage=Usage(7, 0, 2)), _output()])
    screening = screen_paper(*_inputs(settings), settings)
    assert client.closed and len(client.requests) == 2
    request = client.requests[0]
    assert (request.name, request.effort, request.max_output_tokens) == ("paper_screening", "high", None)
    assert (screening.tokens_in, screening.tokens_cached, screening.tokens_out) == (17, 4, 5)
    assert screening.first_usage == (7, 0, 2)

    fake_backend([LLMError("HTTP 503", transient=True, status_code=503)])
    with pytest.raises(ScreeningError, match=r"screening failed: HTTP 503 \(HTTP 503\)") as raised:
        screen_paper(*_inputs(settings), settings)
    assert raised.value.transient and raised.value.calls == 1

    fake_backend([LLMError("HTTP 400", status_code=400), _output()])
    with pytest.raises(ScreeningError) as raised:
        screen_paper(*_inputs(settings), settings)
    assert not raised.value.transient and raised.value.calls == 1, "refused requests are not retried"


def test_missing_key_is_a_permanent_screening_error(monkeypatch):
    settings = replace(_settings_for(monkeypatch), env={})
    with pytest.raises(ScreeningError, match="^Missing LLM_API_KEY$") as raised:
        screen_paper(*_inputs(settings), settings)
    assert not raised.value.transient and raised.value.calls == 0


# The example Chat Completions backend


def _chat_reply(content, finish_reason="stop", usage=None):
    return {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
            "usage": usage or {"prompt_tokens": 12, "completion_tokens": 5,
                               "prompt_tokens_details": {"cached_tokens": 4}}}


def test_example_backend_speaks_chat_completions(monkeypatch):
    with plugin_scope() as scope:
        scope.load(PLUGINS / "example_llm_backend.py")
        _user_settings("llm:\n  backend: chat_completions\n  options:\n    chat_completions:\n"
                       "      send_reasoning_effort: true\n      extra_body: {temperature: 0}\n")
        monkeypatch.setenv("LLM_MODEL", "qwen3")
        monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
        settings = load_settings()
        assert settings.llm.options == {"send_reasoning_effort": True, "timeout": 180.0,
                                           "extra_body": {"temperature": 0}}
        with respx.mock:
            route = respx.post(CHAT_URL).mock(side_effect=[
                httpx.Response(200, json=_chat_reply(json.dumps(_output()))),
                httpx.Response(200, json=_chat_reply("{", finish_reason="length")),
                httpx.Response(429),
                httpx.Response(401),
            ])
            with open_llm(settings) as session:
                request = LLMRequest(name="paper_screening", instructions="Rules.", input="<paper>", schema={"a": 1},
                                     effort="low")
                result = session.complete(request)
                assert result.output == _output() and result.usage == Usage(12, 4, 5)
                with pytest.raises(LLMOutputError, match="generation stopped: length") as raised:
                    session.complete(request)
                assert raised.value.usage == Usage(12, 4, 5)
                with pytest.raises(LLMError) as raised:
                    session.complete(request)
                assert raised.value.transient and raised.value.status_code == 429
                with pytest.raises(LLMError) as raised:
                    session.complete(request)
                assert not raised.value.transient and raised.value.status_code == 401
        sent = route.calls[0].request
        assert "authorization" not in sent.headers
        assert json.loads(sent.content) == {
            "temperature": 0, "model": "qwen3",
            "messages": [{"role": "system", "content": "Rules."}, {"role": "user", "content": "<paper>"}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "paper_screening", "strict": True, "schema": {"a": 1}}},
            "reasoning_effort": "low",
        }

        _user_settings("llm:\n  backend: chat_completions\n  options:\n    chat_completions: {extra_body: {model: x}}\n")
        with pytest.raises(ConfigError, match=r"llm\.options\.chat_completions: extra_body must be a mapping without"):
            load_settings()
    assert backends.get("chat_completions") is None


def test_example_backend_needs_a_key_only_for_the_default_endpoint(monkeypatch):
    with plugin_scope() as scope:
        scope.load(PLUGINS / "example_llm_backend.py")
        _user_settings("llm:\n  backend: chat_completions\n")
        monkeypatch.setenv("LLM_MODEL", "gpt-x")
        with pytest.raises(LLMError, match="^Missing LLM_API_KEY$"):
            open_llm(load_settings())


def test_http_errors_are_classified():
    request = httpx.Request("POST", "https://llm.example.org")
    for exc, transient in (
        (httpx.ConnectTimeout("slow", request=request), True),
        (httpx.HTTPStatusError("x", request=request, response=httpx.Response(408, request=request)), True),
        (httpx.HTTPStatusError("x", request=request, response=httpx.Response(502, request=request)), True),
        (httpx.HTTPStatusError("x", request=request, response=httpx.Response(422, request=request)), False),
    ):
        assert LLMError.from_http(exc).transient is transient


# Plugin records


def test_plugin_registrations_are_recorded_rolled_back_and_scoped(tmp_path):
    good = tmp_path / "good_llm.py"
    good.write_text(textwrap.dedent("""\
        from paperglean.plugin import ContributionProfile, ContributionType, llm_backend, register_profile

        @llm_backend("bedrock_like", env=("BEDROCK_LIKE_REGION",))
        def create(ctx):
            raise NotImplementedError

        register_profile(ContributionProfile(id="robotics", choice="a robot is central.", calibration="Score 4 = solid.",
                                             types=(ContributionType("System", "a working robot."),)))
    """))
    broken = tmp_path / "broken_llm.py"
    broken.write_text(textwrap.dedent("""\
        from paperglean.plugin import ContributionProfile, ContributionType, llm_backend, register_profile

        @llm_backend("half_done")
        def create(ctx):
            raise NotImplementedError

        register_profile(ContributionProfile(id="half_profile", choice="x.", calibration="y.",
                                             types=(ContributionType("Z", "z."),)))
        raise RuntimeError("boom")
    """))
    with plugin_scope() as scope:
        scope.load(good)
        record = plugins.registration(backends.KIND, "bedrock_like")
        assert record.origin == str(good) and record.env == ("BEDROCK_LIKE_REGION",)
        assert "BEDROCK_LIKE_REGION" in plugins.declared_env()
        assert plugins.registration(rubrics.PROFILE_KIND, "robotics").origin == str(good)
        assert rubrics.added_profiles("ml")[0].origin == str(good)
        with pytest.raises(RuntimeError, match="boom"):
            scope.load(broken)
        assert backends.get("half_done") is None and "half_profile" not in rubrics._profiles
        assert plugins.registration(rubrics.PROFILE_KIND, "half_profile") is None
    assert backends.get("bedrock_like") is None and rubrics.added_profiles("ml") == []
    assert plugins.registration(backends.KIND, "bedrock_like") is None


def test_llm_error_signature_is_stable():
    """LLMError is not a dataclass, so the API snapshot does not cover it."""
    assert list(inspect.signature(plugin.LLMError).parameters) == ["message", "transient", "status_code", "usage"]
    assert issubclass(plugin.LLMOutputError, plugin.LLMError)


# Check


def test_check_names_backend_rubric_and_their_origins(monkeypatch, capsys):
    venue_registry.load_plugins(PLUGINS)
    _user_settings("llm:\n  backend: chat_completions\n")
    monkeypatch.setenv("LLM_MODEL", "qwen3")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    for probe in ("_embedding", "_openreview"):
        monkeypatch.setattr(check, probe, lambda *_: "Reachable")
    monkeypatch.setattr(check, "schedule_action", lambda *_, **__: {"registered": False})
    paths = user_paths()
    raw = yaml.safe_load((FIXTURES / "profile_with_seeds.yaml").read_text())
    raw["topics"] = []
    paths.profile.write_text(yaml.safe_dump(raw))
    with respx.mock, Database(":memory:") as db:
        route = respx.post(CHAT_URL).respond(json=_chat_reply('{"reply": "OK"}'))
        check.run_check(db, load_settings(), paths, REPO_ROOT)
    output = capsys.readouterr().out
    assert "PASS LLM_API_KEY — not set (optional for chat_completions)" in output
    assert ("PASS LLM backend — chat_completions (example_llm_backend.py), model qwen3; plugin backends: "
            "chat_completions (example_llm_backend.py)") in output
    assert "PASS Rubric — ml (built-in), profiles ml (built-in), ai4bio (built-in)" in output
    assert "PASS LLM endpoint — Structured reply received through chat_completions" in output
    body = json.loads(route.calls[0].request.content)
    assert body["response_format"]["json_schema"]["name"] == "connectivity_check"


def test_check_endpoint_goes_through_the_backend(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "gpt-x")
    settings = replace(load_settings(), env={"LLM_API_KEY": "offline"})

    class Failing:
        def __init__(self, **_):
            self.responses = self

        def create(self, **request):
            assert request["text"]["format"]["name"] == "connectivity_check"
            assert "max_output_tokens" not in request
            request = httpx.Request("POST", "https://api.openai.com/v1/responses")
            raise AuthenticationError("bad key", response=httpx.Response(401, request=request), body=None)

        def close(self):
            pass

    monkeypatch.setattr("paperglean.llm.openai_responses.OpenAI", Failing)
    with pytest.raises(LLMError, match="^AuthenticationError$") as raised:
        check._llm(settings)
    assert raised.value.status_code == 401 and not raised.value.transient


# Stored screenings


def test_stored_screenings_of_profiles_no_longer_selected_keep_counting():
    settings = load_settings()
    assert settings.screening.profiles == ()
    profile = load_profile(FIXTURES / "profile_with_seeds.yaml", settings.gate)
    with Database(":memory:") as db:
        for index, (name, user_quality) in enumerate((("matched", 4), ("suggested", 2)), start=1):
            paper_id = db.upsert_paper(SourceRecord(
                title=f"Paper {index}", abstract="A", authors=(), paper_date=date(2026, 11, 20), bucket=Bucket.ARXIV,
                source="arxiv", source_id=str(index), url=f"https://example.test/{index}",
            ))
            output = _output(name)
            if name == "suggested":  # screened under a plugin profile that is no longer installed
                output = {**output, "profile": "statistics", "classification": "Methodology"}
            db.conn.execute(
                """INSERT INTO screenings (paper_id, run_date, path, queue, llm_model, profile_hash, output_json,
                                           quality, topic_id, passed, card_no)
                   VALUES (?, '2026-11-21', 'interest', 'interest.arxiv', 'm', 'h', ?, ?, NULL, 1, ?)""",
                (paper_id, json.dumps(output), compose(output).value, index),
            )
            write_feedback(db, f"2026-11-21/{index}", quality=user_quality)
        report = quality_review(db, settings, profile)
    agreement = report["agreement"]
    assert agreement["overall"]["count"] == 2
    assert set(agreement["by_profile"]) == {"ml", "statistics"}
    assert set(agreement["by_classification"]) == {"Method", "Methodology"}
