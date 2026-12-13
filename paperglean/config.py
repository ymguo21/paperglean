"""Load runtime settings and credentials.

Each part of PaperGlean declares its own settings section (`paperglean.settings.Section`); this
module merges `paperglean/resources/settings.yaml` with the user's `settings.yaml`, loads every
registered section and reads the `.env` variables the sections and plugins declare.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import import_module
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from paperglean.models import DecisionType
from paperglean.papers.config import DEFAULT_PDF, ENV_KEYS, PDFSettings, load_env  # noqa: F401  (re-exported)
from paperglean.paths import RESOURCES, UserPaths, shared_paths, user_paths
from paperglean.settings import ConfigError, merge, read_yaml
from paperglean.settings import registry as sections

if TYPE_CHECKING:
    from paperglean.deep_read_settings import DeepReadSettings
    from paperglean.discovery_settings import DiscoverySettings
    from paperglean.fulltext_settings import FulltextSettings
    from paperglean.embed.settings import EmbeddingSettings
    from paperglean.gate_settings import GateSettings
    from paperglean.interest_settings import InterestSettings
    from paperglean.llm.settings import LLMSettings
    from paperglean.quality.settings import QualitySettings
    from paperglean.screen.settings import ScreeningSettings
    from paperglean.select_settings import SelectSettings
    from paperglean.sources.settings import IngestSettings

__all__ = ["ConfigError", "Settings", "load_openreview_credentials", "load_settings", "load_web_port"]

# The modules that declare the core settings sections, in loading order. They are imported on first
# use because several of their packages import this module. A new core section module goes here.
SECTION_MODULES = (
    "paperglean.sources.settings",
    "paperglean.embed.settings",
    "paperglean.llm.settings",
    "paperglean.gate_settings",
    "paperglean.discovery_settings",
    "paperglean.screen.settings",
    "paperglean.fulltext_settings",
    "paperglean.search_settings",
    "paperglean.web_settings",
    "paperglean.deep_read_settings",
    "paperglean.quality.settings",
    "paperglean.select_settings",
    "paperglean.interest_settings",
)


def load_sections() -> tuple[sections.Section, ...]:
    """Import the core section modules (once) and return every registered section in loading order.

    Core sections follow `SECTION_MODULES` (whatever order the modules were first imported in), each
    module's in registration order; any other section comes after them.
    """
    for module in SECTION_MODULES:
        import_module(module)
    rank = {module: index for index, module in enumerate(SECTION_MODULES)}
    return tuple(sorted(sections.sections(), key=lambda section: rank.get(section.load.__module__, len(rank))))


@dataclass(frozen=True, kw_only=True)
class Settings:
    """Every settings section, by attribute, plus fixed PDF limits, credentials and load warnings."""

    ingest: "IngestSettings"
    sources: dict[str, Mapping[str, Any]]  # validated per-venue options (`sources.<id>`)
    feeds: tuple[str, ...]  # feed ids every daily run collects, in order
    decision_overrides: dict[str, dict[str, DecisionType]]
    try_factor: int
    arxiv_window_days: int
    gate: "GateSettings"
    interest: "InterestSettings"  # what the Interest model learns from the reader's cards
    discovery: "DiscoverySettings"
    embedding: "EmbeddingSettings"
    llm: "LLMSettings"
    screening: "ScreeningSettings"  # selected rubric and extra contribution profiles
    pdf: PDFSettings
    fulltext: "FulltextSettings"  # each route's full-text fetchers (`fulltext.ml`, `fulltext.ai4bio`), `retry_days`
    search_sources: tuple[str, ...]  # `search.sources`
    web_port: int  # `web.port`
    deep_read: "DeepReadSettings"  # skills deep-read conversations use
    quality: "QualitySettings"  # how Quality is composed from sub-scores and calibrated
    select: "SelectSettings"  # how the Interest path picks the next Member to screen
    env: Mapping[str, str] = field(repr=False)
    warnings: tuple[str, ...] = ()  # ignored keys in settings.yaml, reported by `paperglean check`

    @property
    def fetch_routes(self) -> Mapping[str, tuple[str, ...]]:
        """Each full-text route's fetchers, as the paper tools read them (`PaperSettings.fetch_routes`)."""
        return self.fulltext.routes

    def require_llm_model(self) -> str:
        return self.llm.require_model()


def _environment(path: Path, *key_names: str) -> dict[str, str]:
    """Read the named keys, the paper tools' keys and every variable a loaded plugin declares.

    A variable set in the process environment wins over the same name in the .env file.
    """
    return load_env(path, *key_names)


def load_openreview_credentials() -> dict[str, str]:
    return _environment(shared_paths().env_file)


def _user_overrides(paths: UserPaths) -> dict:
    try:
        _, overrides = read_yaml(paths.user_settings)
    except ConfigError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            return {}
        raise
    return overrides


def load_web_port(paths: UserPaths | None = None) -> int:
    from paperglean.web_settings import web_port

    _, raw = read_yaml(RESOURCES / "settings.yaml")
    if paths is not None:
        raw = merge(raw, _user_overrides(paths))
    return web_port(raw.get("web"))


def load_settings(
    path: Traversable | str | None = None, *, dotenv_path: Path | str | None = None,
    credentials: bool = True, paths: UserPaths | None = None, shared_only: bool = False,
) -> Settings:
    """Load bundled defaults and user overrides, with optional provider credentials.

    Load plugins first (`paperglean.sources.registry.load_plugins`): sections check venue,
    provider, backend, rubric and fetcher names against the registries.
    """
    if path is None:
        path = RESOURCES / "settings.yaml"
    elif isinstance(path, str):
        path = Path(path)
    _, raw = read_yaml(path)
    order = load_sections()
    if not shared_only:
        user = paths or user_paths()
        overrides = _user_overrides(user)
        for key, message in sections.retired().items():
            if key in overrides:
                raise ConfigError(message.format(file=user.user_settings))
        raw = merge(raw, overrides)
    values, warnings = sections.load(raw, order)
    env_path = Path(dotenv_path) if dotenv_path is not None else shared_paths().env_file
    env = _environment(env_path, *sections.env_names()) if credentials else {}
    return Settings(**sections.finish(values, env), pdf=DEFAULT_PDF, env=env, warnings=warnings)
