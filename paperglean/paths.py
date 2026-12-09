"""Locate bundled resources, shared files, and per-user files."""

import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from paperglean.papers.locks import lock_directory  # noqa: F401  (re-exported)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESOURCES = files("paperglean") / "resources"
_USER_ID = re.compile(r"[a-z0-9][a-z0-9_-]*")
TOPIC_THEMES_FILE = "topic-themes.json"


@dataclass(frozen=True)
class SharedPaths:
    directory: Path

    @property
    def env_file(self) -> Path:
        return self.directory / ".env"

    @property
    def openreview_token(self) -> Path:
        return self.directory / "openreview_token.json"

    @property
    def embeddings(self) -> Path:
        return self.directory / "embeddings.sqlite3"

    @property
    def venue_records(self) -> Path:
        return self.directory / "venues.sqlite3"

    @property
    def plugins(self) -> Path:
        """Python files that register venues, imported before settings load."""
        return self.directory / "plugins"


@dataclass(frozen=True)
class UserPaths:
    home: Path
    user_id: str

    @property
    def directory(self) -> Path:
        return self.home / self.user_id

    @property
    def profile(self) -> Path:
        return self.directory / "profile.yaml"

    @property
    def user_settings(self) -> Path:
        return self.directory / "settings.yaml"

    @property
    def seed_proposals(self) -> Path:
        return self.directory / "seed-proposals"

    @property
    def data_dir(self) -> Path:
        return self.directory / "data"

    @property
    def db(self) -> Path:
        return self.data_dir / "paperglean.sqlite3"

    @property
    def gate_dir(self) -> Path:
        return self.data_dir / "gate"

    @property
    def interest_model(self) -> Path:
        """The Interest validation report, refreshed each run."""
        return self.data_dir / "interest.json"

    @property
    def topic_themes(self) -> Path:
        """Topic themes `paperglean discover` drafted from engaged cards outside the topics, and their key."""
        return self.data_dir / TOPIC_THEMES_FILE

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"


_active_user: ContextVar[UserPaths | None] = ContextVar("paperglean_user", default=None)


@contextmanager
def use_user(paths: UserPaths | None) -> Iterator[None]:
    """Bind the CLI's resolved reader for calls that do not pass one explicitly."""
    token = _active_user.set(paths)
    try:
        yield
    finally:
        _active_user.reset(token)


def selected_user_id() -> str | None:
    active = _active_user.get()
    return active.user_id if active is not None else os.environ.get("PAPERGLEAN_USER")


def paperglean_home() -> Path:
    override = os.environ.get("PAPERGLEAN_HOME")
    return REPO_ROOT / "user" if override is None else Path(override).expanduser().resolve()


def shared_paths() -> SharedPaths:
    return SharedPaths(paperglean_home() / "shared")


def validate_user_id(user_id: str) -> None:
    if user_id == "shared":
        raise ValueError("The PaperGlean user id 'shared' is reserved")
    if not _USER_ID.fullmatch(user_id):
        raise ValueError(f"Invalid PaperGlean user id {user_id!r}. Use [a-z0-9][a-z0-9_-]*")


def user_ids(home: Path) -> list[str]:
    if not home.exists():
        return []
    return sorted(
        path.name for path in home.iterdir()
        if path.name != "shared" and _USER_ID.fullmatch(path.name) and path.is_dir()
    )


def user_paths(user_id: str | None = None) -> UserPaths:
    active = _active_user.get()
    if active is not None and (user_id is None or user_id == active.user_id):
        return active
    home = paperglean_home()
    ids = user_ids(home)
    selected = os.environ.get("PAPERGLEAN_USER") if user_id is None else user_id
    if selected is not None:
        validate_user_id(selected)
        if selected in ids:
            return UserPaths(home, selected)
        detail = f"PaperGlean user {selected!r} does not exist"
    elif len(ids) == 1:
        return UserPaths(home, ids[0])
    else:
        detail = "Select a PaperGlean user"
    existing = ", ".join(ids) or "(none)"
    raise ValueError(f"{detail}. Existing users: {existing}. Pass --user <id>")
