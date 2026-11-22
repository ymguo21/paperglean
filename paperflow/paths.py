"""Locate bundled resources and files in the user directory."""

import os
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESOURCES = files("paperflow") / "resources"


@dataclass(frozen=True)
class UserPaths:
    directory: Path

    @property
    def env_file(self) -> Path:
        return self.directory / ".env"

    @property
    def profile(self) -> Path:
        return self.directory / "profile.yaml"

    @property
    def profile_example(self) -> Path:
        return self.directory / "profile.example.yaml"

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
        return self.data_dir / "paperflow.sqlite3"

    @property
    def gate_dir(self) -> Path:
        return self.data_dir / "gate"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def openreview_token(self) -> Path:
        return self.data_dir / "openreview_token.json"


def user_paths() -> UserPaths:
    override = os.environ.get("PAPERFLOW_USER_DIR")
    return UserPaths(REPO_ROOT / "user" if override is None else Path(override).expanduser().resolve())
