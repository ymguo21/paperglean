"""Create and list user directories."""

from pathlib import Path
from tempfile import TemporaryDirectory

from paperglean.config import load_web_port
from paperglean.paths import UserPaths, lock_directory, paperglean_home, user_ids, validate_user_id


def list_users() -> list[dict]:
    home = paperglean_home()
    users = []
    for user_id in user_ids(home):
        paths = UserPaths(home, user_id)
        users.append({
            "id": user_id, "port": load_web_port(paths), "has_profile": paths.profile.is_file(),
        })
    return users


def add_user(user_id: str) -> dict:
    validate_user_id(user_id)
    home = paperglean_home()
    home.mkdir(parents=True, exist_ok=True)
    paths = UserPaths(home, user_id)
    with lock_directory(home):
        if paths.directory.exists():
            raise ValueError(f"PaperGlean user {user_id!r} already exists")
        used_ports = {user["port"] for user in list_users()}
        port = next((port for port in range(load_web_port(), 65536) if port not in used_ports), None)
        if port is None:
            raise ValueError("No PaperGlean web ports are available")
        with TemporaryDirectory(prefix=".paperglean-user-", dir=home) as directory:
            pending = Path(directory)
            (pending / paths.user_settings.name).write_text(f"web:\n  port: {port}\n", encoding="utf-8")
            pending.rename(paths.directory)
    return {"directory": str(paths.directory), "port": port}
