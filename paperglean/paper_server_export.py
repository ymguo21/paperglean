"""Export the paper tools as paper-server: a standalone project an agent can deploy on a server.

The export copies `paperglean/papers/` verbatim as `paper_server/`, pins the few third-party
distributions it imports to the versions PaperGlean uses, and adds the deployment guide and
templates from `resources/paper_server/`. Re-exporting replaces code and guides and keeps `.env`
and `state/`.
"""

import json
import shutil
import subprocess
import tomllib
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from paperglean.paths import REPO_ROOT, RESOURCES

PACKAGE_SOURCE = Path(__file__).resolve().parent / "papers"
PACKAGE_NAME = "paper_server"
# Top-level modules the paper tools import, and the distribution that provides each.
DISTRIBUTIONS = {
    "anyio": "anyio",
    "dotenv": "python-dotenv",
    "httpx": "httpx",
    "liteparse": "liteparse",
    "lxml": "lxml",
    "markdown_it": "markdown-it-py",
    "mcp": "mcp",
    "mcp_types": "mcp",
    "pydantic": "pydantic",
}
_TEMPLATES = {
    "deployment-guide.md": "AGENTS.md",
    "README.md": "README.md",
    "env.example": ".env.example",
    "gitignore": ".gitignore",
    "paper-server.service": "deploy/paper-server.service",
}
_REPLACED = [PACKAGE_NAME, "deploy", "pyproject.toml", "uv.lock", "AGENTS.md", "CLAUDE.md", "README.md",
             ".env.example", ".gitignore", "LICENSE", "EXPORT.json"]


def _locked_versions() -> dict[str, str]:
    """Versions from PaperGlean's uv.lock, falling back to the installed distributions."""
    versions = {}
    lock = REPO_ROOT / "uv.lock"
    if lock.is_file():
        for package in tomllib.loads(lock.read_text(encoding="utf-8")).get("package", []):
            versions[package["name"]] = package["version"]
    for name in set(DISTRIBUTIONS.values()) - versions.keys():
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return versions


def _source_version() -> tuple[str, str]:
    version = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"] \
        if (REPO_ROOT / "pyproject.toml").is_file() else metadata.version("paperglean")
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "paperglean/papers"], cwd=REPO_ROOT,
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit, dirty = "", ""
    return version, f"{commit}{'-dirty' if dirty else ''}" if commit else "unknown"


def _pyproject(version: str, commit: str, versions: dict[str, str]) -> str:
    requirements = []
    for name in sorted(set(DISTRIBUTIONS.values())):
        requirements.append(f'    "{name}=={versions[name]}",' if name in versions else f'    "{name}",')
    local = "".join(char for char in commit if char.isalnum()) or "unknown"
    return f'''[project]
name = "paper-server"
version = "{version}+g{local}"
description = "MCP server for finding and reading research papers, exported from PaperGlean"
requires-python = ">=3.12,<3.13"
license = "MIT"
license-files = ["LICENSE"]
dependencies = [
{chr(10).join(requirements)}
]

[project.scripts]
paper-server = "{PACKAGE_NAME}.standalone:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["{PACKAGE_NAME}"]
'''


def export(target: Path, *, lock: bool = True) -> dict:
    """Write or refresh the paper-server project in `target` and return a summary."""
    target = target.expanduser().resolve()
    if target == REPO_ROOT or target in REPO_ROOT.parents or target.is_relative_to(REPO_ROOT / "paperglean"):
        raise ValueError("Export paper-server to its own directory, outside the PaperGlean package")
    # Re-exporting deletes the files it owns, so only write into an empty directory or an earlier export.
    if target.is_dir() and any(target.iterdir()) and not (target / "EXPORT.json").is_file():
        raise ValueError(f"{target} is not empty and holds no earlier paper-server export; choose a new directory")
    target.mkdir(parents=True, exist_ok=True)
    for name in _REPLACED:
        path = target / name
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)

    package = target / PACKAGE_NAME
    package.mkdir()
    for source in sorted(PACKAGE_SOURCE.glob("*.py")):
        shutil.copy2(source, package / source.name)

    version, commit = _source_version()
    versions = _locked_versions()
    (target / "pyproject.toml").write_text(_pyproject(version, commit, versions), encoding="utf-8")
    templates = RESOURCES / "paper_server"
    for source, destination in _TEMPLATES.items():
        path = target / destination
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(templates.joinpath(source).read_text(encoding="utf-8"), encoding="utf-8")
    (target / "CLAUDE.md").write_text("@AGENTS.md\n", encoding="utf-8")
    license_file = REPO_ROOT / "LICENSE"
    if license_file.is_file():
        shutil.copy2(license_file, target / "LICENSE")
    (target / "state").mkdir(exist_ok=True)

    summary = {
        "directory": str(target),
        "paperglean_version": version,
        "commit": commit,
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "dependencies": {name: versions.get(name) for name in sorted(set(DISTRIBUTIONS.values()))},
    }
    (target / "EXPORT.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    summary["lock"] = "skipped"
    if lock:
        uv = shutil.which("uv")
        if uv is None:
            summary["lock"] = "uv not found; the deploying agent runs `uv sync`"
        else:
            result = subprocess.run([uv, "lock"], cwd=target, capture_output=True, text=True, timeout=600)
            summary["lock"] = "written" if result.returncode == 0 else f"failed: {result.stderr.strip()[-500:]}"
    summary["next_step"] = "Copy the directory to your server, open your coding agent there and say \"Deploy paper-server.\""
    return summary
