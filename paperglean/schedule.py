"""Render and manage a daily systemd user timer or macOS LaunchAgent."""

import os
import platform
import shlex
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path
from string import Template
from xml.sax.saxutils import escape

from paperglean.paths import RESOURCES, UserPaths
from paperglean.profile import Schedule


def _label(root: Path, user_id: str) -> str:
    return f"org.paperglean.daily.{sha256(os.fsencode(root)).hexdigest()[:12]}.{user_id}"


def render_units(
    system: str, root: Path, schedule: Schedule, uv: str, *, paths: UserPaths,
) -> dict[str, str]:
    logs = paths.logs_dir
    stdout, stderr = str(logs / "daily.log"), str(logs / "daily.err.log")
    values = {"daily_at": schedule.daily_at, "timezone": schedule.timezone}

    def render(filename: str, **fields: str) -> str:
        template = Template((RESOURCES / "deploy" / filename).read_text(encoding="utf-8"))
        return template.substitute(fields)

    if system == "Linux":
        if any(character in value for value in (str(root), str(paths.home), uv) for character in "\r\n"):
            raise ValueError("Scheduler paths must not contain line breaks")
        executable = '"' + uv.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%") + '"'
        home = str(paths.home).replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
        return {
            f"paperglean-{paths.user_id}.service": render(
                "paperglean.service", root=str(root).replace("%", "%%"), uv=executable.replace("$", "$$"),
                stdout=stdout.replace("%", "%%"), stderr=stderr.replace("%", "%%"),
                home=home, user_id=paths.user_id,
            ),
            f"paperglean-{paths.user_id}.timer": render("paperglean.timer", **values),
        }
    if system == "Darwin":
        label = _label(root, paths.user_id)
        now = f'$(TZ={shlex.quote(schedule.timezone)} /bin/date +%H:%M)'
        path = f"{Path(uv).parent}:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        command = (
            f'if [ "{now}" = {shlex.quote(schedule.daily_at)} ]; then '
            f"export PATH={shlex.quote(path)}; "
            f"exec {shlex.quote(uv)} run paperglean --user {paths.user_id} daily; fi"
        )
        return {f"{label}.plist": render(
            "paperglean.launchagent.plist", label=label, root=escape(str(root)),
            command=escape(command), stdout=escape(stdout), stderr=escape(stderr),
            home=escape(str(paths.home)),
        )}
    raise ValueError(f"Scheduling is unsupported on {system}")


def _command(*args: str, required: bool = True) -> bool:
    result = subprocess.run(args, capture_output=True, text=True, timeout=30)
    if required and result.returncode:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"
        raise RuntimeError(detail)
    return result.returncode == 0


def schedule_action(
    action: str, root: Path, schedule: Schedule | None = None, *,
    paths: UserPaths, system: str | None = None,
) -> dict:
    system = system or platform.system()
    root = root.resolve()
    if system == "Darwin":
        directory = Path.home() / "Library" / "LaunchAgents"
        label = _label(root, paths.user_id)
        target = f"gui/{os.getuid()}"
        service = f"{target}/{label}"
        unit_path = directory / f"{label}.plist"
        running = _command("launchctl", "print", service, required=False)
        if action in ("install", "remove") and running:
            _command("launchctl", "bootout", service)
        if action == "install":
            _install_units(system, root, schedule, directory, paths)
            _command("launchctl", "bootstrap", target, str(unit_path))
        elif action == "remove":
            unit_path.unlink(missing_ok=True)
        running = _command("launchctl", "print", service, required=False)
    elif system == "Linux":
        directory = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "systemd" / "user"
        timer = f"paperglean-{paths.user_id}.timer"
        unit_path = directory / timer
        if action == "install":
            _install_units(system, root, schedule, directory, paths)
            _command("systemctl", "--user", "daemon-reload")
            _command("systemctl", "--user", "enable", "--now", timer)
            _command("systemctl", "--user", "restart", timer)
        elif action == "remove" and unit_path.exists():
            _command("systemctl", "--user", "disable", "--now", timer)
            unit_path.unlink(missing_ok=True)
            unit_path.with_suffix(".service").unlink(missing_ok=True)
            _command("systemctl", "--user", "daemon-reload")
        running = _command("systemctl", "--user", "is-active", timer, required=False)
    else:
        raise ValueError(f"Scheduling is unsupported on {system}")
    return {"registered": running and unit_path.exists(), "unit": str(unit_path),
            "daily_at": schedule.daily_at if schedule else None,
            "timezone": schedule.timezone if schedule else None}


def _install_units(
    system: str, root: Path, schedule: Schedule | None, directory: Path, paths: UserPaths,
) -> None:
    if schedule is None:
        raise ValueError("A valid profile schedule is required")
    if not (uv := shutil.which("uv")):
        raise RuntimeError("uv is missing from PATH")
    units = render_units(system, root, schedule, uv, paths=paths)
    paths.logs_dir.mkdir(parents=True, exist_ok=True)
    directory.mkdir(parents=True, exist_ok=True)
    for filename, text in units.items():
        (directory / filename).write_text(text, encoding="utf-8")
