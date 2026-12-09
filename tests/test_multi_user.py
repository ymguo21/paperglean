import json
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from paperglean.cli import main
from paperglean.papers import rate as arxiv_rate
from paperglean.paths import REPO_ROOT, shared_paths, user_paths
from paperglean.profile import Schedule
from paperglean.schedule import schedule_action


def test_select_user_from_option_environment_or_only_directory(isolated_home, monkeypatch, capsys):
    monkeypatch.delenv("PAPERGLEAN_USER")
    (isolated_home / "Invalid").mkdir()
    (isolated_home / "_ignored").mkdir()
    (isolated_home / "file").touch()
    assert main(["status"]) == 0
    assert user_paths().db.exists()
    capsys.readouterr()

    bob_dir = isolated_home / "bob-2"
    bob_dir.mkdir()
    assert main(["status"]) == 1
    error = capsys.readouterr().err
    assert "Existing users: alice, bob-2" in error
    assert "Pass --user" in error
    assert not (bob_dir / "data").exists()

    monkeypatch.setenv("PAPERGLEAN_USER", "bob-2")
    assert main(["status"]) == 0
    assert user_paths().db.exists()
    assert user_paths().directory == bob_dir

    monkeypatch.setenv("PAPERGLEAN_USER", "unrecognized")
    assert main(["--user", "alice", "status"]) == 0
    assert main(["status"]) == 1
    error = capsys.readouterr().err
    assert "'unrecognized' does not exist" in error
    assert "Existing users: alice, bob-2" in error


@pytest.mark.parametrize(("value", "message"), [
    ("shared", "reserved"), ("../alice", "Invalid"), ("UPPER", "Invalid"), ("", "Invalid"),
])
def test_reject_invalid_user_ids(value, message, capsys):
    for args in (["--user", value, "status"], ["user", "add", value]):
        assert main(args) == 1
        assert message in capsys.readouterr().err


def test_create_and_list_users_without_a_selection(isolated_home, monkeypatch, capsys):
    user_paths().directory.rmdir()
    monkeypatch.delenv("PAPERGLEAN_USER")
    assert main(["status"]) == 1
    assert "Existing users: (none). Pass --user" in capsys.readouterr().err
    assert main(["user", "list"]) == 0
    assert json.loads(capsys.readouterr().out) == []

    for user_id, expected_port in (("alice", 58371), ("bob", 58372), ("carol_3", 58373)):
        assert main(["user", "add", user_id]) == 0
        assert json.loads(capsys.readouterr().out) == {
            "directory": str(isolated_home / user_id), "port": expected_port,
        }
        assert user_paths(user_id).user_settings.read_text() == f"web:\n  port: {expected_port}\n"
    user_paths("bob").user_settings.write_text("web: {port: 60000}\n")
    user_paths("carol_3").profile.touch()
    assert main(["user", "add", "dave"]) == 0
    assert json.loads(capsys.readouterr().out)["port"] == 58372
    assert main(["user", "list"]) == 0
    assert json.loads(capsys.readouterr().out) == [
        {"id": "alice", "port": 58371, "has_profile": False},
        {"id": "bob", "port": 60000, "has_profile": False},
        {"id": "carol_3", "port": 58373, "has_profile": True},
        {"id": "dave", "port": 58372, "has_profile": False},
    ]
    assert main(["user", "add", "bob"]) == 1
    assert "already exists" in capsys.readouterr().err


@pytest.mark.parametrize("system", ["Darwin", "Linux"])
def test_schedule_actions_only_touch_selected_users_units(system, isolated_home, tmp_path, monkeypatch):
    (isolated_home / "bob").mkdir()
    alice = user_paths("alice")
    bob = user_paths("bob")
    command = Mock(return_value=True)
    monkeypatch.setattr("paperglean.schedule._command", command)
    monkeypatch.setattr("paperglean.schedule.Path.home", lambda: tmp_path / "system")
    monkeypatch.setattr("paperglean.schedule.shutil.which", lambda _: "/usr/bin/uv")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    schedule = Schedule(daily_at="09:00", timezone="America/Los_Angeles")

    alice_unit = Path(schedule_action("install", REPO_ROOT, schedule, system=system, paths=alice)["unit"])
    bob_unit = Path(schedule_action("install", REPO_ROOT, schedule, system=system, paths=bob)["unit"])
    assert alice_unit != bob_unit
    assert alice_unit.exists() and bob_unit.exists()
    assert alice.logs_dir.exists() and bob.logs_dir.exists()
    assert schedule_action("status", REPO_ROOT, system=system, paths=alice)["registered"]
    bob_service = bob_unit.with_suffix(".service") if system == "Linux" else bob_unit
    assert "run paperglean --user bob daily" in bob_service.read_text()
    assert str(bob.home) in bob_service.read_text()

    command.reset_mock()
    assert not schedule_action("remove", REPO_ROOT, system=system, paths=alice)["registered"]
    assert not alice_unit.exists()
    assert bob_unit.exists()
    assert all("bob" not in arg for call in command.call_args_list for arg in call.args)
    if system == "Linux":
        assert not alice_unit.with_suffix(".service").exists()
        assert bob_unit.with_suffix(".service").exists()


def _request_arxiv(start, ready, finished, shared_clock):
    timestamps = []

    def clock():
        timestamp = shared_clock.value
        timestamps.append(timestamp)
        return timestamp

    def sleep(delay):
        with shared_clock.get_lock():
            shared_clock.value += delay

    arxiv_rate.time = SimpleNamespace(time=clock, sleep=sleep)
    ready.put(True)
    if not start.wait(timeout=10):
        raise RuntimeError("Timed out waiting for both arXiv requests")
    arxiv_rate.pace_request("https://export.arxiv.org/api/query")
    finished.put(timestamps[-1])


def test_arxiv_limiter_serializes_two_processes():
    context = get_context("spawn")
    start = context.Event()
    shared_clock = context.Value("d", 100)
    ready, finished = context.Queue(), context.Queue()
    processes = [
        context.Process(target=_request_arxiv, args=(start, ready, finished, shared_clock))
        for _ in range(2)
    ]
    try:
        for process in processes:
            process.start()
        assert ready.get(timeout=10) and ready.get(timeout=10)
        start.set()
        first, second = sorted([finished.get(timeout=10), finished.get(timeout=10)])
        assert second - first == 5
        assert float((shared_paths().directory / "arxiv_api.lock").read_text()) == second + 5
        for process in processes:
            process.join(timeout=5)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        ready.close()
        finished.close()
