"""The paper tools stay exportable, and the export is a standalone, deployable project."""

import ast
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from paperglean.paper_server_export import DISTRIBUTIONS, PACKAGE_SOURCE, export

STDLIB = sys.stdlib_module_names


def _imports(path: Path) -> list[ast.Import | ast.ImportFrom]:
    return [node for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(node, ast.Import | ast.ImportFrom)]


@pytest.mark.parametrize("path", sorted(PACKAGE_SOURCE.glob("*.py")), ids=lambda path: path.name)
def test_paper_tools_import_only_themselves_the_stdlib_and_listed_distributions(path):
    for node in _imports(path):
        if isinstance(node, ast.ImportFrom) and node.level:
            assert node.level == 1, f"{path.name}: relative imports stay inside the package"
            continue
        names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module]
        for name in names:
            top = name.split(".")[0]
            assert top != "paperglean", f"{path.name} imports {name}; the paper tools must not depend on PaperGlean"
            assert top in STDLIB or top in DISTRIBUTIONS, f"{path.name} imports {top}; add it to DISTRIBUTIONS"


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    target = tmp_path_factory.mktemp("export") / "paper-server"
    summary = export(target, lock=False)
    return target, summary


def test_export_writes_the_project(exported):
    target, summary = exported
    for name in ("AGENTS.md", "CLAUDE.md", "README.md", ".env.example", ".gitignore", "LICENSE", "EXPORT.json",
                 "pyproject.toml", "deploy/paper-server.service", "paper_server/standalone.py",
                 "paper_server/mcp_server.py"):
        assert (target / name).is_file(), name
    assert (target / "CLAUDE.md").read_text() == "@AGENTS.md\n"
    assert {path.name for path in (target / "paper_server").glob("*.py")} == {path.name for path in PACKAGE_SOURCE.glob("*.py")}
    assert summary["lock"] == "skipped"
    assert json.loads((target / "EXPORT.json").read_text())["commit"] == summary["commit"]


def test_export_carries_both_routes_and_the_ncbi_key(exported):
    from paperglean.papers.config import DEFAULT_FETCH_ROUTES

    target, _ = exported
    env = (target / ".env.example").read_text()
    for route, order in DEFAULT_FETCH_ROUTES.items():
        assert f"# PAPER_FETCH_ORDER_{route.upper()}={','.join(order)}\n" in env
    assert "NCBI_API_KEY=\n" in env and "PAPER_FETCH_ORDER=" not in env
    assert {"pmc.py", "pubmed.py", "jats.py"} <= {path.name for path in (target / "paper_server").glob("*.py")}
    assert "--route ai4bio" in (target / "AGENTS.md").read_text()


def test_export_pins_every_distribution_and_names_the_entry_point(exported):
    target, _ = exported
    project = tomllib.loads((target / "pyproject.toml").read_text())["project"]
    pinned = {requirement.split("==")[0]: requirement for requirement in project["dependencies"]}
    assert set(pinned) == set(DISTRIBUTIONS.values())
    assert all("==" in requirement for requirement in pinned.values())
    assert project["scripts"] == {"paper-server": "paper_server.standalone:main"}


def test_exported_package_runs_without_paperglean(exported):
    target, _ = exported
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from paper_server import host, standalone, mcp_server;"
        "from paper_server.service import PaperService;"
        "import anyio;"
        "standalone._configure(__import__('pathlib').Path(sys.argv[2]));"
        "server = mcp_server.build_server(PaperService(lambda refs: None));"
        "tools = sorted(tool.name for tool in anyio.run(server.list_tools));"
        "leaked = [m for m in sys.modules if m == 'paperglean' or m.startswith('paperglean.')];"
        "print(tools, leaked, host.login_command())"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(target), str(target)], capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "['citations', 'fetch', 'references', 'search', 'show', 'similar'] []" in result.stdout
    assert "paper-server openreview-login" in result.stdout


def test_exported_command_line_help(exported):
    target, _ = exported
    result = subprocess.run(
        [sys.executable, "-I", "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
         "from paper_server.standalone import main; sys.exit(main(['serve', '--help']))", str(target)],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "--allowed-host" in result.stdout


def test_reexport_keeps_settings_and_state_and_refuses_foreign_directories(tmp_path):
    target = tmp_path / "paper-server"
    export(target, lock=False)
    (target / ".env").write_text("S2_API_KEY=secret\n")
    (target / "state" / "fetch-cache").mkdir(parents=True)
    (target / "paper_server" / "stale.py").write_text("")
    export(target, lock=False)
    assert (target / ".env").read_text() == "S2_API_KEY=secret\n"
    assert (target / "state" / "fetch-cache").is_dir()
    assert not (target / "paper_server" / "stale.py").exists()

    foreign = tmp_path / "project"
    foreign.mkdir()
    (foreign / "README.md").write_text("mine")
    with pytest.raises(ValueError, match="not empty"):
        export(foreign, lock=False)
    assert (foreign / "README.md").read_text() == "mine"


def test_exported_server_lists_a_search_source_plugin(exported, tmp_path):
    target, _ = exported
    home = tmp_path / "server"
    (home / "plugins").mkdir(parents=True)
    (home / "plugins" / "catalog.py").write_text(
        "from paper_server.search_sources import search_source\n\n"
        "@search_source('catalog', description='A Catalogue (books)', hosts={'catalog.example.org': 1.0})\n"
        "def catalog(ctx):\n"
        "    return []\n"
    )
    (home / ".env").write_text("PAPER_SEARCH_SOURCES=catalog,s2\n")
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from pathlib import Path;"
        "from paper_server import standalone;"
        "import anyio;"
        "home = Path(sys.argv[2]); standalone._configure(home);"
        "print(standalone.load_server_plugins(home));"
        "server = standalone._server(home);"
        "tool = next(t for t in anyio.run(server.list_tools) if t.name == 'search');"
        "print(tool.input_schema['properties']['source']['enum'], tool.input_schema['properties']['source']['default']);"
        "print('Sources: catalog = A Catalogue (books); s2 = Semantic Scholar (broad). The default is catalog.'"
        " in server.instructions);"
        "print('card reference' in server.instructions)"  # the standalone server has no cards
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(target), str(home)], capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split("\n")[:4] == ["[]", "['catalog', 's2'] catalog", "True", "False"]
