"""Import user plugin files from a directory, one module per file."""

import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path

PACKAGE = "paperglean_plugins"
_loaded: dict[tuple[Path, str], list["PluginError"]] = {}


@dataclass(frozen=True)
class PluginError:
    """A plugin file that could not be imported."""

    path: Path
    message: str

    def __str__(self) -> str:
        return f"{self.path.name}: {self.message}"


def load_plugins(directory: Path, *, package: str = PACKAGE) -> list[PluginError]:
    """Import each `*.py` file not starting with `_`, in name order, as `<package>.<stem>`.

    A file that raises is reported and skipped; the other files still load. A missing
    directory has no plugins. Loading the same directory again returns the first result
    without importing anything.
    """
    directory = Path(directory).expanduser().resolve()
    key = directory, package
    if key in _loaded:
        return list(_loaded[key])
    errors: list[PluginError] = []
    files = sorted(directory.glob("*.py")) if directory.is_dir() else []
    if files and package not in sys.modules:
        parent = types.ModuleType(package)
        parent.__path__ = []
        sys.modules[package] = parent
    for path in files:
        if path.name.startswith("_") or not path.is_file():
            continue
        name = f"{package}.{path.stem}"
        try:
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                raise ImportError("not a Python source file")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        except Exception as exc:  # noqa: BLE001  (one broken plugin must not stop the others)
            sys.modules.pop(name, None)
            errors.append(PluginError(path, f"{type(exc).__name__}: {exc}"))
    _loaded[key] = errors
    return list(errors)
