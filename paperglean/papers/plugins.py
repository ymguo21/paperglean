"""Load plugins and remember where every registration came from.

A plugin is a Python module that registers extensions (venues, full-text fetchers, ...) when it is
imported. Plugins come from two places, loaded in this order:

1. `*.py` files in a plugin directory, in file-name order, each imported as `<package>.<stem>`
   (files starting with `_` are skipped);
2. modules that installed distributions advertise in an entry-point group, sorted by distribution
   name and then entry-point name. Each entry point's value names the module to import.

A plugin that raises while importing is reported and skipped: whatever it registered before the
error is removed again, and the other plugins still load. Registries record each registration
with `add`, so errors and `check` can name the file or distribution behind it, and so a plugin's
declared environment variables reach the settings that load credentials.
"""

import importlib
import importlib.util
import re
import sys
import types
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

PACKAGE = "paperglean_plugins"
BUILTIN = "builtin"
ENV_NAME = re.compile(r"[A-Z_][A-Z0-9_]*")


@dataclass(frozen=True)
class PluginError:
    """A plugin that could not be imported: a file (`path`) or an installed entry point (`origin`)."""

    path: Path | None
    message: str
    origin: str = ""

    @property
    def source(self) -> str:
        """The file path or distribution that failed."""
        return str(self.path) if self.path is not None else self.origin

    def __str__(self) -> str:
        return f"{self.path.name if self.path is not None else self.origin}: {self.message}"


@dataclass(frozen=True)
class Registration:
    """One registered extension: its kind (`venue`, `fetcher`, ...), name, origin and declared variables."""

    kind: str
    name: str
    origin: str
    env: tuple[str, ...] = ()


@dataclass(frozen=True)
class Plugin:
    """One plugin module that was imported, or failed to import (`error`)."""

    origin: str
    module: str
    path: Path | None = None
    error: str | None = None

    def registrations(self) -> list[Registration]:
        return [item for item in _registrations.values() if item.origin == self.origin]


@dataclass
class _Loading:
    origin: str
    undo: list[Callable[[], object]] = field(default_factory=list)


_loaded: dict[tuple, list[Plugin]] = {}  # per directory or entry-point group, in load order
_registrations: dict[tuple[str, str], Registration] = {}
_stack: list[_Loading] = []


def env_names(names: Iterable[str] | str | None, owner: str) -> tuple[str, ...]:
    """Validate the environment variable names a plugin declares; a single string is one name."""
    if names is None:
        return ()
    if isinstance(names, str):
        names = (names,)
    if isinstance(names, bytes) or not isinstance(names, Iterable):
        raise ValueError(f"{owner} must declare env as a list of variable names")
    result: list[str] = []
    for name in names:
        if not isinstance(name, str) or not ENV_NAME.fullmatch(name):
            raise ValueError(f"{owner} declares an invalid environment variable name {name!r}; "
                             "use uppercase letters, digits and _")
        if name not in result:
            result.append(name)
    return tuple(result)


def current_origin() -> str | None:
    """The origin of the plugin being imported right now, if any."""
    return _stack[-1].origin if _stack else None


def origin_for(target: object = None) -> str:
    """The plugin being imported, else the file defining `target`'s module, else `plugin`."""
    if (origin := current_origin()) is not None:
        return origin
    module = sys.modules.get(getattr(target, "__module__", "") or "")
    path = getattr(module, "__file__", None)
    return str(path) if path else "plugin"


def add(kind: str, name: str, *, origin: str, env: Iterable[str] = (),
        undo: Callable[[], object] | None = None) -> Registration:
    """Record a registration; `undo` removes it again if the plugin making it fails to import."""
    registration = Registration(kind, name, origin, tuple(env))
    _registrations[kind, name] = registration
    if undo is not None and _stack and _stack[-1].origin == origin:
        _stack[-1].undo.append(undo)
    return registration


def remove(kind: str, name: str) -> None:
    _registrations.pop((kind, name), None)


def registration(kind: str, name: str) -> Registration | None:
    return _registrations.get((kind, name))


def registrations(kind: str | None = None) -> list[Registration]:
    """Every recorded registration, in registration order."""
    return [item for item in _registrations.values() if kind is None or item.kind == kind]


def declared_env() -> dict[str, list[Registration]]:
    """Each environment variable some registration declares, with the registrations declaring it."""
    declared: dict[str, list[Registration]] = {}
    for item in _registrations.values():
        for name in item.env:
            declared.setdefault(name, []).append(item)
    return declared


def describe(origin: str) -> str:
    return "built-in" if origin == BUILTIN else f"plugin {origin}"


def import_plugin(origin: str, load: Callable[[], types.ModuleType]) -> types.ModuleType:
    """Run `load` as plugin `origin`: registrations it makes are attributed to it and undone if it raises."""
    frame = _Loading(origin)
    _stack.append(frame)
    try:
        return load()
    except BaseException:
        for undo in reversed(frame.undo):
            try:
                undo()
            except Exception:  # noqa: BLE001  (best effort; the import error is what gets reported)
                pass
        raise
    finally:
        _stack.pop()


def import_file(path: Path, name: str, *, origin: str | None = None) -> types.ModuleType:
    """Import one plugin file as module `name`, replacing an earlier module of that name."""
    path = Path(path).expanduser().resolve()
    package = name.rpartition(".")[0]
    if package and package not in sys.modules:
        parent = types.ModuleType(package)
        parent.__path__ = []
        sys.modules[package] = parent

    def load() -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError("not a Python source file")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        return module

    return import_plugin(origin or str(path), load)


def _failure(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def load_plugins(directory: Path, *, package: str = PACKAGE) -> list[PluginError]:
    """Import each `*.py` file not starting with `_`, in name order, as `<package>.<stem>`.

    A file that raises is reported and skipped; the other files still load. A missing
    directory has no plugins. Loading the same directory again returns the first result
    without importing anything.
    """
    directory = Path(directory).expanduser().resolve()
    key = directory, package
    if key not in _loaded:
        loaded: list[Plugin] = []
        files = sorted(directory.glob("*.py")) if directory.is_dir() else []
        for path in files:
            if path.name.startswith("_") or not path.is_file():
                continue
            name = f"{package}.{path.stem}"
            try:
                import_file(path, name)
            except Exception as exc:  # noqa: BLE001  (one broken plugin must not stop the others)
                loaded.append(Plugin(str(path), name, path, _failure(exc)))
            else:
                loaded.append(Plugin(str(path), name, path))
        _loaded[key] = loaded
    return [PluginError(item.path, item.error, item.origin) for item in _loaded[key] if item.error]


def _distribution(entry: metadata.EntryPoint) -> tuple[str, str]:
    dist = getattr(entry, "dist", None)
    return (getattr(dist, "name", None) or "unknown distribution"), (getattr(dist, "version", None) or "")


def entry_point_origin(entry: metadata.EntryPoint) -> str:
    name, version = _distribution(entry)
    return f"{name}{f' {version}' if version else ''} (entry point {entry.name})"


def load_entry_points(group: str) -> list[PluginError]:
    """Import the module each installed entry point in `group` names, sorted by distribution and entry-point name.

    A module that raises is reported and skipped. Loading the same group again returns the first
    result without importing anything.
    """
    key = "entry-points", group
    if key not in _loaded:
        loaded: list[Plugin] = []
        try:
            entries = list(metadata.entry_points(group=group))
        except Exception as exc:  # noqa: BLE001  (broken installed metadata must not stop PaperGlean)
            entries = []
            loaded.append(Plugin(f"entry points {group}", "", error=_failure(exc)))
        entries.sort(key=lambda entry: (_distribution(entry)[0].lower().replace("_", "-"), entry.name))
        for entry in entries:
            origin = entry_point_origin(entry)
            module = entry.value.partition(":")[0].strip()
            try:
                import_plugin(origin, lambda entry=entry: _import_entry_point(entry))
            except Exception as exc:  # noqa: BLE001
                loaded.append(Plugin(origin, module, error=_failure(exc)))
            else:
                loaded.append(Plugin(origin, module))
        _loaded[key] = loaded
    return [PluginError(None, item.error, item.origin) for item in _loaded[key] if item.error]


def _import_entry_point(entry: metadata.EntryPoint) -> types.ModuleType:
    module_name, _, attribute = entry.value.partition(":")
    module = importlib.import_module(module_name.strip())
    if attribute.strip():
        entry.load()  # the attribute must exist; importing the module did the registering
    return module


def load_all(directory: Path | None, *, package: str = PACKAGE, group: str | None = None) -> list[PluginError]:
    """Load plugin files from `directory`, then the entry points in `group`; return every failure."""
    errors = load_plugins(directory, package=package) if directory is not None else []
    if group is not None:
        errors += load_entry_points(group)
    return errors


def loaded_plugins() -> list[Plugin]:
    """Every plugin imported or attempted so far, in load order."""
    return [plugin for plugins in _loaded.values() for plugin in plugins]
