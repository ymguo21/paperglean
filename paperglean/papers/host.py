"""What the program embedding the paper tools provides.

The host says where state lives (pacing locks, the OpenReview token, the fetch cache), which
command signs in to OpenReview, which setting lists the search sources, and optionally how to look
up its own card references.
Configure it before importing the other paper modules, which read the login command on import.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .refs import Ref

GENERIC_LOGIN = "Sign in to OpenReview with the login command in a terminal."
GENERIC_SEARCH_SETTING = "the search sources setting"


@dataclass(frozen=True)
class Host:
    state_dir: Callable[[], Path]
    login_command: str = GENERIC_LOGIN
    card_lookup: "Callable[[Ref, str | None], tuple[Ref, dict, str | None]] | None" = None
    search_setting: str = GENERIC_SEARCH_SETTING  # named when a search source is not enabled


_host: Host | None = None


def configure(host: Host) -> None:
    global _host
    _host = host


def state_dir() -> Path:
    if _host is None:
        raise RuntimeError("The paper tools have no host; call configure() before using them")
    return _host.state_dir()


def login_command() -> str:
    return _host.login_command if _host else GENERIC_LOGIN


def card_lookup():
    return _host.card_lookup if _host else None


def search_setting() -> str:
    return _host.search_setting if _host else GENERIC_SEARCH_SETTING
