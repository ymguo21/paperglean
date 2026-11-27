"""The `web` settings section: the port of the user's local card page (`Settings.web_port`)."""

from typing import Any

from paperglean.settings import Section, integer, mapping, register


def web_port(value: Any) -> int:
    """Validate the `web` block and return its port."""
    return integer(mapping(value, "web").get("port"), "web.port", 1, 65535)


register(Section("web", web_port, attribute="web_port", keys=("port",), unknown="warn"))
