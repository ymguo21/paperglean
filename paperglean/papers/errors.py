"""Report source failures without including request URLs or credentials."""

from contextlib import contextmanager
from xml.etree.ElementTree import ParseError

import httpx


class SourceError(RuntimeError):
    def __init__(self, source: str, detail: str, status: int | None = None):
        super().__init__(f"{source}: {detail}")
        self.status = status


def retryable_status(status: int | None) -> bool:
    return status is not None and (status == 429 or 500 <= status < 600)


@contextmanager
def source_errors(source: str, *, key_hint: bool = False):
    try:
        yield
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        hint = ". Setting S2_API_KEY in user/shared/.env raises the limit" if key_hint and status == 429 else ""
        raise SourceError(source, f"HTTP {status}{hint}", status) from None
    except httpx.HTTPError as exc:
        raise SourceError(source, f"request failed ({type(exc).__name__})") from None
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ParseError, OverflowError):
        raise SourceError(source, "invalid response") from None
