"""Space out HTTP requests to arXiv across PaperFlow clients."""

import time
from functools import partial
from threading import Lock

import httpx


ARXIV_HOSTS = frozenset({"arxiv.org", "www.arxiv.org", "export.arxiv.org"})
_request_lock = Lock()
_last_request: float | None = None


def _wait(request: httpx.Request, *, interval: float) -> None:
    if request.url.host not in ARXIV_HOSTS:
        return
    global _last_request
    with _request_lock:
        if _last_request is not None:
            delay = _last_request + interval - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        _last_request = time.monotonic()


def arxiv_request_hooks(interval: float) -> dict:
    return {"request": [partial(_wait, interval=max(3.0, interval))]}
