"""Space out HTTP requests to arXiv across PaperFlow clients."""

import fcntl
import time
from functools import partial

import httpx

from paperflow.paths import shared_paths


ARXIV_HOSTS = frozenset({"arxiv.org", "www.arxiv.org", "export.arxiv.org"})


def _wait(request: httpx.Request, *, interval: float) -> None:
    if request.url.host not in ARXIV_HOSTS:
        return
    path = shared_paths().arxiv_lock
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="ascii") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lock.seek(0)
        if last_request := lock.read():
            delay = float(last_request) + interval - time.time()
            if delay > 0:
                time.sleep(delay)
        lock.seek(0)
        lock.truncate()
        lock.write(str(time.time()))


def arxiv_request_hooks(interval: float) -> dict:
    return {"request": [partial(_wait, interval=max(3.0, interval))]}
