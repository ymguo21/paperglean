"""Space out requests to each service across PaperGlean processes."""

import fcntl
import time
from functools import partial

import httpx

from paperglean.paths import shared_paths


ARXIV_HOSTS = frozenset({"arxiv.org", "www.arxiv.org", "export.arxiv.org"})
S2_HOSTS = frozenset({"api.semanticscholar.org"})
NCBI_HOSTS = frozenset({
    "eutils.ncbi.nlm.nih.gov", "www.ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov",
    "ftp.ncbi.nlm.nih.gov", "pmc-oa-opendata.s3.amazonaws.com",
})
USER_AGENT = "paperglean/0.1"


def _wait(
    request: httpx.Request, *, interval: float, service: str = "arxiv",
    hosts: frozenset[str] = ARXIV_HOSTS,
) -> None:
    if request.url.host not in hosts:
        return
    path = shared_paths().directory / f"{service}.lock"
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
        lock.flush()


def arxiv_request_hooks(interval: float) -> dict:
    return {"request": [partial(_wait, interval=max(3.0, interval))]}


def s2_request_hooks() -> dict:
    return {"request": [partial(_wait, interval=1.0, service="s2", hosts=S2_HOSTS)]}


def ncbi_request_hooks(api_key: str | None) -> dict:
    return {"request": [
        partial(_wait, interval=0.1 if api_key else 0.34, service="ncbi", hosts=NCBI_HOSTS),
    ]}
