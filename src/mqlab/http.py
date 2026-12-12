"""One polite HTTP client for every adapter: generic User-Agent, per-host throttle, bounded retries.

Adapters must not send anything that identifies the user (no names or emails in headers, URLs or payloads).
"""
from __future__ import annotations

import threading
import time
from typing import Any
from urllib.parse import urlsplit

import requests

USER_AGENT = "Mozilla/5.0 (compatible; mqlab-research/0.1)"
_RETRY_STATUS = {429, 500, 502, 503, 504}


class HttpError(RuntimeError):
    def __init__(self, url: str, status: int | None, detail: str):
        super().__init__(f"{status or 'network error'} for {url}: {detail[:300]}")
        self.url, self.status, self.detail = url, status, detail


class Http:
    def __init__(self, min_interval_s: float = 0.25, timeout_s: float = 30.0, retries: int = 3):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})
        self.min_interval_s, self.timeout_s, self.retries = min_interval_s, timeout_s, retries
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    def _throttle(self, host: str) -> None:
        with self._lock:
            wait = self._last.get(host, 0.0) + self.min_interval_s - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last[host] = time.monotonic()

    def request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        host = urlsplit(url).netloc
        kwargs.setdefault("timeout", self.timeout_s)
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            self._throttle(host)
            try:
                resp = self.session.request(method, url, **kwargs)
            except requests.RequestException as exc:
                last = HttpError(url, None, repr(exc))
            else:
                if resp.status_code < 400:
                    return resp
                last = HttpError(url, resp.status_code, resp.text)
                if resp.status_code not in _RETRY_STATUS:
                    raise last
                retry_after = resp.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    time.sleep(min(float(retry_after), 30.0))
            if attempt < self.retries:
                time.sleep(min(2.0 ** attempt, 15.0))
        assert last is not None
        raise last

    def get_json(self, url: str, **kwargs: Any) -> Any:
        return self.request("GET", url, **kwargs).json()

    def post_json(self, url: str, payload: Any, **kwargs: Any) -> Any:
        return self.request("POST", url, json=payload, **kwargs).json()

    def get_text(self, url: str, **kwargs: Any) -> str:
        return self.request("GET", url, **kwargs).text

    def get_bytes(self, url: str, **kwargs: Any) -> bytes:
        return self.request("GET", url, **kwargs).content


#: Shared default client. Adapters with stricter venue limits create their own `Http(min_interval_s=...)`.
http = Http()
