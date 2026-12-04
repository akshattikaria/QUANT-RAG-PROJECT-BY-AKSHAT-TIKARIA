"""SQLite response caching for yfinance while retaining its curl transport.

Recent yfinance versions reject requests-cache's ``CachedSession`` directly.
This supported curl_cffi Session subclass instead uses requests-cache's backend
and response models. Native curl caching remains disabled; no yfinance globals
or private methods are patched. Only successful public market-data GET JSON is
persisted. Authentication handshakes and errors always reach the network.
"""

from __future__ import annotations

import logging
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import requests
from curl_cffi import requests as curl_requests
from requests_cache.backends.sqlite import SQLiteCache
from requests_cache.models import CachedRequest, CachedResponse

LOGGER = logging.getLogger(__name__)
_CACHE_HOSTS = frozenset({"query1.finance.yahoo.com", "query2.finance.yahoo.com"})
_MAX_RESPONSE_BYTES = 16 * 1024 * 1024


def _public_request(url: str, params: Any) -> requests.PreparedRequest:
    """Prepare the complete cache identity, omitting the ephemeral Yahoo crumb."""
    prepared = requests.Request("GET", url, params=params).prepare()
    parts = urlsplit(prepared.url or url)
    public_query = urlencode(
        [
            (key, value)
            for key, value in parse_qsl(parts.query, keep_blank_values=True)
            if key.lower() != "crumb"
        ],
        doseq=True,
    )
    # Cache records contain no request headers, credentials, cookies or crumbs.
    prepared.url = urlunsplit((parts.scheme, parts.netloc, parts.path, public_query, ""))
    prepared.headers.clear()
    return prepared


def _market_request(method: str, url: str, kwargs: dict[str, Any]) -> bool:
    """Limit persisted responses to ordinary public financial GET endpoints."""
    parts = urlsplit(url)
    return (
        method.upper() == "GET"
        and parts.scheme in {"https", "http"}
        and parts.hostname in _CACHE_HOSTS
        and "/finance/" in parts.path
        and not parts.username
        and not parts.password
        and not any(
            kwargs.get(key)
            for key in ("data", "content", "json", "files", "auth", "stream", "content_callback")
        )
        and not any(str(key).lower() == "authorization" for key in (kwargs.get("headers") or {}))
    )


def _valid_market_response(response: Any) -> bool:
    """Reject HTTP failures, provider-error JSON, redirects, and oversized bodies."""
    if response.status_code != 200 or len(response.content) > _MAX_RESPONSE_BYTES:
        return False
    if getattr(response, "redirect_count", 0) or getattr(response, "history", None):
        return False
    if "json" not in response.headers.get("Content-Type", "").lower():
        return False
    try:
        payload = response.json()
    except (ValueError, TypeError):
        return False
    if not isinstance(payload, dict) or not payload:
        return False
    # Yahoo commonly reports API errors inside a successful HTTP envelope.
    for envelope in [payload, *[item for item in payload.values() if isinstance(item, dict)]]:
        if envelope.get("error") is not None:
            return False
        if "result" in envelope and envelope["result"] in (None, [], {}):
            return False
    return True


class CachedYFinanceSession(curl_requests.Session):
    """A yfinance-compatible transport with a private requests-cache SQLite store.

    The same session must be supplied to every Ticker in one ingestion run.
    Cache freshness is bounded by ``expire_after`` seconds, including across
    process/session restarts. Caching reduces duplicate requests; it cannot
    guarantee that Yahoo will never rate-limit a new request.
    """

    def __init__(self, cache_path: Path, expire_after: int = 3600) -> None:
        """Create an expiring JSON-serialized SQLite cache without storing auth."""
        if isinstance(expire_after, bool) or not isinstance(expire_after, int):
            raise ValueError("Cache lifetime must be an integer number of seconds")
        if not 1 <= expire_after <= 86_400:
            raise ValueError("Cache lifetime must be between 1 and 86400 seconds")
        path = Path(cache_path).expanduser()
        if path.is_symlink():
            raise ValueError("Cache database must not be a symlink")
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.cache_path = path.resolve()
        self.expire_after = expire_after
        self.cache_hits = 0
        self.cache_misses = 0
        self._response_lock = threading.RLock()
        self._response_cache = SQLiteCache(
            db_path=self.cache_path,
            serializer="json",
            ignored_parameters=("crumb",),
            wal=True,
            busy_timeout=5000,
        )
        self._response_cache.delete(expired=True, vacuum=False)
        if self.cache_path.exists():
            self.cache_path.chmod(0o600)
        self._response_cache_closed = False
        # Keep curl's browser TLS fingerprint; requests-cache never sends HTTP.
        super().__init__(impersonate="chrome")

    def request(self, method: Any, url: str, *args: Any, **kwargs: Any) -> Any:
        """Serve fresh market responses from SQLite or call the real curl transport."""
        if self._closed:
            raise RuntimeError("Cannot use a closed CachedYFinanceSession")
        if args or not _market_request(str(method), url, kwargs):
            return super().request(method, url, *args, **kwargs)
        # Protect this session against duplicate concurrent cache misses. SQLite
        # WAL/busy_timeout handle connections belonging to other processes.
        with self._response_lock:
            prepared = _public_request(url, kwargs.get("params"))
            key = self._response_cache.create_key(prepared)
            try:
                cached = self._response_cache.get_response(key)
                if cached is not None and not cached.is_expired:
                    created_at = cached.created_at
                    if created_at.tzinfo is None:
                        created_at = created_at.replace(tzinfo=UTC)
                    age = (datetime.now(UTC) - created_at).total_seconds()
                    # A shorter configuration on a later run must also shorten
                    # the effective lifetime of an existing SQLite record.
                    if 0 <= age < self.expire_after:
                        self.cache_hits += 1
                        LOGGER.info("Yahoo response cache hit")
                        return cached
                if cached is not None:
                    self._response_cache.delete(key)
            except Exception as exc:
                LOGGER.error("Yahoo response cache read failed (%s)", type(exc).__name__)
            self.cache_misses += 1
            response = super().request(method, url, **kwargs)
            if _valid_market_response(response):
                # Only public bytes and a content type enter the SQLite record.
                # In particular, Set-Cookie and the original request are omitted.
                sanitized = CachedResponse(
                    content=response.content,
                    status_code=200,
                    url=prepared.url or url,
                    request=CachedRequest.from_request(prepared),
                    headers=requests.structures.CaseInsensitiveDict(
                        {"Content-Type": "application/json"}
                    ),
                    encoding="utf-8",
                    expires=datetime.now(UTC) + timedelta(seconds=self.expire_after),
                )
                try:
                    self._response_cache.save_response(
                        sanitized, cache_key=key, expires=sanitized.expires
                    )
                except Exception as exc:
                    LOGGER.error("Yahoo response cache write failed (%s)", type(exc).__name__)
            return response

    def close(self) -> None:
        """Close network and SQLite handles, including on failed ingestion."""
        with self._response_lock:
            try:
                super().close()
            finally:
                if not self._response_cache_closed:
                    self._response_cache.close()
                    self._response_cache_closed = True


def create_cached_session(cache_path: Path, expire_after: int = 3600) -> CachedYFinanceSession:
    """Return one context-managed SQLite-cached session for all ingestion calls."""
    return CachedYFinanceSession(cache_path=cache_path, expire_after=expire_after)
