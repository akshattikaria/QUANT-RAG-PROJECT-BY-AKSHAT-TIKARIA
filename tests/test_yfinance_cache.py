"""Exercise real curl HTTP and persistent SQLite caching without Yahoo access."""

from __future__ import annotations

import json
import threading
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import yfinance as yf
from requests_cache.models import CachedResponse

import yfinance_cache
from yfinance_cache import CachedYFinanceSession, create_cached_session


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, Counter[str]]]:
    """Run a genuine local HTTP transport; only the permitted cache hostname changes."""
    calls: Counter[str] = Counter()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            """Serve counting JSON responses and protocol failure cases."""
            self.respond()

        def do_POST(self) -> None:
            """Serve POST without pretending it is cacheable."""
            self.respond()

        def respond(self) -> None:
            """Return small deterministic transport fixtures, not market observations."""
            path = urlsplit(self.path).path
            calls[path] += 1
            if path.endswith("/redirect"):
                self.send_response(302)
                self.send_header("Location", "/consent-json")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = int(path.rsplit("/", 1)[-1]) if "/status/" in path else 200
            payload: bytes = json.dumps(
                {"chart": {"result": [calls[path]], "error": None}}
            ).encode()
            if path.endswith("/provider-error"):
                payload = b'{"chart":{"result":null,"error":{"code":"Not Found"}}}'
            if path.endswith("/invalid-json"):
                payload = b'{"truncated":'
            if path.endswith("/empty-result"):
                payload = b'{"chart":{"result":[],"error":null}}'
            if path.endswith("/null-result"):
                payload = b'{"chart":{"result":null,"error":null}}'
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Set-Cookie", "A3=response-cookie-secret; Path=/")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            """Keep test transport logs free of request credentials."""

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(yfinance_cache, "_CACHE_HOSTS", frozenset({"127.0.0.1"}))
    try:
        yield f"http://127.0.0.1:{httpd.server_port}", calls
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3)


def test_session_is_accepted_by_real_yfinance(tmp_path: Path) -> None:
    """The installed yfinance accepts our curl session without monkeypatching its check."""
    with create_cached_session(tmp_path / "yahoo.sqlite") as session:
        ticker = yf.Ticker("AAPL", session=session)
        assert ticker.session is session
        assert ticker._data._session is session
        # Attribute availability varies by curl release; yfinance uses getattr too.
        assert getattr(session, "cache", None) is None


def test_persistent_hit_ignores_crumb_but_redacts_auth(
    tmp_path: Path, server: tuple[str, Counter[str]]
) -> None:
    """A second process-style session reuses SQLite without persisting auth metadata."""
    base, calls = server
    path = "/v8/finance/chart/TEST"
    database = tmp_path / "yahoo.sqlite"
    with create_cached_session(database) as session:
        initial = session.get(
            base + path,
            params={"range": "1y", "crumb": "request-crumb-secret"},
            headers={"Cookie": "A3=request-cookie-secret"},
            timeout=3,
        )
        assert not isinstance(initial, CachedResponse)
        assert initial.status_code == 200
        assert session.cache_misses == 1
    with create_cached_session(database) as session:
        cached = session.get(
            base + path, params={"range": "1y", "crumb": "rotated-secret"}, timeout=3
        )
        assert isinstance(cached, CachedResponse)
        assert cached.from_cache
        assert cached.json() == initial.json()
        assert session.cache_hits == 1
        assert not cached.request.headers
        assert "Set-Cookie" not in cached.headers
        assert not cached.cookies
        assert "crumb" not in cached.url
    assert calls[path] == 1
    assert database.exists()
    content = database.read_bytes()
    for secret in (b"request-crumb-secret", b"request-cookie-secret", b"response-cookie-secret"):
        assert secret not in content


def test_expired_entry_fetches_again(tmp_path: Path, server: tuple[str, Counter[str]]) -> None:
    """An expired persisted entry is never returned as an offline or stale fallback."""
    base, calls = server
    path = "/v8/finance/chart/TEST"
    with create_cached_session(tmp_path / "yahoo.sqlite") as session:
        session.get(base + path, timeout=3)
        key = next(iter(session._response_cache.responses))
        entry = session._response_cache.get_response(key)
        assert entry is not None
        entry.expires = datetime.now(UTC) - timedelta(seconds=1)
        session._response_cache.responses[key] = entry
        result = session.get(base + path, timeout=3)
        assert not isinstance(result, CachedResponse)
        assert result.json()["chart"]["result"] == [2]
    assert calls[path] == 2


def test_keys_preserve_symbols_and_window_parameters(
    tmp_path: Path, server: tuple[str, Counter[str]]
) -> None:
    """Different ticker paths and analytical windows never share a cached response."""
    base, calls = server
    with create_cached_session(tmp_path / "yahoo.sqlite") as session:
        for ticker, period in (("AAPL", "1y"), ("AAPL", "1mo"), ("MSFT", "1y")):
            session.get(base + f"/v8/finance/chart/{ticker}", params={"range": period}, timeout=3)
        cached = session.get(base + "/v8/finance/chart/AAPL", params={"range": "1y"}, timeout=3)
        assert isinstance(cached, CachedResponse)
    assert calls["/v8/finance/chart/AAPL"] == 2
    assert calls["/v8/finance/chart/MSFT"] == 1


@pytest.mark.parametrize(
    "suffix",
    [
        "status/429",
        "status/503",
        "status/401",
        "provider-error",
        "invalid-json",
        "redirect",
        "empty-result",
        "null-result",
    ],
)
def test_failures_are_never_persisted(
    tmp_path: Path, server: tuple[str, Counter[str]], suffix: str
) -> None:
    """Rate limits, authentication failures and provider errors must be retried fresh."""
    base, calls = server
    path = "/v8/finance/" + suffix
    with create_cached_session(tmp_path / "yahoo.sqlite") as session:
        for _ in range(2):
            result = session.get(base + path, timeout=3)
            assert not isinstance(result, CachedResponse)
        assert len(session._response_cache.responses) == 0
    assert calls[path] == 2


@pytest.mark.parametrize("path", ["/v1/test/getcrumb", "/consent", "/v2/collectConsent"])
def test_authentication_handshakes_bypass_cache(
    tmp_path: Path, server: tuple[str, Counter[str]], path: str
) -> None:
    """Authentication/consent data is not persisted even if served as successful JSON."""
    base, calls = server
    with create_cached_session(tmp_path / "yahoo.sqlite") as session:
        session.get(base + path, timeout=3)
        session.get(base + path, timeout=3)
        assert len(session._response_cache.responses) == 0
    assert calls[path] == 2


def test_post_and_authorization_bypass_cache(
    tmp_path: Path, server: tuple[str, Counter[str]]
) -> None:
    """State-changing requests and explicit authorization cannot use public data caching."""
    base, calls = server
    path = "/v8/finance/chart/TEST"
    with create_cached_session(tmp_path / "yahoo.sqlite") as session:
        for _ in range(2):
            session.post(base + path, json={"test": True}, timeout=3)
            session.get(base + path, headers={"Authorization": "Bearer fixture"}, timeout=3)
        assert len(session._response_cache.responses) == 0
    assert calls[path] == 4


@pytest.mark.parametrize("ttl", [0, -1, 86401, True, 1.5])
def test_invalid_cache_lifetime_rejected(tmp_path: Path, ttl: int) -> None:
    """An invalid cache freshness configuration cannot silently cache forever."""
    with pytest.raises(ValueError, match="Cache lifetime"):
        create_cached_session(tmp_path / "yahoo.sqlite", expire_after=ttl)


def test_session_cannot_return_cache_after_close(
    tmp_path: Path, server: tuple[str, Counter[str]]
) -> None:
    """Context exit closes both handles and forbids subsequent cache access."""
    base, _ = server
    session = CachedYFinanceSession(tmp_path / "yahoo.sqlite")
    session.get(base + "/v8/finance/chart/TEST", timeout=3)
    session.close()
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.get(base + "/v8/finance/chart/TEST", timeout=3)


def test_shorter_ttl_applies_to_existing_records(
    tmp_path: Path, server: tuple[str, Counter[str]]
) -> None:
    """Reducing the configured lifetime invalidates older entries from previous runs."""
    base, calls = server
    path = "/v8/finance/chart/TEST"
    database = tmp_path / "yahoo.sqlite"
    with create_cached_session(database, expire_after=3600) as session:
        session.get(base + path, timeout=3)
        key = next(iter(session._response_cache.responses))
        entry = session._response_cache.get_response(key)
        assert entry is not None
        entry.created_at = datetime.now(UTC) - timedelta(seconds=120)
        entry.expires = datetime.now(UTC) + timedelta(seconds=3600)
        session._response_cache.responses[key] = entry
    with create_cached_session(database, expire_after=60) as session:
        result = session.get(base + path, timeout=3)
        assert not isinstance(result, CachedResponse)
    assert calls[path] == 2
