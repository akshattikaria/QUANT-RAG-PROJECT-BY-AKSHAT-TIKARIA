"""Boundary tests use synthetic validation inputs, never demonstration market data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import data_ingestion as ingestion

ACQUIRED_AT = "2025-01-02T03:04:05+00:00"


def validation_prices() -> pd.DataFrame:
    """Make clearly synthetic prices solely for schema/validation unit tests."""
    return pd.DataFrame(
        {
            "Open": np.full(32, 100.0),
            "High": np.full(32, 102.0),
            "Low": np.full(32, 99.0),
            "Close": np.full(32, 101.0),
            "Adj Close": np.full(32, 100.5),
            "Volume": np.full(32, 1_000),
        },
        index=pd.date_range("2025-01-02", periods=32, freq="B", tz="America/New_York"),
    )


def test_normalize_preserves_trading_dates_and_adjusted_prices() -> None:
    frame = ingestion._normalize_prices(validation_prices().iloc[::-1], "TEST")
    assert frame["Date"].iloc[0] == pd.Timestamp("2025-01-02")
    assert str(frame["Date"].dtype) == "datetime64[ns]"
    assert frame["Close"].iloc[0] == 101.0
    assert frame["Adj Close"].iloc[0] == 100.5
    assert frame["Volume"].dtype == np.dtype("int64")


def test_normalize_accepts_yfinance_index_named_date() -> None:
    """yfinance names its index ``Date``, which must not collide with the new column."""
    source = validation_prices().rename_axis("Date").iloc[::-1]
    frame = ingestion._normalize_prices(source, "TEST")
    assert frame["Date"].is_monotonic_increasing
    assert frame["Date"].iloc[0] == pd.Timestamp("2025-01-02")
    assert frame.index.equals(pd.RangeIndex(len(source)))
    assert list(frame.columns) == ["Date", *ingestion.PRICE_COLUMNS]


@pytest.mark.parametrize(
    "invalid", ["empty", "missing_column", "nan", "duplicate", "bad_volume", "bad_high", "bad_date"]
)
def test_reject_invalid_source_data(invalid: str) -> None:
    frame = validation_prices()
    if invalid == "empty":
        frame = frame.iloc[:0]
    elif invalid == "missing_column":
        frame = frame.drop(columns="Adj Close")
    elif invalid == "nan":
        frame.iloc[0, frame.columns.get_loc("Close")] = np.nan
    elif invalid == "duplicate":
        frame = pd.concat([frame, frame.iloc[:1]])
    elif invalid == "bad_volume":
        frame.iloc[0, frame.columns.get_loc("Volume")] = -1
    elif invalid == "bad_high":
        frame.iloc[0, frame.columns.get_loc("High")] = 90
    elif invalid == "bad_date":
        frame.index = pd.DatetimeIndex([pd.NaT, *frame.index[1:]])
    with pytest.raises(ingestion.IngestionError):
        ingestion._normalize_prices(frame, "TEST")


def test_missing_fundamentals_are_null_and_empty_response_fails() -> None:
    frame = ingestion._normalize_financials(
        {"symbol": "TEST", "marketCap": 123}, "TEST", ACQUIRED_AT
    )
    assert frame["marketCap"].iloc[0] == 123
    assert pd.isna(frame["totalDebt"].iloc[0])
    with pytest.raises(ingestion.IngestionError):
        ingestion._normalize_financials({}, "TEST", ACQUIRED_AT)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("marketCap", "123"),
        ("totalDebt", {"raw": 123}),
        ("sharesOutstanding", [123]),
        ("marketCap", True),
        ("totalCash", 12.5),
        ("totalDebt", 2**63),
        ("trailingPE", "12.5"),
        ("profitMargins", float("nan")),
        ("beta", float("inf")),
        ("beta", 10**1000),
        ("currency", 123),
        ("sector", False),
    ],
)
def test_financial_values_cannot_change_column_types(field: str, value: object) -> None:
    info = {"symbol": "TEST", "marketCap": 123, field: value}
    with pytest.raises(ingestion.IngestionError):
        ingestion._normalize_financials(info, "TEST", ACQUIRED_AT)


def test_failed_refresh_does_not_replace_existing_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    previous = tmp_path / "manifest.json"
    previous.write_text('{"previous": true}', encoding="utf-8")

    def fail(*args: object, **kwargs: object) -> object:
        raise ingestion.IngestionError("provider unavailable")

    monkeypatch.setattr(ingestion, "_download", fail)
    with pytest.raises(ingestion.IngestionError, match="provider unavailable"):
        ingestion.ingest_data(tmp_path)
    assert json.loads(previous.read_text(encoding="utf-8")) == {"previous": True}
    assert not (tmp_path / ".ingestion.lock").exists()


def test_publication_has_verified_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def download(
        ticker: str, fetched_at: str, *, session: object
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
        info = {"symbol": ticker, "marketCap": 123, "currency": "USD", "financialCurrency": "USD"}
        return (
            ingestion._normalize_prices(validation_prices(), ticker),
            ingestion._normalize_financials(info, ticker, fetched_at),
            info,
        )

    monkeypatch.setattr(ingestion, "_download", download)
    manifest = ingestion.ingest_data(tmp_path, ("TEST",))
    assert manifest["schema_version"] == 2
    assert manifest["auto_adjust"] is False
    assert len(manifest["datasets"]) == 2
    for dataset in manifest["datasets"]:
        path = tmp_path / dataset["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == dataset["sha256"]
        assert dataset["format"] == "parquet"
        assert dataset["columns"] == [
            {"name": field.name, "dtype": str(field.type), "nullable": field.nullable}
            for field in pq.read_schema(path)
        ]
    assert manifest["datasets"][0]["date_start"] == "2025-01-02"
    assert manifest["http_cache"]["ttl_seconds"] == 3600
    prices = pd.read_parquet(tmp_path / "TEST_prices.parquet")
    pd.testing.assert_frame_equal(prices, ingestion._normalize_prices(validation_prices(), "TEST"))
    assert str(prices["Date"].dtype) == "datetime64[ns]"
    assert str(prices["Volume"].dtype) == "int64"
    assert str(prices["Close"].dtype) == "float64"
    financials_path = tmp_path / "TEST_financials.parquet"
    financials = pd.read_parquet(financials_path)
    assert str(financials["FetchedAt"].dtype) == "datetime64[ns, UTC]"
    assert str(financials["marketCap"].dtype) == "Int64"
    assert str(financials["totalDebt"].dtype) == "Int64"
    assert str(financials["trailingPE"].dtype) == "Float64"
    assert str(financials["sector"].dtype) == "string"
    schema = pq.read_schema(financials_path)
    assert schema.field("totalDebt").type == pa.int64()
    assert schema.field("trailingPE").type == pa.float64()
    assert schema.field("sector").type == pa.string()
    assert schema.field("totalDebt").nullable
    assert financials[["totalDebt", "trailingPE", "sector"]].isna().all().all()
    assert not list(tmp_path.glob("*.csv"))


def test_all_tickers_share_one_session_with_configured_persistent_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions: list[object] = []
    factories: list[tuple[Path, int]] = []
    original_factory = ingestion.create_cached_session

    def factory(cache_path: Path, expire_after: int = 3600) -> ingestion.CachedYFinanceSession:
        factories.append((cache_path, expire_after))
        return original_factory(cache_path, expire_after=expire_after)

    def download(
        ticker: str, fetched_at: str, *, session: object
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        sessions.append(session)
        info = {"symbol": ticker, "marketCap": 123, "currency": "USD"}
        return (
            ingestion._normalize_prices(validation_prices(), ticker),
            ingestion._normalize_financials(info, ticker, fetched_at),
            info,
        )

    monkeypatch.setattr(ingestion, "create_cached_session", factory)
    monkeypatch.setattr(ingestion, "_download", download)
    cache_path = tmp_path / "persistent" / "responses.sqlite"
    manifest = ingestion.ingest_data(
        tmp_path / "data", ("TEST", "OTHER"), cache_path=cache_path, cache_ttl_seconds=120
    )
    assert factories == [(cache_path.resolve(), 120)]
    assert len(sessions) == 2
    assert sessions[0] is sessions[1]
    assert manifest["http_cache"]["ttl_seconds"] == 120
    assert "do not assert source freshness" in manifest["http_cache"]["timestamp_semantics"]


@pytest.mark.parametrize("ttl", [0, -1, True, 1.2, "3600"])
def test_invalid_cache_ttl_fails_before_creating_data(tmp_path: Path, ttl: Any) -> None:
    data_dir = tmp_path / "data"
    with pytest.raises(ingestion.IngestionError, match="Cache TTL"):
        ingestion.ingest_data(data_dir, cache_ttl_seconds=ttl)
    assert not data_dir.exists()


def test_writer_lock_prevents_concurrent_refresh(tmp_path: Path) -> None:
    (tmp_path / ".ingestion.lock").write_text("already running", encoding="utf-8")
    with pytest.raises(ingestion.IngestionError, match="Ingestion lock exists"):
        ingestion.ingest_data(tmp_path)


@pytest.mark.parametrize("symbols", [(), ("AAPL", "aapl"), ("../AAPL",), ("AAPL/../../bad",)])
def test_reject_unsafe_or_duplicate_tickers(tmp_path: Path, symbols: tuple[str, ...]) -> None:
    with pytest.raises(ingestion.IngestionError):
        ingestion.ingest_data(tmp_path, symbols)


def test_retry_recovers_without_replacing_failure_with_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def operation() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise ConnectionError("temporary outage")
        return "authentic response"

    monkeypatch.setattr(ingestion.time, "sleep", lambda _: None)
    assert ingestion._retry(operation, label="test") == "authentic response"
    assert calls == 3


def test_financial_retry_uses_fresh_ticker_after_cached_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A yfinance ticker caches get_info failures, so retries must recreate it."""
    instances: list[object] = []
    sessions: list[object] = []

    class ValidationTicker:
        def __init__(self, symbol: str, *, session: object) -> None:
            self.symbol = symbol
            self.number = len(instances)
            instances.append(self)
            sessions.append(session)

        def history(self, **kwargs: Any) -> pd.DataFrame:
            if self.number == 0:
                raise ConnectionError("transient history request failure")
            assert kwargs["period"] == "1y"
            assert kwargs["auto_adjust"] is False
            assert kwargs["timeout"] == 20
            return validation_prices()

        def get_info(self) -> dict[str, Any]:
            if self.number == 2:
                return {}
            return {"symbol": self.symbol, "marketCap": 123, "currency": "USD"}

    monkeypatch.setattr(ingestion.yf, "Ticker", ValidationTicker)
    monkeypatch.setattr(ingestion.time, "sleep", lambda _: None)
    with ingestion.create_cached_session(tmp_path / "cache.sqlite") as session:
        prices, financials, _ = ingestion._download("TEST", ACQUIRED_AT, session=session)
        assert all(actual is session for actual in sessions)
    assert len(prices) == 32
    assert financials["marketCap"].iloc[0] == 123
    assert len(instances) == 4  # failed+recovered history, failed+recovered financial snapshot


def test_later_ticker_failure_keeps_previously_published_parquet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = tmp_path / "TEST_prices.parquet"
    previous = ingestion._normalize_prices(validation_prices(), "TEST")
    previous.to_parquet(original)
    original_bytes = original.read_bytes()

    def download(
        ticker: str,
        fetched_at: str,
        *,
        session: object,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        if ticker == "FAIL":
            raise ingestion.IngestionError("second ticker unavailable")
        info = {"symbol": ticker, "marketCap": 123, "currency": "USD"}
        return (
            ingestion._normalize_prices(validation_prices(), ticker),
            ingestion._normalize_financials(info, ticker, fetched_at),
            info,
        )

    monkeypatch.setattr(ingestion, "_download", download)
    with pytest.raises(ingestion.IngestionError, match="second ticker unavailable"):
        ingestion.ingest_data(tmp_path, ("TEST", "FAIL"))
    assert original.read_bytes() == original_bytes
    assert not (tmp_path / "manifest.json").exists()
