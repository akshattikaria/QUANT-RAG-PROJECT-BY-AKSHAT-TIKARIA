"""Boundary tests use synthetic validation inputs, never demonstration market data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import data_ingestion as ingestion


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
    assert frame["Date"].iloc[0] == "2025-01-02"
    assert frame["Close"].iloc[0] == 101.0
    assert frame["Adj Close"].iloc[0] == 100.5
    assert frame["Volume"].dtype == np.dtype("int64")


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
    frame = ingestion._normalize_financials({"symbol": "TEST", "marketCap": 123}, "TEST", "now")
    assert frame["marketCap"].iloc[0] == 123
    assert pd.isna(frame["totalDebt"].iloc[0])
    with pytest.raises(ingestion.IngestionError):
        ingestion._normalize_financials({}, "TEST", "now")


def test_failed_refresh_does_not_replace_existing_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    previous = tmp_path / "manifest.json"
    previous.write_text('{"previous": true}', encoding="utf-8")

    def fail(*args: object) -> object:
        raise ingestion.IngestionError("provider unavailable")

    monkeypatch.setattr(ingestion, "_download", fail)
    with pytest.raises(ingestion.IngestionError, match="provider unavailable"):
        ingestion.ingest_data(tmp_path)
    assert json.loads(previous.read_text(encoding="utf-8")) == {"previous": True}
    assert not (tmp_path / ".ingestion.lock").exists()


def test_publication_has_verified_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def download(
        ticker: str, fetched_at: str
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
        info = {"symbol": ticker, "marketCap": 123, "currency": "USD", "financialCurrency": "USD"}
        return (
            ingestion._normalize_prices(validation_prices(), ticker),
            ingestion._normalize_financials(info, ticker, fetched_at),
            info,
        )

    monkeypatch.setattr(ingestion, "_download", download)
    manifest = ingestion.ingest_data(tmp_path, ("TEST",))
    assert manifest["schema_version"] == 1
    assert manifest["auto_adjust"] is False
    assert len(manifest["datasets"]) == 2
    for dataset in manifest["datasets"]:
        path = tmp_path / dataset["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == dataset["sha256"]
    assert (tmp_path / "TEST_prices.csv").exists()
    assert (tmp_path / "TEST_financials.csv").exists()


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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A yfinance ticker caches get_info failures, so retries must recreate it."""
    instances: list[object] = []

    class ValidationTicker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol
            self.number = len(instances)
            instances.append(self)

        def history(self, **kwargs: Any) -> pd.DataFrame:
            assert kwargs["period"] == "1y"
            assert kwargs["auto_adjust"] is False
            assert kwargs["timeout"] == 20
            return validation_prices()

        def get_info(self) -> dict[str, Any]:
            if self.number == 1:
                return {}
            return {"symbol": self.symbol, "marketCap": 123, "currency": "USD"}

    monkeypatch.setattr(ingestion.yf, "Ticker", ValidationTicker)
    monkeypatch.setattr(ingestion.time, "sleep", lambda _: None)
    prices, financials, _ = ingestion._download("TEST", "now")
    assert len(prices) == 32
    assert financials["marketCap"].iloc[0] == 123
    assert len(instances) == 3  # history, failed financial snapshot, recovered snapshot


def test_later_ticker_failure_keeps_previously_published_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = tmp_path / "TEST_prices.csv"
    original.write_text("previous successful dataset\n", encoding="utf-8")

    def download(
        ticker: str,
        fetched_at: str,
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
    assert original.read_text(encoding="utf-8") == "previous successful dataset\n"
    assert not (tmp_path / "manifest.json").exists()
