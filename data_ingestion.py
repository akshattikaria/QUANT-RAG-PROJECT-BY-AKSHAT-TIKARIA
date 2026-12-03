"""Download and validate real Yahoo Finance observations for quantitative analysis.

Yahoo's ``Close`` is split-adjusted; ``Adj Close`` also includes dividend
adjustments.  ``auto_adjust=False`` preserves that distinction. Fundamentals
are a point-in-time snapshot, not a historical series or point-in-time backtest
dataset. No missing observations or financial values are fabricated.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf  # type: ignore[import-untyped]

LOGGER = logging.getLogger(__name__)
DEFAULT_TICKERS = ("AAPL", "MSFT", "TSLA")
PRICE_COLUMNS = ("Open", "High", "Low", "Close", "Adj Close", "Volume")
FUNDAMENTAL_FIELDS = (
    "shortName",
    "currency",
    "financialCurrency",
    "exchange",
    "sector",
    "industry",
    "marketCap",
    "sharesOutstanding",
    "trailingPE",
    "forwardPE",
    "priceToBook",
    "totalRevenue",
    "netIncomeToCommon",
    "profitMargins",
    "totalCash",
    "totalDebt",
    "beta",
    "dividendYield",
)


class IngestionError(RuntimeError):
    """Raised when authentic financial data cannot be acquired or validated."""


def _retry[T](operation: Callable[[], T], *, label: str, attempts: int = 3) -> T:
    """Retry transient provider failures without substituting observations."""
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as exc:
            LOGGER.error("%s failed on attempt %d/%d: %s", label, attempt, attempts, exc)
            if attempt == attempts:
                raise IngestionError(f"{label} failed after {attempts} attempts") from exc
            time.sleep(2 ** (attempt - 1))
    raise AssertionError("unreachable")


def _normalize_prices(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Return a sorted daily table, rejecting missing or inconsistent prices."""
    if frame.empty:
        raise IngestionError(f"Yahoo Finance returned no historical prices for {ticker}")
    missing = set(PRICE_COLUMNS).difference(frame.columns)
    if missing:
        raise IngestionError(f"{ticker} history is missing columns: {sorted(missing)}")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise IngestionError(f"{ticker} history does not have a date index")
    if frame.index.hasnans:
        raise IngestionError(f"{ticker} history contains missing trading dates")
    result = frame.loc[:, list(PRICE_COLUMNS)].copy()
    for column in PRICE_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    values = result.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise IngestionError(f"{ticker} history contains missing or non-finite observations")
    if (result[list(PRICE_COLUMNS[:-1])] <= 0).any().any():
        raise IngestionError(f"{ticker} history contains non-positive stock prices")
    if (result["Volume"] < 0).any() or (result["Volume"] % 1 != 0).any():
        raise IngestionError(f"{ticker} history contains invalid volume")
    if (result["High"] < result[["Open", "Low", "Close"]].max(axis=1)).any():
        raise IngestionError(f"{ticker} history contains inconsistent daily highs")
    if (result["Low"] > result[["Open", "High", "Close"]].min(axis=1)).any():
        raise IngestionError(f"{ticker} history contains inconsistent daily lows")
    result["Volume"] = result["Volume"].astype("int64")
    # Preserve the exchange's local trading date; UTC conversion can change it.
    result.insert(0, "Date", frame.index.strftime("%Y-%m-%d"))
    result = result.sort_values("Date").reset_index(drop=True)
    if result["Date"].duplicated().any():
        raise IngestionError(f"{ticker} history contains duplicate trading dates")
    if len(result) < 30:
        raise IngestionError(f"{ticker} history has fewer than 30 trading observations")
    return result


def _normalize_financials(info: Mapping[str, Any], ticker: str, fetched_at: str) -> pd.DataFrame:
    """Keep a scalar snapshot and retain unavailable fundamentals as nulls."""
    if not info or not any(info.get(key) is not None for key in ("marketCap", "totalRevenue")):
        raise IngestionError(f"Yahoo Finance returned no usable basic financials for {ticker}")
    if info.get("symbol", ticker).upper() != ticker:
        raise IngestionError(f"Yahoo Finance returned financials for a symbol other than {ticker}")
    row: dict[str, Any] = {"Ticker": ticker, "FetchedAt": fetched_at}
    for key in FUNDAMENTAL_FIELDS:
        value = info.get(key)
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        if not isinstance(value, (str, int, float, bool, type(None))):
            value = None
        row[key] = value
    return pd.DataFrame([row])


def _download(ticker: str, fetched_at: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Acquire a rolling year of observations and the latest financial snapshot.

    History requests use a 20-second HTTP timeout. ``get_info`` exposes no
    timeout parameter and uses yfinance's bounded 30-second HTTP timeouts;
    several requests may be necessary. Both operations have three attempts.
    A fresh ticker for each attempt avoids yfinance caching a failed response.
    """

    def history() -> pd.DataFrame:
        return _normalize_prices(
            yf.Ticker(ticker).history(
                period="1y",
                interval="1d",
                auto_adjust=False,
                actions=False,
                raise_errors=True,
                timeout=20,
            ),
            ticker,
        )

    def financials() -> tuple[pd.DataFrame, dict[str, Any]]:
        info = yf.Ticker(ticker).get_info()
        if not isinstance(info, dict):
            raise IngestionError(f"{ticker} financials response is not an object")
        return _normalize_financials(info, ticker, fetched_at), info

    prices = _retry(history, label=f"Download {ticker} historical prices")
    basics, info = _retry(financials, label=f"Download {ticker} basic financials")
    return prices, basics, info


def _describe_dataset(
    path: Path,
    frame: pd.DataFrame,
    *,
    ticker: str,
    kind: str,
    currency: str | None,
) -> dict[str, Any]:
    """Build JSON-safe schema and provenance metadata for a published CSV."""
    dates = frame["Date"] if kind == "prices" else None
    return {
        "ticker": ticker,
        "kind": kind,
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(frame),
        "columns": [
            {"name": str(name), "dtype": str(dtype)} for name, dtype in frame.dtypes.items()
        ],
        "date_start": str(dates.iloc[0]) if dates is not None else None,
        "date_end": str(dates.iloc[-1]) if dates is not None else None,
        "currency": currency,
        "description": (
            f"{ticker} daily OHLCV prices for the last year, in {currency or 'provider currency'}. "
            "Close is split-adjusted; Adj Close is split-and-dividend-adjusted. "
            "A 30-day mean means 30 trading observations unless calendar days are requested. "
            "No missing sessions are filled."
            if kind == "prices"
            else f"{ticker} current basic financials from Yahoo Finance. "
            "Snapshot values are not historical observations. Missing values are empty CSV cells. "
            "FetchedAt records acquisition time, not the financial reporting period. "
            "Monetary fundamentals use the provider's financialCurrency where available; "
            "marketCap uses the quoted currency. Ratios and margins are unitless."
        ),
        "source": "Yahoo Finance via yfinance",
    }


def ingest_data(data_dir: Path, tickers: Sequence[str] = DEFAULT_TICKERS) -> dict[str, Any]:
    """Download genuine financial CSVs and publish their checked manifest.

    All provider requests and validation finish before any existing dataset is
    replaced. CSV files are individually replaced atomically and the manifest
    is replaced last. Readers must verify manifest checksums; this detects a
    concurrent refresh or interruption during publication. A lock file prevents
    two ingestion processes from writing the same directory concurrently.

    Args:
        data_dir: Project data directory; created if necessary.
        tickers: Unique Yahoo equity symbols; defaults to AAPL, MSFT, and TSLA.

    Returns:
        The schema/provenance manifest also saved to ``manifest.json``.

    Raises:
        IngestionError: Data is unavailable, invalid, or ingestion is in progress.
        OSError: The destination cannot be written.
    """
    symbols = tuple(symbol.strip().upper() for symbol in tickers)
    if not symbols or len(symbols) != len(set(symbols)):
        raise IngestionError("Provide at least one unique ticker")
    if any(not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}", symbol) for symbol in symbols):
        raise IngestionError("Tickers must be equity symbols without path separators")
    destination = Path(data_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    lock_path = destination / ".ingestion.lock"
    try:
        lock = lock_path.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise IngestionError(
            f"Ingestion lock exists at {lock_path}; "
            "ensure no ingestion is running before removing it"
        ) from exc
    try:
        fetched_at = datetime.now(UTC).isoformat()
        with lock:
            lock.write(fetched_at)
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "fetched_at": fetched_at,
            "source": "Yahoo Finance via yfinance",
            "yfinance_version": yf.__version__,
            "requested_period": "1y",
            "period_semantics": (
                "Yahoo Finance rolling one-calendar-year request; only observed exchange trading "
                "sessions are included. date_start/date_end record actual returned coverage. "
                "The latest daily bar may be incomplete during a trading session. "
                "Basic financials are the latest available snapshot, not a one-year time series."
            ),
            "interval": "1d",
            "auto_adjust": False,
            "tickers": list(symbols),
            "datasets": [],
        }
        with tempfile.TemporaryDirectory(prefix=".ingestion-", dir=destination) as temporary:
            staging = Path(temporary)
            for ticker in symbols:
                LOGGER.info("Downloading one year of real market data for %s", ticker)
                prices, financials, info = _download(ticker, fetched_at)
                currency = info.get("currency")
                if not isinstance(currency, str):
                    currency = None
                for kind, frame in (("prices", prices), ("financials", financials)):
                    path = staging / f"{ticker}_{kind}.csv"
                    frame.to_csv(path, index=False, lineterminator="\n")
                    manifest["datasets"].append(
                        _describe_dataset(path, frame, ticker=ticker, kind=kind, currency=currency)
                    )
                LOGGER.info(
                    "Validated %d daily observations and financials for %s", len(prices), ticker
                )
            staged_manifest = staging / "manifest.json"
            staged_manifest.write_text(
                json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            for dataset in manifest["datasets"]:
                (staging / dataset["file"]).replace(destination / dataset["file"])
            staged_manifest.replace(destination / "manifest.json")
        LOGGER.info("Published %d validated datasets to %s", len(manifest["datasets"]), destination)
        return manifest
    finally:
        lock_path.unlink(missing_ok=True)
