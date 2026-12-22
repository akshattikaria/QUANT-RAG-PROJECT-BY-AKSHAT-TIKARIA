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
import pyarrow as pa
import pyarrow.parquet as pq
import yfinance as yf  # type: ignore[import-untyped]

from yfinance_cache import CachedYFinanceSession, create_cached_session

LOGGER = logging.getLogger(__name__)
DEFAULT_TICKERS = ("AAPL", "MSFT", "TSLA")
PRICE_COLUMNS = ("Open", "High", "Low", "Close", "Adj Close", "Volume")
FINANCIAL_TEXT_FIELDS = (
    "shortName",
    "currency",
    "financialCurrency",
    "exchange",
    "sector",
    "industry",
)
FINANCIAL_INTEGER_FIELDS = (
    "marketCap",
    "sharesOutstanding",
    "totalRevenue",
    "netIncomeToCommon",
    "totalCash",
    "totalDebt",
)
FINANCIAL_FLOAT_FIELDS = (
    "trailingPE",
    "forwardPE",
    "priceToBook",
    "profitMargins",
    "beta",
    "dividendYield",
)
PRICE_SCHEMA = pa.schema(
    [pa.field("Date", pa.timestamp("ns"), nullable=False)]
    + [pa.field(name, pa.float64(), nullable=False) for name in PRICE_COLUMNS[:-1]]
    + [pa.field("Volume", pa.int64(), nullable=False)]
)
FINANCIAL_SCHEMA = pa.schema(
    [
        pa.field("Ticker", pa.string(), nullable=False),
        pa.field("FetchedAt", pa.timestamp("ns", tz="UTC"), nullable=False),
    ]
    + [pa.field(name, pa.string()) for name in FINANCIAL_TEXT_FIELDS]
    + [pa.field(name, pa.int64()) for name in FINANCIAL_INTEGER_FIELDS]
    + [pa.field(name, pa.float64()) for name in FINANCIAL_FLOAT_FIELDS]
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
    if any(int(value) > np.iinfo(np.int64).max for value in result["Volume"]):
        raise IngestionError(f"{ticker} history contains volume outside the int64 range")
    if (result["High"] < result[["Open", "Low", "Close"]].max(axis=1)).any():
        raise IngestionError(f"{ticker} history contains inconsistent daily highs")
    if (result["Low"] > result[["Open", "High", "Close"]].min(axis=1)).any():
        raise IngestionError(f"{ticker} history contains inconsistent daily lows")
    result["Volume"] = result["Volume"].astype("int64")
    for column in PRICE_COLUMNS[:-1]:
        result[column] = result[column].astype("float64")
    # Preserve the exchange's local trading date; UTC conversion can change it.
    dates = frame.index.tz_localize(None).normalize().astype("datetime64[ns]")
    result = result.reset_index(drop=True)
    result.insert(0, "Date", dates)
    result = result.sort_values("Date").reset_index(drop=True)
    if result["Date"].duplicated().any():
        raise IngestionError(f"{ticker} history contains duplicate trading dates")
    if len(result) < 30:
        raise IngestionError(f"{ticker} history has fewer than 30 trading observations")
    return result


def _normalize_financials(info: Mapping[str, Any], ticker: str, fetched_at: str) -> pd.DataFrame:
    """Validate scalar financial values and preserve nullable, explicit types.

    Acquisition time can represent retrieval from the HTTP cache and does not
    indicate that Yahoo refreshed the underlying market or reporting data.
    Numeric strings and mixed-type values are rejected instead of silently
    changing a numeric Parquet field to text or discarding genuine errors.
    """
    if not info:
        raise IngestionError(f"Yahoo Finance returned no usable basic financials for {ticker}")
    symbol = info.get("symbol", ticker)
    if not isinstance(symbol, str) or symbol.upper() != ticker:
        raise IngestionError(f"Yahoo Finance returned financials for a symbol other than {ticker}")
    try:
        acquired_at = pd.to_datetime(fetched_at, utc=True)
    except (ValueError, TypeError) as exc:
        raise IngestionError("Financial acquisition time must be an ISO timestamp") from exc
    if pd.isna(acquired_at):
        raise IngestionError("Financial acquisition time must not be missing")
    columns: dict[str, pd.Series[Any]] = {
        "Ticker": pd.Series([ticker], dtype="string"),
        "FetchedAt": pd.Series([acquired_at], dtype="datetime64[ns, UTC]"),
    }
    for key in FINANCIAL_TEXT_FIELDS:
        value = info.get(key)
        if value is not None and not isinstance(value, str):
            raise IngestionError(f"{ticker} financial field {key} must be text or null")
        columns[key] = pd.Series([value], dtype="string")
    for key in (*FINANCIAL_INTEGER_FIELDS, *FINANCIAL_FLOAT_FIELDS):
        value = info.get(key)
        if value is not None:
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise IngestionError(f"{ticker} financial field {key} must be numeric or null")
            if isinstance(value, (float, np.floating)) and not math.isfinite(value):
                raise IngestionError(f"{ticker} financial field {key} must be finite")
            if key in FINANCIAL_INTEGER_FIELDS:
                if int(value) != value or not -(2**63) <= int(value) < 2**63:
                    raise IngestionError(f"{ticker} financial field {key} must fit int64 exactly")
                value = int(value)
            else:
                try:
                    value = float(value)
                except OverflowError as exc:
                    raise IngestionError(f"{ticker} financial field {key} exceeds float64") from exc
                if not math.isfinite(value):
                    raise IngestionError(f"{ticker} financial field {key} must be finite")
        dtype = "Int64" if key in FINANCIAL_INTEGER_FIELDS else "Float64"
        columns[key] = pd.Series([value], dtype=dtype)
    if all(pd.isna(columns[key].iloc[0]) for key in ("marketCap", "totalRevenue")):
        raise IngestionError(f"Yahoo Finance returned no usable basic financials for {ticker}")
    return pd.DataFrame(columns)


def _download(
    ticker: str, fetched_at: str, *, session: CachedYFinanceSession
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Acquire a rolling year of observations and the latest financial snapshot.

    History requests use a 20-second HTTP timeout. ``get_info`` exposes no
    timeout parameter and uses yfinance's bounded 30-second HTTP timeouts;
    several requests may be necessary. Both operations have three attempts.
    A fresh ticker for each attempt avoids yfinance caching a failed response.
    """

    def history() -> pd.DataFrame:
        return _normalize_prices(
            yf.Ticker(ticker, session=session).history(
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
        info = yf.Ticker(ticker, session=session).get_info()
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
    """Build JSON-safe schema and provenance from the serialized Parquet schema."""
    dates = frame["Date"] if kind == "prices" else None
    schema = pq.read_schema(path)
    return {
        "ticker": ticker,
        "kind": kind,
        "file": path.name,
        "format": "parquet",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(frame),
        "columns": [
            {
                "name": field.name,
                "dtype": str(field.type),
                "nullable": field.nullable,
            }
            for field in schema
        ],
        "date_start": dates.iloc[0].date().isoformat() if dates is not None else None,
        "date_end": dates.iloc[-1].date().isoformat() if dates is not None else None,
        "currency": currency,
        "description": (
            f"{ticker} daily OHLCV prices for the last year, in {currency or 'provider currency'}. "
            "Close is split-adjusted; Adj Close is split-and-dividend-adjusted. "
            "A 30-day mean means 30 trading observations unless calendar days are requested. "
            "No missing sessions are filled."
            if kind == "prices"
            else f"{ticker} current basic financials from Yahoo Finance. "
            "Snapshot values are not historical observations. Missing values are typed nulls. "
            "FetchedAt records acquisition time, possibly from the HTTP cache; it is neither "
            "the source update time nor the financial reporting period. "
            "Monetary fundamentals use the provider's financialCurrency where available; "
            "marketCap uses the quoted currency. Ratios and margins are unitless."
        ),
        "source": "Yahoo Finance via yfinance",
    }


def ingest_data(
    data_dir: Path,
    tickers: Sequence[str] = DEFAULT_TICKERS,
    *,
    cache_path: Path | None = None,
    cache_ttl_seconds: int = 3600,
) -> dict[str, Any]:
    """Acquire genuine data through one cached session and publish typed Parquet.

    All provider requests and validation finish before any existing dataset is
    replaced. Parquet files are individually replaced atomically and the manifest
    is replaced last. Readers must verify manifest checksums; this detects a
    concurrent refresh or interruption during publication. A lock file prevents
    two ingestion processes from writing the same directory concurrently.

    Args:
        data_dir: Project data directory; created if necessary.
        tickers: Unique Yahoo equity symbols; defaults to AAPL, MSFT, and TSLA.
        cache_path: SQLite HTTP cache; defaults to ``../.cache/yfinance.sqlite``.
        cache_ttl_seconds: Maximum cache age for successful public market responses.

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
    if isinstance(cache_ttl_seconds, bool) or not isinstance(cache_ttl_seconds, int):
        raise IngestionError("Cache TTL must be a positive integer number of seconds")
    if cache_ttl_seconds <= 0:
        raise IngestionError("Cache TTL must be a positive integer number of seconds")
    destination = Path(data_dir).expanduser().resolve()
    response_cache = (
        Path(cache_path).expanduser().resolve()
        if cache_path is not None
        else destination.parent / ".cache" / "yfinance.sqlite"
    )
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
            "schema_version": 2,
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
            "http_cache": {
                "backend": "requests-cache SQLite",
                "ttl_seconds": cache_ttl_seconds,
                "timestamp_semantics": (
                    "fetched_at and FetchedAt record this acquisition, which can reuse successful "
                    "HTTP responses within the cache TTL. They do not assert source freshness. "
                    "The provider may itself return older market or reporting observations."
                ),
            },
            "datasets": [],
        }
        with (
            tempfile.TemporaryDirectory(prefix=".ingestion-", dir=destination) as temporary,
            create_cached_session(response_cache, expire_after=cache_ttl_seconds) as session,
        ):
            staging = Path(temporary)
            for ticker in symbols:
                LOGGER.info("Downloading one year of real market data for %s", ticker)
                prices, financials, info = _download(ticker, fetched_at, session=session)
                currency = info.get("currency")
                if not isinstance(currency, str):
                    currency = None
                for kind, frame in (("prices", prices), ("financials", financials)):
                    path = staging / f"{ticker}_{kind}.parquet"
                    schema = PRICE_SCHEMA if kind == "prices" else FINANCIAL_SCHEMA
                    table = pa.Table.from_pandas(
                        frame, schema=schema, preserve_index=False, safe=True
                    )
                    pq.write_table(table, path, compression="zstd", version="2.6")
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
