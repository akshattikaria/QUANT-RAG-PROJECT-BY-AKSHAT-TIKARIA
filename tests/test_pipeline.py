"""Opt-in real-yfinance and real-Docker pipeline; only LLM responses are scripted."""

from __future__ import annotations

import math
import os
from pathlib import Path

import pandas as pd
import pytest

from config import Settings
from data_ingestion import DEFAULT_TICKERS, ingest_data
from main import run_demo
from retriever import SchemaRetriever


@pytest.mark.live
@pytest.mark.skipif(
    os.getenv("QUANT_RAG_RUN_LIVE_TESTS") != "1",
    reason="Set QUANT_RAG_RUN_LIVE_TESTS=1 with Yahoo access and a built sandbox image",
)
def test_real_yfinance_to_faiss_to_repl_with_self_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Download all three equities and verify normal and repaired numerical execution."""
    import pyarrow.parquet as pq

    # No credential is required: run_demo uses scripted LLM output, not fake prices.
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    settings = Settings(
        data_dir=tmp_path / "data",
        index_dir=tmp_path / "vector_store",
        model="not-used-by-scripted-demo",
        sandbox_image=os.getenv("QUANT_RAG_SANDBOX_IMAGE", "quant-rag-sandbox:local"),
        max_attempts=3,
        timeout_seconds=30,
        cache_path=tmp_path / ".cache" / "yfinance.sqlite",
        cache_ttl_seconds=3600,
    )
    manifest = ingest_data(
        settings.data_dir,
        cache_path=settings.cache_path,
        cache_ttl_seconds=settings.cache_ttl_seconds,
    )
    assert manifest["schema_version"] == 2
    assert manifest["tickers"] == list(DEFAULT_TICKERS)
    assert len(manifest["datasets"]) == 6
    assert all(
        dataset["source"] == "Yahoo Finance via yfinance" for dataset in manifest["datasets"]
    )
    for dataset in manifest["datasets"]:
        assert dataset["format"] == "parquet"
        assert Path(dataset["file"]).suffix == ".parquet"
        schema = pq.read_schema(settings.data_dir / dataset["file"])
        assert dataset["columns"] == [
            {"name": field.name, "dtype": str(field.type), "nullable": field.nullable}
            for field in schema
        ]
    price_datasets = [dataset for dataset in manifest["datasets"] if dataset["kind"] == "prices"]
    assert len(price_datasets) == len(DEFAULT_TICKERS)
    assert {dataset["ticker"] for dataset in price_datasets} == set(DEFAULT_TICKERS)
    required_columns = {"Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"}
    price_frames: dict[str, pd.DataFrame] = {}
    for dataset in price_datasets:
        ticker = dataset["ticker"]
        prices = pd.read_parquet(settings.data_dir / dataset["file"])
        assert required_columns <= set(prices.columns), f"{ticker} price schema is incomplete"
        assert pd.api.types.is_datetime64_any_dtype(prices["Date"])
        assert str(prices["Volume"].dtype) == "int64"
        assert [column["name"] for column in dataset["columns"]] == list(prices.columns)
        assert dataset["rows"] == len(prices)
        # These three mature equities should have approximately a full trading year.
        # Fail acceptance if the provider silently returns only a short history.
        assert len(prices) >= 200, f"{ticker} returned fewer than 200 trading observations"
        assert prices["Date"].is_monotonic_increasing
        assert prices["Date"].is_unique
        first_date, last_date = prices["Date"].iloc[[0, -1]]
        assert (last_date - first_date).days >= 330, f"{ticker} returned truncated year coverage"
        assert dataset["date_start"] == first_date.strftime("%Y-%m-%d")
        assert dataset["date_end"] == last_date.strftime("%Y-%m-%d")
        price_frames[ticker] = prices
    SchemaRetriever.build(settings.data_dir, settings.index_dir)
    loaded = SchemaRetriever.load(settings.data_dir, settings.index_dir)
    documents = loaded.retrieve("What is the 30-day moving average of AAPL?")
    assert documents and {document.metadata["ticker"] for document in documents} == {"AAPL"}
    frame = price_frames["AAPL"]
    expected = math.fsum(float(value) for value in frame["Adj Close"].tail(30)) / 30
    for repair in (False, True):
        result = run_demo(settings, repair=repair)
        assert result["attempts"] == (2 if repair else 1)
        assert result["value"] == pytest.approx(expected, rel=1e-12, abs=1e-10)
        assert result["as_of"] == frame["Date"].iloc[-1].strftime("%Y-%m-%d")
        assert result["unit"] == "USD"
        assert result["validation"]["matched"] is True
        assert result["sources"]
        assert all(len(source["sha256"]) == 64 for source in result["sources"])
