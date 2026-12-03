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
    # No credential is required: run_demo uses scripted LLM output, not fake prices.
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    settings = Settings(
        data_dir=tmp_path / "data",
        index_dir=tmp_path / "vector_store",
        model="not-used-by-scripted-demo",
        sandbox_image=os.getenv("QUANT_RAG_SANDBOX_IMAGE", "quant-rag-sandbox:local"),
        max_attempts=3,
        timeout_seconds=30,
    )
    manifest = ingest_data(settings.data_dir)
    assert manifest["tickers"] == list(DEFAULT_TICKERS)
    assert len(manifest["datasets"]) == 6
    assert all(
        dataset["source"] == "Yahoo Finance via yfinance" for dataset in manifest["datasets"]
    )
    SchemaRetriever.build(settings.data_dir, settings.index_dir)
    loaded = SchemaRetriever.load(settings.data_dir, settings.index_dir)
    documents = loaded.retrieve("What is the 30-day moving average of AAPL?")
    assert documents and {document.metadata["ticker"] for document in documents} == {"AAPL"}
    frame = pd.read_csv(settings.data_dir / "AAPL_prices.csv", parse_dates=["Date"])
    frame = frame.sort_values("Date")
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
