"""Schema/index contract tests; fixtures are synthetic and never market inputs."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from retriever import RetrievalError, SchemaEmbeddings, SchemaRetriever


def make_manifest(data_dir: Path) -> dict:
    """Build explicitly synthetic one-row files for storage-validation tests."""
    data_dir.mkdir()
    entries = []
    for ticker in ("AAPL", "MSFT", "TSLA"):
        for kind in ("prices", "financials"):
            if kind == "prices":
                schema = pa.schema(
                    [
                        pa.field("Date", pa.timestamp("ns"), nullable=False),
                        pa.field("Close", pa.float64(), nullable=False),
                        pa.field("Volume", pa.int64(), nullable=False),
                    ]
                )
                table = pa.Table.from_pydict(
                    {"Date": [datetime(2000, 1, 1)], "Close": [1.0], "Volume": [1]},
                    schema=schema,
                )
            else:
                schema = pa.schema(
                    [
                        pa.field("FetchedAt", pa.timestamp("ns", tz="UTC"), nullable=False),
                        pa.field("marketCap", pa.int64(), nullable=True),
                    ]
                )
                table = pa.Table.from_pydict(
                    {"FetchedAt": [datetime(2000, 1, 2, tzinfo=UTC)], "marketCap": [1]},
                    schema=schema,
                )
            file = f"{ticker}_{kind}.parquet"
            pq.write_table(table, data_dir / file, compression="snappy")
            contents = (data_dir / file).read_bytes()
            entries.append(
                {
                    "ticker": ticker,
                    "kind": kind,
                    "file": file,
                    "format": "parquet",
                    "sha256": hashlib.sha256(contents).hexdigest(),
                    "rows": 1,
                    "columns": [
                        {"name": field.name, "dtype": str(field.type), "nullable": field.nullable}
                        for field in schema
                    ],
                    "date_start": "2000-01-01",
                    "date_end": "2000-01-01",
                    "currency": "USD",
                    "description": "Synthetic storage validation fixture, not market data",
                }
            )
    manifest = {
        "schema_version": 2,
        "fetched_at": "2000-01-02T00:00:00Z",
        "datasets": entries,
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_embeddings_are_stable_normalized_and_offline() -> None:
    vector = SchemaEmbeddings().embed_query("AAPL 30 day moving average")
    assert vector == SchemaEmbeddings().embed_documents(["AAPL 30 day moving average"])[0]
    assert np.linalg.norm(vector) == pytest.approx(1.0)
    assert all(value == 0 for value in SchemaEmbeddings().embed_query("the of"))


def test_index_roundtrip_and_ticker_filter(tmp_path: Path) -> None:
    data, index = tmp_path / "data", tmp_path / "index"
    make_manifest(data)
    built = SchemaRetriever.build(data, index)
    loaded = SchemaRetriever.load(data, index)
    query = "What is the 30-day moving average of AAPL?"
    assert built.retrieve(query) == loaded.retrieve(query)
    documents = loaded.retrieve(query)
    assert documents[0].metadata["kind"] == "prices"
    assert {document.metadata["ticker"] for document in documents} == {"AAPL"}
    assert (index / "index.faiss").is_file()
    assert not list(index.glob("*.pkl"))


def test_multiticker_coverage_even_with_small_k(tmp_path: Path) -> None:
    data = tmp_path / "data"
    make_manifest(data)
    retriever = SchemaRetriever.build(data, tmp_path / "index")
    documents = retriever.retrieve("Compare AAPL and MSFT returns", k=1)
    assert {document.metadata["ticker"] for document in documents} == {"AAPL", "MSFT"}
    for query in ("What is NVDA's moving average?", "$NVDA", "ticker nvda"):
        with pytest.raises(RetrievalError, match="NVDA"):
            retriever.retrieve(query)


def test_rejects_source_mutation_after_loading(tmp_path: Path) -> None:
    data = tmp_path / "data"
    make_manifest(data)
    retriever = SchemaRetriever.build(data, tmp_path / "index")
    (data / "AAPL_prices.parquet").write_text("tampered")
    with pytest.raises(RetrievalError, match="checksum"):
        retriever.retrieve("AAPL")
    with pytest.raises(RetrievalError, match="checksum"):
        SchemaRetriever.load(data, tmp_path / "index")


def test_rejects_corrupted_index_before_deserialization(tmp_path: Path) -> None:
    data, index = tmp_path / "data", tmp_path / "index"
    make_manifest(data)
    SchemaRetriever.build(data, index)
    (index / "index.faiss").write_bytes(b"not a faiss index")
    with pytest.raises(RetrievalError, match="checksum"):
        SchemaRetriever.load(data, index)


def test_rejects_changed_manifest_and_metadata(tmp_path: Path) -> None:
    data, index = tmp_path / "data", tmp_path / "index"
    manifest = make_manifest(data)
    SchemaRetriever.build(data, index)
    manifest["fetched_at"] = "2000-01-03T00:00:00Z"
    (data / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RetrievalError, match="manifest changed"):
        SchemaRetriever.load(data, index)


@pytest.mark.parametrize(
    "filename",
    ["../secret.parquet", "/tmp/secret.parquet", "nested/file.parquet", "C:\\secret.parquet"],
)
def test_rejects_path_traversal(tmp_path: Path, filename: str) -> None:
    data = tmp_path / "data"
    manifest = make_manifest(data)
    manifest["datasets"][0]["file"] = filename
    (data / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RetrievalError, match="unsafe"):
        SchemaRetriever.build(data, tmp_path / "index")


def test_rejects_symlink_source(tmp_path: Path) -> None:
    data = tmp_path / "data"
    make_manifest(data)
    target = data / "AAPL_prices.parquet"
    target.unlink()
    target.symlink_to(data / "MSFT_prices.parquet")
    with pytest.raises(RetrievalError, match="non-symlink"):
        SchemaRetriever.build(data, tmp_path / "index")


@pytest.mark.parametrize("query,k", [("", 4), ("AAPL", 0), ("AAPL", True)])
def test_rejects_invalid_query_arguments(tmp_path: Path, query: str, k: int) -> None:
    data = tmp_path / "data"
    make_manifest(data)
    retriever = SchemaRetriever.build(data, tmp_path / "index")
    with pytest.raises(RetrievalError):
        retriever.retrieve(query, k)


@pytest.mark.parametrize("acronym", ["ROI", "ROE", "ROA", "MACD", "VWAP"])
def test_finance_acronyms_are_not_unknown_tickers(tmp_path: Path, acronym: str) -> None:
    data = tmp_path / "data"
    make_manifest(data)
    retriever = SchemaRetriever.build(data, tmp_path / "index")
    documents = retriever.retrieve(f"Calculate AAPL {acronym}")
    assert {document.metadata["ticker"] for document in documents} == {"AAPL"}
    assert all(document.metadata["fetched_at"] == "2000-01-02T00:00:00Z" for document in documents)


@pytest.mark.parametrize("timestamp", [None, "not-a-date", "2000-01-01T00:00:00"])
def test_manifest_requires_timezone_aware_snapshot_date(tmp_path: Path, timestamp: str) -> None:
    data = tmp_path / "data"
    manifest = make_manifest(data)
    manifest["fetched_at"] = timestamp
    (data / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RetrievalError, match="fetched_at"):
        SchemaRetriever.build(data, tmp_path / "index")


@pytest.mark.parametrize("mutation", ["dtype", "nullable", "name", "rows"])
def test_rejects_parquet_schema_mismatch_even_with_valid_hash(
    tmp_path: Path, mutation: str
) -> None:
    data = tmp_path / "data"
    manifest = make_manifest(data)
    entry = manifest["datasets"][0]
    assert hashlib.sha256((data / entry["file"]).read_bytes()).hexdigest() == entry["sha256"]
    if mutation == "rows":
        entry["rows"] += 1
    else:
        entry["columns"][0][mutation] = {"dtype": "string", "nullable": True, "name": "WrongDate"}[
            mutation
        ]
    (data / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RetrievalError, match="Parquet .* mismatch"):
        SchemaRetriever.build(data, tmp_path / "index")


def test_rejects_invalid_parquet_footer_with_matching_hash(tmp_path: Path) -> None:
    data = tmp_path / "data"
    manifest = make_manifest(data)
    entry = manifest["datasets"][0]
    invalid = b"not a parquet file"
    (data / entry["file"]).write_bytes(invalid)
    entry["sha256"] = hashlib.sha256(invalid).hexdigest()
    (data / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RetrievalError, match="Invalid Parquet metadata"):
        SchemaRetriever.build(data, tmp_path / "index")


def test_legacy_csv_manifest_explains_migration(tmp_path: Path) -> None:
    data = tmp_path / "data"
    manifest = make_manifest(data)
    manifest["schema_version"] = 1
    (data / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RetrievalError, match="Legacy CSV.*rerun.*ingest.*index"):
        SchemaRetriever.build(data, tmp_path / "index")


def test_context_preserves_arrow_types_and_nullability(tmp_path: Path) -> None:
    data = tmp_path / "data"
    make_manifest(data)
    retriever = SchemaRetriever.build(data, tmp_path / "index")
    documents = retriever.retrieve("AAPL prices and financials")
    by_kind = {document.metadata["kind"]: document for document in documents}
    assert "Date (timestamp[ns], nullable=False)" in by_kind["prices"].page_content
    assert "FetchedAt (timestamp[ns, tz=UTC], nullable=False)" in by_kind["financials"].page_content
    assert "marketCap (int64, nullable=True)" in by_kind["financials"].page_content
    assert all(document.metadata["format"] == "parquet" for document in documents)
