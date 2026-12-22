"""Retrieve financial dataset schemas with a local LangChain FAISS store.

Embeddings use deterministic, normalized feature hashing: a small offline lexical
retriever, not a neural semantic model. No market rows or API keys are embedded.
Persistence uses FAISS plus JSON, never LangChain's pickle-based loading API.
Treat the index directory as application-owned, not as an import format for
untrusted FAISS binaries.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import os
import re
import stat
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

LOGGER = logging.getLogger(__name__)
_INDEX_VERSION = 2
_DIMENSIONS = 1024
_MAX_MANIFEST_BYTES = 2_000_000
_MAX_INDEX_BYTES = 16_000_000
_MAX_DATASET_BYTES = 50_000_000
_MAX_DATASETS = 128
# Below this many named stocks, supply every dataset each one has. Prices and
# fundamentals are small, and guessing between them loses answerable questions.
_MAX_FULL_COVERAGE_TICKERS = 8
_COMPANY_SUFFIXES = frozenset(
    ["ag", "co", "company", "corp", "corporation", "group", "holdings", "inc"]
    + ["incorporated", "limited", "llc", "ltd", "nv", "plc", "sa"]
)
_TOKEN = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")
_STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "could",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "of",
        "on",
        "or",
        "please",
        "show",
        "that",
        "the",
        "their",
        "these",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "which",
        "with",
        "would",
        "you",
        "your",
    ]
)
_NON_TICKER_WORDS = _STOP_WORDS | frozenset(
    [
        "adj",
        "adjusted",
        "average",
        "annual",
        "annualized",
        "ask",
        "calculate",
        "compare",
        "correlation",
        "csv",
        "parquet",
        "daily",
        "data",
        "date",
        "day",
        "days",
        "download",
        "drawdown",
        "ebitda",
        "ema",
        "eps",
        "financial",
        "financials",
        "find",
        "growth",
        "high",
        "historical",
        "history",
        "latest",
        "low",
        "ma",
        "market",
        "max",
        "mean",
        "median",
        "min",
        "month",
        "monthly",
        "moving",
        "net",
        "numpy",
        "open",
        "pandas",
        "pe",
        "percent",
        "performance",
        "price",
        "prices",
        "quantile",
        "ratio",
        "return",
        "returns",
        "revenue",
        "risk",
        "rolling",
        "schema",
        "sma",
        "standard",
        "stock",
        "stocks",
        "sum",
        "total",
        "trailing",
        "usd",
        "value",
        "var",
        "volatility",
        "volume",
        "week",
        "weekly",
        "year",
        "yearly",
        "yoy",
        "ytd",
        "eur",
        "gbp",
        "cagr",
        "rsi",
        "roi",
        "roe",
        "roa",
        "macd",
        "vwap",
        "sharpe",
        "djia",
        "nasdaq",
        "nyse",
    ]
)


class RetrievalError(ValueError):
    """The financial context or its persisted index cannot be trusted or used."""


class SchemaEmbeddings(Embeddings):
    """Stable signed feature hashing with L2 normalization for schema search."""

    def __init__(self, dimensions: int = _DIMENSIONS) -> None:
        """Create an offline embedder with a fixed, explicitly sized vocabulary."""
        if dimensions < 64:
            raise ValueError("Embedding dimensions must be at least 64")
        self.dimensions = dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed schema descriptions without network access or random state."""
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a query with the same normalization and vocabulary as documents."""
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        tokens = [token for token in _TOKEN.findall(text.lower()) if token not in _STOP_WORDS]
        # Explicit domain aliases improve common quantitative queries while keeping
        # the local lexical model transparent and deterministic.
        aliases = {
            "sma": ("close", "prices", "moving", "average"),
            "ema": ("close", "prices", "moving", "average"),
            "volatility": ("close", "prices", "returns"),
            "drawdown": ("close", "prices"),
            "financials": ("fundamentals",),
            "fundamental": ("financials", "fundamentals"),
            "moving": ("close", "prices"),
            "return": ("close", "prices", "returns"),
        }
        expanded = tokens + [alias for token in tokens for alias in aliases.get(token, ())]
        features = expanded + [f"{left} {right}" for left, right in itertools.pairwise(tokens)]
        vector = np.zeros(self.dimensions, dtype=np.float32)
        for feature in set(features):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            position = int.from_bytes(digest[:4], "little") % self.dimensions
            vector[position] += 1.0 if digest[4] & 1 else -1.0
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector.tolist()


def _read_file(path: Path, limit: int) -> bytes:
    """Read bounded regular files, refusing symlinks and changing oversized artifacts."""
    if path.is_symlink() or not path.is_file():
        raise RetrievalError(f"Expected a regular, non-symlink file: {path.name}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        with os.fdopen(os.open(path, flags), "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise RetrievalError(f"Expected a regular, non-symlink file: {path.name}")
            if info.st_size > limit:
                raise RetrievalError(f"File exceeds the supported size: {path.name}")
            content = handle.read(limit + 1)
    except OSError as exc:
        raise RetrievalError(f"Cannot read source artifact: {path.name}") from exc
    if len(content) > limit:
        raise RetrievalError(f"File exceeds the supported size: {path.name}")
    return content


def _validate_parquet_metadata(data: bytes, entry: dict[str, Any]) -> None:
    """Compare the bounded, checksum-verified Parquet footer with its declared schema.

    No row values are read or embedded. A BufferReader pins parsing to the same
    exact bytes whose SHA-256 was checked, independent of concurrent file writes.
    """
    try:
        with pq.ParquetFile(
            pa.BufferReader(data),
            thrift_string_size_limit=1_000_000,
            thrift_container_size_limit=100_000,
        ) as parquet:
            columns = [
                {"name": field.name, "dtype": str(field.type), "nullable": field.nullable}
                for field in parquet.schema_arrow
            ]
            if columns != entry["columns"]:
                raise RetrievalError(
                    f"Parquet schema mismatch for {entry['file']}; ingest and rebuild the index"
                )
            if parquet.metadata.num_rows != entry["rows"]:
                raise RetrievalError(
                    f"Parquet row count mismatch for {entry['file']}; ingest and rebuild the index"
                )
    except (pa.ArrowException, OSError, ValueError) as exc:
        if isinstance(exc, RetrievalError):
            raise
        raise RetrievalError(f"Invalid Parquet metadata for {entry['file']}") from exc


def _json_object(raw: bytes, label: str) -> dict[str, Any]:
    """Parse a strict top-level JSON object with useful diagnostics."""
    try:
        result = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise RetrievalError(f"Invalid JSON in {label}") from exc
    if not isinstance(result, dict):
        raise RetrievalError(f"Expected a JSON object in {label}")
    return result


def _company_alias(name: str) -> str:
    """Reduce a registered name such as ``Tesla, Inc.`` to what people call it."""
    words = re.findall(r"[^\s,]+", name)
    if words and words[0].lower() == "the":
        words = words[1:]
    while len(words) > 1 and words[-1].lower().replace(".", "") in _COMPANY_SUFFIXES:
        words.pop()
    alias = " ".join(words).removesuffix(".com").removesuffix(".")
    return alias if len(alias) >= 3 else ""


def _company_name(data: bytes, entry: dict[str, Any]) -> str:
    """Read the optional company name from an already verified fundamentals file."""
    if entry["kind"] != "financials" or entry["rows"] != 1:
        return ""
    if "shortName" not in {column["name"] for column in entry["columns"]}:
        return ""
    try:
        table = pq.read_table(pa.BufferReader(data), columns=["shortName"])
    except (pa.ArrowException, OSError) as exc:
        raise RetrievalError(f"Cannot read the company name in {entry['file']}") from exc
    name = table.column(0)[0].as_py()
    return name if isinstance(name, str) and name.isprintable() and len(name) <= 128 else ""


def _names_company(query: str, alias: str) -> bool:
    """Match whole names, ignoring lowercase words that merely look like one.

    ``Target`` is a company but ``target return`` is not, so lowercase only
    counts when the person typed the entire question in lowercase.
    """
    flags = re.IGNORECASE if query == query.lower() else 0
    pattern = re.escape(alias if not flags else alias.lower())
    return bool(alias) and bool(re.search(rf"(?<!\w){pattern}(?!\w)", query, flags))


def _dataset_document(entry: dict[str, Any]) -> Document:
    """Describe column types, units, temporal coverage and provenance."""
    columns = ", ".join(
        f"{column['name']} ({column['dtype']}, nullable={column['nullable']})"
        for column in entry["columns"]
    )
    currency = entry.get("currency") or "not supplied by source"
    description = entry.get("description") or "Source financial dataset"
    text = (
        f"Ticker: {entry['ticker']}. Dataset: {entry['kind']}. "
        f"File: {entry['file']}. Format: Parquet (PyArrow). "
        f"Rows: {entry['rows']}. Columns: {columns}. "
        f"Date coverage: {entry.get('date_start')} through {entry.get('date_end')}. "
        f"Currency: {currency}. Fetched at: {entry.get('fetched_at')}. "
        f"Description: {description}. "
    )
    if entry["kind"] == "prices":
        text += (
            "Daily trading-session OHLCV prices. Yahoo Close is split-adjusted; "
            "Adj Close is adjusted for splits and dividends. Volume is shares. A 30-day moving "
            "average defaults to the last 30 trading observations, not calendar days. "
            "Prices can support returns, volatility, rolling means and drawdown."
        )
    elif entry["kind"] == "financials":
        text += (
            "Point-in-time basic financials/fundamentals snapshot, not historical "
            "point-in-time fundamentals or a basis for look-ahead-free backtests. "
            "Missing source values are unknown, not zero."
        )
    else:
        text += (
            f"User-uploaded dataset: {entry['display_name']}. "
            f"Upload identifier: {entry['upload_id']}. "
            f"Date column: {entry.get('date_column') or 'none identified'}. "
            "This is user-provided financial data, not Yahoo Finance data. "
            "Its columns are arbitrary: do not assume OHLCV, adjusted prices or a currency. "
            "Use the declared schema and retain null values as unknown. "
            "When date coverage is absent, as_of is the upload snapshot date, "
            "not a claim about when the underlying observations occurred."
        )
    return Document(id=entry["file"], page_content=text, metadata=dict(entry))


def _entry_timestamp(entry: dict[str, Any], fallback: str) -> str:
    """Preserve acquisition times when independently dated sources share a manifest."""
    value = entry.get("fetched_at", fallback)
    try:
        if not isinstance(value, str) or len(value) > 100:
            raise ValueError("invalid timestamp")
        if datetime.fromisoformat(value).tzinfo is None:
            raise ValueError("missing timezone")
    except ValueError as exc:
        raise RetrievalError("Dataset has no valid timezone-aware fetched_at timestamp") from exc
    return value


def _validate_custom_metadata(entry: dict[str, Any], column_names: set[str]) -> None:
    """Validate the bounded upload provenance generated by the ingestion service."""
    upload_id = entry.get("upload_id")
    name = entry.get("display_name")
    if (
        entry.get("source") != "user_upload"
        or not isinstance(upload_id, str)
        or not re.fullmatch(r"[a-f0-9]{32}", upload_id)
        or entry["file"] != f"upload_{upload_id}.parquet"
        or not isinstance(name, str)
        or not name.strip()
        or len(name) > 128
        or Path(name).name != name
        or "\\" in name
        or any(ord(character) < 32 for character in name)
    ):
        raise RetrievalError("Custom dataset has invalid upload provenance")
    description = entry.get("description", "")
    if not isinstance(description, str) or len(description) > 2000:
        raise RetrievalError("Custom dataset description is invalid")
    start, end, column = (entry.get("date_start"), entry.get("date_end"), entry.get("date_column"))
    if start is None and end is None:
        if column is not None and (not isinstance(column, str) or column not in column_names):
            raise RetrievalError("Custom date column is missing from the schema")
        return
    try:
        if (
            not isinstance(start, str)
            or not isinstance(end, str)
            or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", start)
            or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", end)
            or not isinstance(column, str)
            or column not in column_names
            or date.fromisoformat(start) > date.fromisoformat(end)
        ):
            raise ValueError("invalid date coverage")
    except ValueError as exc:
        raise RetrievalError("Custom dataset has invalid date coverage") from exc


def _manifest_documents(data_dir: Path) -> tuple[list[Document], str, dict[str, str]]:
    """Validate the manifest and every typed Parquet schema before retrieval."""
    manifest_bytes = _read_file(data_dir / "manifest.json", _MAX_MANIFEST_BYTES)
    manifest = _json_object(manifest_bytes, "manifest.json")
    entries = manifest.get("datasets")
    if manifest.get("schema_version") == 1:
        raise RetrievalError(
            "Legacy CSV manifest is unsupported; rerun `make run ARGS='ingest'` "
            "and `make run ARGS='index'` to migrate to typed Parquet"
        )
    if manifest.get("schema_version") != 2 or not isinstance(entries, list):
        raise RetrievalError("Unsupported or malformed Parquet data manifest")
    if not entries or len(entries) > _MAX_DATASETS:
        raise RetrievalError("Manifest must contain between 1 and 128 datasets")
    fetched_at = manifest.get("fetched_at")
    try:
        if not isinstance(fetched_at, str):
            raise ValueError("missing timestamp")
        timestamp = datetime.fromisoformat(fetched_at)
        if timestamp.tzinfo is None:
            raise ValueError("missing timezone")
    except ValueError as exc:
        raise RetrievalError("Manifest has no valid timezone-aware fetched_at timestamp") from exc
    filenames: set[str] = set()
    identities: set[tuple[str, str]] = set()
    documents: list[Document] = []
    companies: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise RetrievalError("Every manifest dataset must be an object")
        filename, ticker, kind = (entry.get(key) for key in ("file", "ticker", "kind"))
        if (
            not isinstance(filename, str)
            or not re.fullmatch(r"[A-Za-z0-9_.^-]+\.parquet", filename)
            or Path(filename).name != filename
            or filename in filenames
        ):
            raise RetrievalError("Manifest contains an unsafe or duplicate Parquet filename")
        if not isinstance(ticker, str) or not re.fullmatch(r"[A-Z0-9][A-Z0-9.^-]{0,14}", ticker):
            raise RetrievalError("Manifest contains an invalid ticker")
        if kind not in {"prices", "financials", "custom"} or (ticker, kind) in identities:
            raise RetrievalError("Manifest contains an invalid or duplicate dataset kind")
        if entry.get("format") != "parquet":
            raise RetrievalError("Manifest dataset format must be parquet; rerun ingest and index")
        rows = entry.get("rows")
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
            raise RetrievalError("Manifest dataset row count must be positive")
        columns = entry.get("columns")
        if not isinstance(columns, list) or not columns or len(columns) > 256:
            raise RetrievalError("Manifest dataset columns must be a nonempty list")
        names: set[str] = set()
        for column in columns:
            if not isinstance(column, dict) or any(
                not isinstance(column.get(key), str) or not column[key] or len(column[key]) > 256
                for key in ("name", "dtype")
            ):
                raise RetrievalError("Manifest dataset has malformed column metadata")
            if not isinstance(column.get("nullable"), bool):
                raise RetrievalError("Manifest column nullable must be a boolean")
            if column["name"] in names:
                raise RetrievalError("Manifest dataset has duplicate columns")
            names.add(column["name"])
        if kind == "custom":
            _validate_custom_metadata(entry, names)
        entry_fetched_at = _entry_timestamp(entry, fetched_at)
        checksum = entry.get("sha256")
        if not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum):
            raise RetrievalError("Manifest dataset has no valid SHA-256")
        data = _read_file(data_dir / filename, _MAX_DATASET_BYTES)
        if hashlib.sha256(data).hexdigest() != checksum:
            raise RetrievalError(
                f"Source checksum mismatch for {filename}; ingest and rebuild the index"
            )
        _validate_parquet_metadata(data, entry)
        if alias := _company_alias(_company_name(data, entry)):
            companies[ticker] = alias
        filenames.add(filename)
        identities.add((ticker, kind))
        documents.append(_dataset_document({**entry, "fetched_at": entry_fetched_at}))
    return documents, hashlib.sha256(manifest_bytes).hexdigest(), companies


def _atomic_write(path: Path, content: bytes) -> None:
    """Replace one index artifact without exposing a partially written file."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".quant-rag-", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.flush()
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class SchemaRetriever:
    """Search validated financial schemas using an offline LangChain FAISS index."""

    def __init__(
        self,
        store: FAISS,
        documents: list[Document],
        data_dir: Path,
        manifest_sha: str,
        companies: dict[str, str],
    ) -> None:
        """Store validated retrieval state; use ``build`` or ``load`` to construct."""
        self._store = store
        self._documents = documents
        self.data_dir = data_dir
        self._manifest_sha = manifest_sha
        self._companies = companies
        self.available_tickers = frozenset(str(doc.metadata["ticker"]) for doc in documents)

    @classmethod
    def build(cls, data_dir: Path, index_dir: Path) -> SchemaRetriever:
        """Build and atomically persist an index from validated source schemas."""
        data_dir, index_dir = Path(data_dir).resolve(), Path(index_dir).resolve()
        documents, manifest_sha, companies = _manifest_documents(data_dir)
        embeddings = SchemaEmbeddings()
        store = FAISS.from_documents(
            documents, embeddings, distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT
        )
        index_bytes = faiss.serialize_index(store.index).tobytes()
        metadata = {
            "version": _INDEX_VERSION,
            "embedding": "blake2b-signed-lexical-v1",
            "dimensions": _DIMENSIONS,
            "manifest_sha256": manifest_sha,
            "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
            "documents": [
                {"page_content": doc.page_content, "metadata": doc.metadata} for doc in documents
            ],
        }
        index_dir.mkdir(parents=True, exist_ok=True)
        # JSON is the commit marker. Concurrent or interrupted replacements fail
        # checksum validation instead of exposing an inconsistent index.
        _atomic_write(index_dir / "index.faiss", index_bytes)
        _atomic_write(
            index_dir / "metadata.json",
            json.dumps(metadata, indent=2, allow_nan=False).encode(),
        )
        LOGGER.info(
            "Built schema index with %d documents for %s",
            len(documents),
            sorted({d.metadata["ticker"] for d in documents}),
        )
        return cls(store, documents, data_dir, manifest_sha, companies)

    @classmethod
    def load(cls, data_dir: Path, index_dir: Path) -> SchemaRetriever:
        """Load a local index, rejecting stale sources and damaged index artifacts."""
        data_dir, index_dir = Path(data_dir).resolve(), Path(index_dir).resolve()
        documents, manifest_sha, companies = _manifest_documents(data_dir)
        metadata = _json_object(
            _read_file(index_dir / "metadata.json", _MAX_MANIFEST_BYTES),
            "index metadata",
        )
        if (
            metadata.get("version") != _INDEX_VERSION
            or metadata.get("embedding") != "blake2b-signed-lexical-v1"
            or metadata.get("dimensions") != _DIMENSIONS
            or metadata.get("manifest_sha256") != manifest_sha
        ):
            raise RetrievalError(
                "Index configuration or source manifest changed; rebuild the index"
            )
        expected_documents = [
            {"page_content": doc.page_content, "metadata": doc.metadata} for doc in documents
        ]
        if metadata.get("documents") != expected_documents:
            raise RetrievalError("Index document metadata does not match the source manifest")
        index_bytes = _read_file(index_dir / "index.faiss", _MAX_INDEX_BYTES)
        if hashlib.sha256(index_bytes).hexdigest() != metadata.get("index_sha256"):
            raise RetrievalError("Index checksum mismatch; rebuild the index")
        try:
            index = faiss.deserialize_index(np.frombuffer(index_bytes, dtype=np.uint8))
        except RuntimeError as exc:
            raise RetrievalError("Invalid FAISS index; rebuild the index") from exc
        if (
            not isinstance(index, faiss.IndexFlatIP)
            or index.d != _DIMENSIONS
            or index.ntotal != len(documents)
        ):
            raise RetrievalError("FAISS index dimensions or document count are invalid")
        vectors = index.reconstruct_n(0, index.ntotal)
        expected_vectors = np.asarray(
            SchemaEmbeddings().embed_documents([doc.page_content for doc in documents]),
            dtype=np.float32,
        )
        if not np.allclose(vectors, expected_vectors, rtol=1e-6, atol=1e-7):
            raise RetrievalError("FAISS vectors do not match the source schemas; rebuild the index")
        ids = {position: str(position) for position in range(len(documents))}
        store = FAISS(
            SchemaEmbeddings(),
            index,
            InMemoryDocstore({str(position): doc for position, doc in enumerate(documents)}),
            ids,
            distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
        )
        LOGGER.info("Loaded verified schema index with %d documents", len(documents))
        return cls(store, documents, data_dir, manifest_sha, companies)

    def _requested_tickers(self, query: str) -> set[str]:
        requested = {
            ticker
            for ticker in self.available_tickers
            if re.search(
                rf"(?<![A-Za-z0-9]){re.escape(ticker)}(?![A-Za-z0-9])",
                query,
                re.IGNORECASE,
            )
        }
        candidates = set(re.findall(r"\$([A-Za-z][A-Za-z0-9.-]{0,14})\b", query))
        candidates.update(
            re.findall(
                r"\b(?:ticker|symbol)\s+([A-Za-z][A-Za-z0-9.-]{0,14})\b",
                query,
                re.IGNORECASE,
            )
        )
        # In a custom workbook, an uppercase token can be a column, cost center,
        # or region. Only explicit ticker syntax is unambiguous in that context.
        if not any(doc.metadata["kind"] == "custom" for doc in self._documents):
            candidates.update(
                word
                for word in re.findall(
                    r"(?<![A-Za-z0-9])([A-Z][A-Z0-9.-]{1,14})(?![A-Za-z0-9])", query
                )
                if word.lower() not in _NON_TICKER_WORDS
            )
        unknown = {word.upper() for word in candidates} - self.available_tickers
        if unknown:
            raise RetrievalError(
                f"No ingested data for ticker(s): {', '.join(sorted(unknown))}. "
                f"Available tickers: {', '.join(sorted(self.available_tickers))}"
            )
        return requested

    def _named_companies(self, query: str) -> set[str]:
        """Find stocks mentioned by company name instead of by ticker."""
        return {ticker for ticker, alias in self._companies.items() if _names_company(query, alias)}

    def retrieve(self, query: str, k: int = 4) -> list[Document]:
        """Retrieve context, restricted to explicit tickers and verified source files.

        Explicit cashtags and ``ticker SYMBOL`` are always checked. Stock-like
        uppercase tokens are checked when no custom datasets are present. Named
        uploaded files and every explicit ticker retain coverage in mixed queries.
        """
        if not isinstance(query, str) or not query.strip() or len(query) > 20_000:
            raise RetrievalError("Query must contain between 1 and 20,000 characters")
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= _MAX_DATASETS:
            raise RetrievalError("Retrieval count must be between 1 and 128")
        # Catch a refresh or source mutation after this object was constructed.
        _, current_manifest_sha, _ = _manifest_documents(self.data_dir)
        if current_manifest_sha != self._manifest_sha:
            raise RetrievalError("Source manifest changed; rebuild and reload the index")
        tickers = self._requested_tickers(query)
        requested = tickers | self._named_companies(query)
        ranked = self._store.similarity_search(query, k=len(self._documents))
        query_lower = query.lower()
        named_custom = {
            doc.metadata["file"]
            for doc in self._documents
            if doc.metadata["kind"] == "custom"
            and any(
                str(name).lower() in query_lower
                for name in (
                    doc.metadata["display_name"],
                    doc.metadata["file"],
                    doc.metadata["upload_id"],
                )
            )
        }
        mentions_custom = bool(
            named_custom
            or re.search(
                r"\b(?:uploads?|uploaded|files?|spreadsheets?|custom)\b|\.xlsx?\b|\.csv\b",
                query_lower,
            )
        )
        if requested:
            ranked = [
                doc
                for doc in ranked
                if doc.metadata["ticker"] in requested
                # A company name can also be an ordinary word in someone's own file.
                or ((mentions_custom or not tickers) and doc.metadata["kind"] == "custom")
            ]
        required_files = set(named_custom)
        for ticker in requested:
            files = [doc.metadata["file"] for doc in ranked if doc.metadata["ticker"] == ticker]
            required_files.update(
                files if len(requested) <= _MAX_FULL_COVERAGE_TICKERS else files[:1]
            )
        if mentions_custom and not named_custom:
            custom = next((doc for doc in ranked if doc.metadata["kind"] == "custom"), None)
            if custom is not None:
                required_files.add(custom.metadata["file"])
        required = [doc for doc in ranked if doc.metadata["file"] in required_files]
        selected_files = required_files | {
            doc.metadata["file"]
            for doc in [item for item in ranked if item.metadata["file"] not in required_files][
                : max(0, k - len(required))
            ]
        }
        selected = [doc for doc in ranked if doc.metadata["file"] in selected_files]
        LOGGER.info(
            "Retrieved %d schemas for tickers %s",
            len(selected),
            sorted({d.metadata["ticker"] for d in selected}),
        )
        return selected
