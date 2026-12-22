"""Real file parsing and atomic publication with explicitly synthetic financial data."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from openpyxl import Workbook
from test_retriever import make_manifest

import uploads
from config import Settings
from retriever import SchemaRetriever
from uploads import UploadBusy, UploadError, UploadLimitError, UploadStore

CSV = b"Date,Revenue,Account\n2020-01-01,1.5,001\n2020-01-02,,002\n2020-01-03,3.5,003\n"


@pytest.fixture
def store(tmp_path: Path) -> UploadStore:
    """Use private temporary storage, never the project's production data."""
    settings = Settings(tmp_path / "data", tmp_path / "index", "unused", "unused", 2, 20)
    return UploadStore(settings, tmp_path / "workspace")


def excel_bytes(*, formula: bool = False, extra_sheet: bool = False) -> bytes:
    """Create a real XLSX payload in memory."""
    book = Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.append(["Date", "Revenue"])
    sheet.append(["2020-01-01", "=1+1" if formula else 2])
    sheet.append(["2020-01-02", 4])
    if extra_sheet:
        book.create_sheet("Ignored").append(["Other", "Data"])
    stream = io.BytesIO()
    book.save(stream)
    book.close()
    return stream.getvalue()


@pytest.mark.parametrize(
    "filename,content",
    [
        ("accounts.csv", CSV),
        ("accounts.xlsx", excel_bytes()),
        (
            "accounts.xls",
            (Path(__file__).parent / "fixtures/synthetic_financials.xls").read_bytes(),
        ),
    ],
)
def test_real_file_becomes_typed_verified_parquet(
    store: UploadStore, filename: str, content: bytes
) -> None:
    result = store.add_upload(filename, content)
    settings = store.snapshot_settings()
    dataset = result["dataset"]
    frame = pd.read_parquet(settings.data_dir / dataset["filename"])
    assert dataset["kind"] == "custom"
    assert dataset["display_name"] == filename
    assert pd.api.types.is_numeric_dtype(frame["Revenue"])
    assert pa.types.is_timestamp(
        pq.read_schema(settings.data_dir / dataset["filename"]).field("Date").type
    )
    if filename.endswith("csv"):
        assert frame["Revenue"].isna().sum() == 1
        assert frame["Account"].tolist() == ["001", "002", "003"]
    retriever = SchemaRetriever.load(settings.data_dir, settings.index_dir)
    documents = retriever.retrieve(f"Total REVENUE in {filename}")
    assert documents[0].metadata["source"] == "user_upload"
    expected_end = "2020-01-03" if filename.endswith("csv") else "2020-01-02"
    assert documents[0].metadata["date_end"] == expected_end


def test_first_sheet_warning_and_formula_rejection(store: UploadStore) -> None:
    result = store.add_upload("first.xlsx", excel_bytes(extra_sheet=True))
    assert any("first worksheet" in warning for warning in result["warnings"])
    before = store.snapshot_settings()
    with pytest.raises(UploadError, match="formulas"):
        store.add_upload("formula.xlsx", excel_bytes(formula=True))
    assert store.snapshot_settings() == before


def test_excel_missing_trailing_cells_remain_null(store: UploadStore) -> None:
    book = Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.append(["Revenue", "Cost"])
    sheet.append([100, 40])
    sheet.append([200, None])
    stream = io.BytesIO()
    book.save(stream)
    book.close()
    dataset = store.add_upload("nullable.xlsx", stream.getvalue())["dataset"]
    frame = pd.read_parquet(store.snapshot_settings().data_dir / dataset["filename"])
    assert frame["Cost"].isna().sum() == 1
    assert frame["Revenue"].sum() == 300


@pytest.mark.parametrize(
    "name,content",
    [
        ("empty.csv", b""),
        ("bad.csv", b"A,A\n1,2\n"),
        ("text.csv", b"Name\nhello\n"),
        ("uneven.csv", b"A,B\n1,2,3\n"),
        ("inf.csv", b"Revenue\nInfinity\n"),
        ("overflow.csv", b"Revenue\n1e999\n"),
        ("binary.csv", b"\xff\xfe\x00"),
        ("wrong.xlsx", b"not a workbook"),
        ("wrong.xls", b"not a workbook"),
        ("program.py", b"print(1)"),
    ],
)
def test_invalid_files_cannot_publish(store: UploadStore, name: str, content: bytes) -> None:
    with pytest.raises(UploadError):
        store.add_upload(name, content)
    assert store.snapshot_settings() == store.base_settings
    assert not (store.workspace_dir / ".upload.lock").exists()


def test_quotas_and_expanded_excel_are_enforced(
    store: UploadStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert uploads.MAX_UPLOAD_BYTES == 4 * 1024 * 1024
    with pytest.raises(UploadLimitError):
        store.add_upload("big.csv", b"x" * (uploads.MAX_UPLOAD_BYTES + 1))
    monkeypatch.setattr(uploads, "MAX_EXPANDED_BYTES", 32)
    with pytest.raises(UploadLimitError, match="expanded"):
        store.add_upload("compressed.xlsx", excel_bytes())
    monkeypatch.setattr(uploads, "MAX_ROWS", 1)
    with pytest.raises(UploadLimitError):
        store.add_upload("rows.csv", CSV)


def test_base_data_is_merged_and_old_queries_keep_their_snapshot(store: UploadStore) -> None:
    make_manifest(store.base_settings.data_dir)
    base_bytes = (store.base_settings.data_dir / "manifest.json").read_bytes()
    first = store.add_upload("revenue.csv", CSV)
    old = store.snapshot_settings()
    store.add_upload("costs.csv", b"Cost\n2\n4\n")
    latest = store.snapshot_settings()
    assert old.data_dir != latest.data_dir
    assert (
        len(SchemaRetriever.load(old.data_dir, old.index_dir).retrieve("available data", k=128))
        == 7
    )
    combined = SchemaRetriever.load(latest.data_dir, latest.index_dir)
    documents = combined.retrieve("Compare AAPL and revenue.csv")
    assert any(doc.metadata["ticker"] == "AAPL" for doc in documents)
    assert any(doc.metadata["file"] == first["dataset"]["filename"] for doc in documents)
    assert len(combined.retrieve("available data", k=128)) == 8
    assert (store.base_settings.data_dir / "manifest.json").read_bytes() == base_bytes


def test_failed_index_build_preserves_pointer_and_removes_staging(
    store: UploadStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.add_upload("first.csv", CSV)
    before = (store.workspace_dir / "current.json").read_bytes()

    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("synthetic publication failure")

    monkeypatch.setattr(SchemaRetriever, "build", broken)
    with pytest.raises(UploadError, match="could not be published"):
        store.add_upload("second.csv", CSV)
    assert (store.workspace_dir / "current.json").read_bytes() == before
    assert not list(store.workspace_dir.glob(".staging-*"))
    assert len(list((store.workspace_dir / "versions").iterdir())) == 1


def test_writer_lock_and_path_validation(store: UploadStore) -> None:
    with store._writer(), pytest.raises(UploadBusy):
        store.add_upload("parallel.csv", CSV)
    result = store.add_upload("../../accounts.csv", CSV)
    assert result["dataset"]["display_name"] == "accounts.csv"
    assert not (store.workspace_dir.parent / "accounts.csv").exists()
    pointer = store.workspace_dir / "current.json"
    pointer.write_text(json.dumps({"version": "../../outside"}))
    with pytest.raises(UploadError, match="invalid"):
        store.snapshot_settings()


def refresh_prices(store: UploadStore, rows: int) -> None:
    """Replace managed AAPL prices with a different synthetic revision."""
    data_dir = store.base_settings.data_dir
    path = data_dir / "AAPL_prices.parquet"
    frame = pd.read_parquet(path)
    pq.write_table(
        pa.Table.from_pandas(
            pd.concat([frame] * rows, ignore_index=True),
            schema=pq.read_schema(path),
            preserve_index=False,
        ),
        path,
    )
    manifest = json.loads((data_dir / "manifest.json").read_text())
    entry = next(item for item in manifest["datasets"] if item["file"] == path.name)
    entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    entry["rows"] = len(frame) * rows
    (data_dir / "manifest.json").write_text(json.dumps(manifest))


def test_refresh_without_uploads_does_not_create_a_workspace(store: UploadStore) -> None:
    make_manifest(store.base_settings.data_dir)
    assert store.refresh_managed_data() is False
    assert not store.workspace_dir.exists()


def test_refresh_publishes_new_managed_data_and_keeps_uploads(store: UploadStore) -> None:
    make_manifest(store.base_settings.data_dir)
    uploaded = store.add_upload("revenue.csv", CSV)["dataset"]["filename"]
    pinned = store.snapshot_settings()
    old_bytes = (pinned.data_dir / "AAPL_prices.parquet").read_bytes()
    assert store.refresh_managed_data() is False

    refresh_prices(store, 2)
    current_bytes = (store.base_settings.data_dir / "AAPL_prices.parquet").read_bytes()
    assert (store.snapshot_settings().data_dir / "AAPL_prices.parquet").read_bytes() == old_bytes
    assert store.refresh_managed_data() is True
    active = store.snapshot_settings()
    assert (active.data_dir / "AAPL_prices.parquet").read_bytes() == current_bytes
    documents = SchemaRetriever.load(active.data_dir, active.index_dir).retrieve("data", k=128)
    assert uploaded in {doc.metadata["file"] for doc in documents}
    # A query that started earlier still reads the exact version it pinned.
    assert (pinned.data_dir / "AAPL_prices.parquet").read_bytes() == old_bytes
    assert store.refresh_managed_data() is False


def test_repeated_refreshes_do_not_exhaust_the_version_limit(
    store: UploadStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_manifest(store.base_settings.data_dir)
    uploaded = store.add_upload("revenue.csv", CSV)["dataset"]["filename"]
    upload_version = store.snapshot_settings().data_dir.parent
    refresh_prices(store, 2)
    assert store.refresh_managed_data()
    first_refresh = store.snapshot_settings().data_dir.parent
    refresh_prices(store, 2)
    assert store.refresh_managed_data()
    assert first_refresh.is_dir(), "recently superseded versions may still be in use"

    monkeypatch.setattr(uploads, "MAX_VERSIONS", 4)
    for _ in range(4):
        pointer = store.workspace_dir / "current.json"
        aged = pointer.stat().st_mtime - uploads.REFRESH_RETENTION_SECONDS - 1
        os.utime(pointer, (aged, aged))
        refresh_prices(store, 2)
        assert store.refresh_managed_data()
    assert not first_refresh.exists()
    assert upload_version.is_dir()
    assert (store.snapshot_settings().data_dir / uploaded).is_file()
