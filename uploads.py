"""Bound financial file imports and publish immutable combined retrieval snapshots.

This is a single-workspace store, not per-user storage. Use a durable POSIX
filesystem when multiple service instances share it; object-store FUSE mounts
are not a substitute for exclusive creation and atomic rename semantics.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
import unicodedata
import zipfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from config import Settings
from retriever import RetrievalError, SchemaRetriever, _manifest_documents, _read_file

LOGGER = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 4 * 1024 * 1024
MAX_ROWS = 100_000
MAX_COLUMNS = 128
MAX_CELLS = 1_000_000
MAX_EXPANDED_BYTES = 50 * 1024 * 1024
MAX_WORKSPACE_BYTES = 512 * 1024 * 1024
MAX_ACTIVE_BYTES = 64 * 1024 * 1024
MAX_VERSIONS = 32
# Longer than any admitted request, so no running query can still pin a version
# that was superseded this long ago.
REFRESH_RETENTION_SECONDS = 3600
_REFRESH_MARKER = "managed-refresh"
_NUMERIC = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")
_INTEGER = re.compile(r"[+-]?\d+\Z")
_DATE_COLUMNS = {"date", "datetime", "timestamp", "asof", "tradedate", "transactiondate"}


class UploadError(ValueError):
    """A deliberately safe, user-facing file validation or workspace error."""


class UploadBusy(UploadError):
    """Another publication holds the workspace's exclusive writer lock."""


class UploadLimitError(UploadError):
    """An input, table, or retained workspace exceeds a configured hard limit."""


def _display_name(filename: str) -> str:
    """Keep a display label, never a client-controlled filesystem path."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(char for char in name if not unicodedata.category(char).startswith("C")).strip()
    if not name or len(name) > 128:
        raise UploadError("Use a filename containing 1 to 128 visible characters.")
    return name


def _table_rows(rows: Iterator[Sequence[Any]]) -> tuple[pd.DataFrame, list[str]]:
    """Validate table shape before constructing a bounded DataFrame."""
    try:
        raw_header = next(rows)
    except StopIteration:
        raise UploadError("The file is empty. Include a header row and financial data.") from None
    if not 1 <= len(raw_header) <= MAX_COLUMNS:
        raise UploadLimitError(f"Files must contain between 1 and {MAX_COLUMNS} columns.")
    header = [str(value).strip() if value is not None else "" for value in raw_header]
    if any(not name or len(name) > 256 or "\x00" in name for name in header):
        raise UploadError("Every column needs a nonempty header of at most 256 characters.")
    if len(set(header)) != len(header):
        raise UploadError("Column headers must be unique after trimming spaces.")
    values: list[list[Any]] = []
    empty_rows = 0
    for row_number, row in enumerate(rows, start=1):
        if row_number > MAX_ROWS or row_number * len(header) > MAX_CELLS:
            raise UploadLimitError("Files are limited to 100,000 rows and 1,000,000 data cells.")
        if not row or all(item is None or item == "" for item in row):
            empty_rows += 1
            continue
        if len(row) != len(header):
            raise UploadError("Every data row must have the same number of fields as the header.")
        if len(values) >= MAX_ROWS or (len(values) + 1) * len(header) > MAX_CELLS:
            raise UploadLimitError("Files are limited to 100,000 rows and 1,000,000 data cells.")
        cleaned: list[Any] = []
        for item in row:
            if isinstance(item, str):
                if len(item) > 4096 or "\x00" in item:
                    raise UploadError(
                        "Text cells must contain at most 4096 characters and no NUL bytes."
                    )
                item = item if item.strip() else None
            cleaned.append(item)
        values.append(cleaned)
    if not values:
        raise UploadError(
            "The file has no data rows. Include at least one numeric financial column."
        )
    warnings = [f"Ignored {empty_rows} completely empty rows."] if empty_rows else []
    # Infer types only in _typed_frame. Eager NumPy inference turns integer
    # columns containing blanks into floats, losing precision and null masks.
    return pd.DataFrame(values, columns=header, dtype=object), warnings


def _csv_frame(content: bytes) -> tuple[pd.DataFrame, list[str]]:
    """Read UTF-8 CSV with a bounded, explicit rectangular table contract."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise UploadError("Save CSV files as UTF-8, or upload an Excel workbook instead.") from None
    try:
        try:
            dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel
        return _table_rows(iter(csv.reader(io.StringIO(text), dialect=dialect, strict=True)))
    except csv.Error:
        raise UploadError(
            "The CSV could not be read. Check its delimiters and quoted fields."
        ) from None


def _xlsx_frame(content: bytes) -> tuple[pd.DataFrame, list[str]]:
    """Read only a bounded first worksheet; never evaluate formulas or external links."""
    from openpyxl import load_workbook

    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = archive.infolist()
            if len(members) > 1000 or sum(item.file_size for item in members) > MAX_EXPANDED_BYTES:
                raise UploadLimitError("The expanded Excel workbook exceeds the 50 MiB limit.")
            names = [item.filename.lower() for item in members]
            if any("vbaproject" in name or "externallinks/" in name for name in names):
                raise UploadError("Remove macros and external workbook links before uploading.")
            if any(item.flag_bits & 1 for item in members):
                raise UploadError("Password-protected Excel files are not supported.")
        workbook = load_workbook(
            io.BytesIO(content), read_only=True, data_only=False, keep_links=False
        )
        try:
            if not workbook.worksheets:
                raise UploadError("The workbook contains no worksheets.")
            sheet = workbook.worksheets[0]
            if (sheet.max_row or 0) > MAX_ROWS + 1 or (sheet.max_column or 0) > MAX_COLUMNS:
                raise UploadLimitError("Excel sheets are limited to 100,000 rows and 128 columns.")
            # Do not trust worksheet dimensions to truncate data. The streaming
            # table reader enforces physical row/cell bounds, including gaps.
            sheet.reset_dimensions()

            def rows() -> Iterator[list[Any]]:
                width: int | None = None
                for row in sheet.iter_rows():
                    if len(row) > MAX_COLUMNS:
                        raise UploadLimitError("Excel sheets are limited to 128 columns.")
                    if any(cell.data_type == "f" for cell in row):
                        raise UploadError(
                            "Excel formulas are not accepted. "
                            "Save calculated values and upload again."
                        )
                    if any(cell.data_type == "e" for cell in row):
                        raise UploadError("Resolve Excel error cells before uploading.")
                    values = [cell.value for cell in row]
                    if width is None:
                        width = len(values)
                    # Read-only Excel omits trailing empty cells in each row.
                    # Preserve them as nulls instead of rejecting ordinary sheets.
                    yield values + [None] * max(0, width - len(values))

            frame, warnings = _table_rows(rows())
            if len(workbook.worksheets) > 1:
                warnings.append(
                    "Only the first worksheet was imported. Export other sheets separately."
                )
            return frame, warnings
        finally:
            workbook.close()
    except UploadError:
        raise
    except Exception as exc:
        raise UploadError(
            "The Excel workbook could not be read. Save it as a valid .xlsx file."
        ) from exc


def _xls_frame(content: bytes) -> tuple[pd.DataFrame, list[str]]:
    """Read legacy Excel stored values without recalculating formulas or fetching links."""
    import xlrd

    try:
        workbook = xlrd.open_workbook(file_contents=content, on_demand=True)
        try:
            if not workbook.nsheets:
                raise UploadError("The workbook contains no worksheets.")
            sheet = workbook.sheet_by_index(0)
            if sheet.nrows > MAX_ROWS + 1 or sheet.ncols > MAX_COLUMNS:
                raise UploadLimitError("Excel sheets are limited to 100,000 rows and 128 columns.")

            def rows() -> Iterator[list[Any]]:
                for row in sheet.get_rows():
                    values: list[Any] = []
                    for cell in row:
                        if cell.ctype == xlrd.XL_CELL_ERROR:
                            raise UploadError("Resolve Excel error cells before uploading.")
                        if cell.ctype == xlrd.XL_CELL_DATE:
                            values.append(xlrd.xldate_as_datetime(cell.value, workbook.datemode))
                        elif cell.ctype in {xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK}:
                            values.append(None)
                        elif cell.ctype == xlrd.XL_CELL_BOOLEAN:
                            values.append(bool(cell.value))
                        else:
                            values.append(cell.value)
                    yield values

            frame, warnings = _table_rows(rows())
            warnings.append(
                "Legacy Excel stored values were imported; formulas are not recalculated."
            )
            if workbook.nsheets > 1:
                warnings.append(
                    "Only the first worksheet was imported. Export other sheets separately."
                )
            return frame, warnings
        finally:
            workbook.release_resources()
    except UploadError:
        raise
    except Exception as exc:
        raise UploadError(
            "The Excel workbook could not be read. Save it as a valid .xls or .xlsx file."
        ) from exc


def _typed_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str | None], list[str]]:
    """Infer whole-column types without filling null financial observations with zero."""
    dates: dict[str, str | None] = {"date_column": None, "date_start": None, "date_end": None}
    warnings: list[str] = []
    numeric_columns = 0
    for column in frame.columns:
        series = frame[column]
        present = series.dropna()
        normalized_name = re.sub(r"[^a-z]", "", str(column).lower())
        date_values = bool(len(present)) and all(
            isinstance(item, (datetime, date)) for item in present
        )
        iso_values = bool(len(present)) and all(
            isinstance(item, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[T ].*)?", item.strip())
            for item in present
        )
        if date_values or (normalized_name in _DATE_COLUMNS and iso_values):
            try:
                converted = pd.to_datetime(
                    series, format="ISO8601" if iso_values else None, utc=True
                )
                frame[column] = converted
                if dates["date_column"] is None:
                    dates = {
                        "date_column": str(column),
                        "date_start": converted.min().date().isoformat(),
                        "date_end": converted.max().date().isoformat(),
                    }
                continue
            except (ValueError, OverflowError):
                warnings.append(
                    "A date column could not be parsed; its original values were retained as text."
                )
        if len(present) and all(not isinstance(item, bool) for item in present):
            strings = [str(item).strip() for item in present]
            if any(
                value.lower() in {"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
                for value in strings
            ):
                raise UploadError(
                    "Numeric columns cannot contain infinity. Use blanks for missing values."
                )
            # Preserve identifiers such as account 00123 rather than stripping zeros.
            leading_zero = any(re.fullmatch(r"[+-]?0\d+", value) for value in strings)
            if all(_NUMERIC.fullmatch(value) for value in strings) and not leading_zero:
                for value in strings:
                    if _INTEGER.fullmatch(value) and not -(2**63) <= int(value) <= 2**64 - 1:
                        raise UploadError(
                            "Integer values must fit within 64 bits; "
                            "preserve larger identifiers as text."
                        )
                try:
                    numbers = pd.to_numeric(series, errors="raise", dtype_backend="pyarrow")
                    if not all(math.isfinite(float(item)) for item in numbers.dropna()):
                        raise UploadError("Numeric columns must contain finite values.")
                    frame[column] = numbers
                    numeric_columns += 1
                    continue
                except (ValueError, OverflowError) as exc:
                    if isinstance(exc, UploadError):
                        raise
                    raise UploadError("A numeric column could not be represented safely.") from exc
        if pd.api.types.is_bool_dtype(series.dtype) or (
            len(present) and all(isinstance(item, bool) for item in present)
        ):
            frame[column] = series.astype("boolean[pyarrow]")
        else:
            frame[column] = series.astype("string[pyarrow]")
    if not numeric_columns:
        raise UploadError(
            "Include at least one numeric financial column, such as Amount or Revenue."
        )
    if dates["date_column"] is None:
        warnings.append(
            "No unambiguous date column was found; answers use the upload snapshot date."
        )
    return frame.convert_dtypes(dtype_backend="pyarrow"), dates, warnings


class UploadStore:
    """Publish complete snapshots so requests never mix different data/index revisions."""

    def __init__(self, base_settings: Settings, workspace_dir: Path) -> None:
        """Configure source data and a private writable POSIX workspace."""
        self.base_settings = base_settings
        self.workspace_dir = Path(workspace_dir).expanduser().resolve()
        if self.workspace_dir in {
            base_settings.data_dir.resolve(),
            base_settings.index_dir.resolve(),
        }:
            raise UploadError(
                "Upload storage must be separate from the managed data and index directories."
            )

    def snapshot_settings(self) -> Settings:
        """Pin one validated pointer; its immutable directories remain valid during queries."""
        pointer = self.workspace_dir / "current.json"
        if not pointer.exists() and not pointer.is_symlink():
            return self.base_settings
        try:
            raw = json.loads(_read_file(pointer, 1024))
            version = raw["version"]
            if not isinstance(version, str) or not re.fullmatch(r"[a-f0-9]{32}", version):
                raise ValueError("invalid version")
            directory = self.workspace_dir / "versions" / version
            if directory.is_symlink() or not directory.is_dir():
                raise ValueError("invalid snapshot directory")
            for child in (directory / "data", directory / "index"):
                if child.is_symlink() or not child.is_dir():
                    raise ValueError("invalid snapshot contents")
            return replace(
                self.base_settings, data_dir=directory / "data", index_dir=directory / "index"
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise UploadError(
                "The upload workspace is invalid. Contact the operator to restore it."
            ) from exc

    @contextmanager
    def _writer(self) -> Iterator[None]:
        """Use exclusive filesystem creation, including across API worker processes."""
        self.workspace_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock = self.workspace_dir / ".upload.lock"
        try:
            handle = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            raise UploadBusy("Another upload is being published. Retry shortly.") from None
        try:
            with os.fdopen(handle, "w") as writer:
                writer.write(str(os.getpid()))
                writer.flush()
            yield
        finally:
            lock.unlink(missing_ok=True)

    def _stored_bytes(self) -> int:
        """Count all retained versions, rejecting symlinks rather than traversing them."""
        total = 0
        for path in self.workspace_dir.rglob("*"):
            if path.is_symlink():
                raise UploadError("The upload workspace contains unsupported symbolic links.")
            if path.is_file():
                total += path.stat().st_size
        return total

    def _sources(self) -> list[tuple[Path, dict[str, Any]]]:
        """Merge current managed data with previous uploads, preserving source timestamps."""
        sources: list[tuple[Path, dict[str, Any]]] = []
        base = self.base_settings
        manifest = base.data_dir / "manifest.json"
        try:
            if manifest.exists() or manifest.is_symlink():
                documents, _, _ = _manifest_documents(base.data_dir)
                sources.extend((base.data_dir, dict(doc.metadata)) for doc in documents)
            elif (
                any(base.data_dir.glob("*.parquet")) or (base.index_dir / "metadata.json").exists()
            ):
                raise UploadError(
                    "Managed financial data is incomplete. Restore its manifest before uploading."
                )
            active = self.snapshot_settings()
            if active.data_dir != base.data_dir:
                previous = SchemaRetriever.load(active.data_dir, active.index_dir)
                sources.extend(
                    (active.data_dir, dict(doc.metadata))
                    for doc in previous.retrieve("uploaded financial datasets", k=128)
                    if doc.metadata["kind"] == "custom"
                )
        except (OSError, RetrievalError) as exc:
            raise UploadError(
                "Existing financial data or upload indexes failed validation. Contact the operator."
            ) from exc
        return sources

    def _prune_refreshes(self, versions: Path) -> None:
        """Drop superseded refresh-only versions; upload versions are always retained.

        Every version carries all earlier uploads forward, so a refresh-only
        version holds nothing unique. The pointer's age bounds how recently any
        other version was active, protecting queries that still pin one.
        """
        pointer = self.workspace_dir / "current.json"
        if not pointer.is_file():
            return
        if time.time() - pointer.stat().st_mtime < REFRESH_RETENTION_SECONDS:
            return
        active = self.snapshot_settings().data_dir.parent
        for version in versions.iterdir():
            if version != active and (version / _REFRESH_MARKER).is_file():
                shutil.rmtree(version, ignore_errors=True)

    def _admit(self) -> tuple[Path, int]:
        """Enforce retained-workspace limits before preparing another version."""
        versions = self.workspace_dir / "versions"
        versions.mkdir(exist_ok=True, mode=0o700)
        self._prune_refreshes(versions)
        if len(list(versions.iterdir())) >= MAX_VERSIONS:
            raise UploadLimitError(
                "This workspace has reached its 32-upload snapshot limit. "
                "Ask the operator to archive it."
            )
        retained_bytes = self._stored_bytes()
        if retained_bytes >= MAX_WORKSPACE_BYTES:
            raise UploadLimitError("The retained upload workspace exceeds its 512 MiB limit.")
        return versions, retained_bytes

    def refresh_managed_data(self) -> bool:
        """Republish current managed data alongside existing uploads.

        Returns False when nothing was uploaded yet or the active version already
        holds the current managed data. Running queries keep their pinned version.
        """
        pointer = self.workspace_dir / "current.json"
        if not pointer.exists() and not pointer.is_symlink():
            return False
        with self._writer():
            sources = self._sources()
            managed = [entry for _, entry in sources if entry["kind"] != "custom"]
            try:
                documents, _, _ = _manifest_documents(self.snapshot_settings().data_dir)
            except RetrievalError as exc:
                raise UploadError("The active upload version failed validation.") from exc
            published = [
                dict(doc.metadata) for doc in documents if doc.metadata["kind"] != "custom"
            ]
            if managed == published:
                return False
            versions, retained_bytes = self._admit()
            self._publish(
                versions, sources, retained_bytes, datetime.now(UTC).isoformat(), refresh=True
            )
            LOGGER.info("Republished %d managed datasets with uploads", len(managed))
            return True

    def add_upload(self, filename: str, content: bytes) -> dict[str, Any]:
        """Convert, validate and index a file before atomically making it available."""
        if not isinstance(filename, str) or not isinstance(content, bytes):
            raise UploadError("Provide a CSV or Excel file.")
        if not content:
            raise UploadError("The file is empty.")
        if len(content) > MAX_UPLOAD_BYTES:
            raise UploadLimitError("Files must be 4 MiB or smaller.")
        display_name = _display_name(filename)
        suffix = Path(display_name).suffix.lower()
        readers = {".csv": _csv_frame, ".xlsx": _xlsx_frame, ".xls": _xls_frame}
        if suffix not in readers:
            raise UploadError("Supported files are .csv, .xlsx and .xls.")
        with self._writer():
            versions, retained_bytes = self._admit()
            frame, warnings = readers[suffix](content)
            frame, dates, type_warnings = _typed_frame(frame)
            warnings.extend(type_warnings)
            sources = self._sources()
            if len(sources) >= 128:
                raise UploadLimitError("The combined workspace is limited to 128 datasets.")
            uploaded_at = datetime.now(UTC).isoformat()
            upload_id = uuid4().hex
            filename_on_disk = f"upload_{upload_id}.parquet"

            def write_upload(data: Path, active_bytes: int) -> dict[str, Any]:
                table = pa.Table.from_pandas(frame, preserve_index=False)
                target = data / filename_on_disk
                pq.write_table(table, target, compression="zstd")
                size = target.stat().st_size
                if size > 50_000_000 or active_bytes + size > MAX_ACTIVE_BYTES:
                    raise UploadLimitError(
                        "Converted data exceeds the supported Parquet workspace size."
                    )
                return {
                    "ticker": "U" + upload_id[:14].upper(),
                    "kind": "custom",
                    "file": filename_on_disk,
                    "format": "parquet",
                    "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                    "rows": len(frame),
                    "columns": [
                        {"name": field.name, "dtype": str(field.type), "nullable": field.nullable}
                        for field in table.schema
                    ],
                    "display_name": display_name,
                    "upload_id": upload_id,
                    "source": "user_upload",
                    "fetched_at": uploaded_at,
                    "description": (
                        f"User-uploaded financial data: {display_name}. "
                        "Not verified Yahoo Finance data."
                    ),
                    **dates,
                }

            entry = self._publish(
                versions, sources, retained_bytes, uploaded_at, write_upload=write_upload
            )[-1]
            LOGGER.info(
                "Published financial upload rows=%d columns=%d", len(frame), len(frame.columns)
            )
            return {
                "dataset": {
                    key: entry.get(key)
                    for key in (
                        "ticker",
                        "kind",
                        "rows",
                        "date_start",
                        "date_end",
                        "fetched_at",
                        "display_name",
                        "upload_id",
                    )
                }
                | {"filename": filename_on_disk},
                "warnings": warnings,
                "ready": True,
            }

    def _publish(
        self,
        versions: Path,
        sources: list[tuple[Path, dict[str, Any]]],
        retained_bytes: int,
        published_at: str,
        *,
        write_upload: Callable[[Path, int], dict[str, Any]] | None = None,
        refresh: bool = False,
    ) -> list[dict[str, Any]]:
        """Stage, index and atomically activate one complete version."""
        version = uuid4().hex
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=self.workspace_dir))
        destination = versions / version
        committed = False
        try:
            data, index = staging / "data", staging / "index"
            data.mkdir(mode=0o700)
            entries: list[dict[str, Any]] = []
            active_bytes = 0
            for source_dir, entry in sources:
                source_content = _read_file(source_dir / entry["file"], MAX_ACTIVE_BYTES)
                if hashlib.sha256(source_content).hexdigest() != entry["sha256"]:
                    raise UploadError(
                        "Financial data changed during the upload. "
                        "Retry after the refresh completes."
                    )
                active_bytes += len(source_content)
                if active_bytes > MAX_ACTIVE_BYTES:
                    raise UploadLimitError(
                        "The combined financial dataset exceeds its 64 MiB limit."
                    )
                (data / entry["file"]).write_bytes(source_content)
                entries.append(entry)
            if write_upload is not None:
                entries.append(write_upload(data, active_bytes))
            (data / "manifest.json").write_text(
                json.dumps(
                    {"schema_version": 2, "fetched_at": published_at, "datasets": entries},
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
            SchemaRetriever.build(data, index)
            if refresh:
                (staging / _REFRESH_MARKER).touch(mode=0o600)
            staged_bytes = sum(path.stat().st_size for path in staging.rglob("*") if path.is_file())
            if retained_bytes + staged_bytes + 1024 > MAX_WORKSPACE_BYTES:
                raise UploadLimitError(
                    "Publishing this file would exceed the 512 MiB retained workspace limit."
                )
            staging.rename(destination)
            pointer = self.workspace_dir / "current.json"
            with tempfile.NamedTemporaryFile(
                mode="w", dir=self.workspace_dir, prefix=".current-", delete=False
            ) as handle:
                pointer_temp = Path(handle.name)
                try:
                    json.dump({"version": version}, handle)
                    handle.flush()
                    os.fsync(handle.fileno())
                except BaseException:
                    pointer_temp.unlink(missing_ok=True)
                    raise
            try:
                pointer_temp.replace(pointer)
                committed = True
            finally:
                pointer_temp.unlink(missing_ok=True)
            return entries
        except UploadError:
            raise
        except (OSError, ValueError, RuntimeError, pa.ArrowException) as exc:
            raise UploadError(
                "The file could not be published. "
                "Existing data remains available; contact the operator."
            ) from exc
        finally:
            shutil.rmtree(staging, ignore_errors=True)
            if not committed:
                shutil.rmtree(destination, ignore_errors=True)
