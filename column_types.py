"""Read the numbers, percentages and dates people actually type into spreadsheets.

A column is converted only when every value fits one interpretation. Anything that
could mean two things, such as 03/04/2026, stays text and is reported, because a
confidently wrong number is worse than a missing one.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

import pandas as pd


class UploadError(ValueError):
    """A deliberately safe, user-facing file validation or workspace error."""


MAX_HINT_CHARS = 1200
_MISSING = frozenset(["n/a", "na", "#n/a", "nan", "null", "none", "-", "--", "–", "—"])
_INFINITE = frozenset(["inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"])
_INTEGER = re.compile(r"-?\d+")
_IDENTIFIER = re.compile(r"[+-]?0\d+")
_PLAIN = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
# 1,234,567.89 and the Indian 12,34,567.89.
_COMMA_GROUPS = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?:\.\d*)?")
_DOT_GROUPS = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?")
_COMMA_DECIMAL = re.compile(r"\d+(?:,\d+)?")
_SPACE_GROUPS = re.compile(r"\d{1,3}(?: \d{3})+([.,]\d+)?")
_CODES = "USD|EUR|GBP|INR|JPY|CNY|AUD|CAD|CHF|SGD|AED"
_CURRENCY = rf"(?:US|CA|AU|NZ|HK|[ACS])?\$|[€£¥₹]|Rs\.?|(?:{_CODES})"
_PREFIX = re.compile(rf"({_CURRENCY})\s*(?=[\d.+-])")
_SUFFIX = re.compile(rf"(?<=[\d.])\s*({_CURRENCY})$")
_SAME_CURRENCY = {"₹": "INR", "Rs": "INR", "Rs.": "INR", "€": "EUR", "£": "GBP", "US$": "USD"}
_TOTAL = re.compile(r"(?:grand\s+|sub[\s-]?)?totals?\s*:?", re.IGNORECASE)
_ISO = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ].*)?")
_TIME = r"(?:[T ]+(?P<h>\d{1,2}):(?P<mi>\d{2})(?::(?P<s>\d{2}))?\s*(?P<ap>[AaPp][Mm])?)?"
_NUMERIC_DATE = re.compile(
    rf"(?P<a>\d{{1,2}})(?P<sep>[/.-])(?P<b>\d{{1,2}})(?P=sep)(?P<y>\d{{4}}|\d{{2}}){_TIME}"
)
_NAMED_DATES = [
    re.compile(rf"(?P<y>\d{{4}})[/.](?P<m>\d{{1,2}})[/.](?P<d>\d{{1,2}}){_TIME}"),
    re.compile(
        r"(?P<d>\d{1,2})(?:st|nd|rd|th)?[\s/-]*(?P<name>[A-Za-z]{3,9})\.?,?[\s/-]+"
        rf"(?P<y>\d{{4}}|\d{{2}}){_TIME}"
    ),
    re.compile(
        r"(?P<name>[A-Za-z]{3,9})\.?\s+(?P<d>\d{1,2})(?:st|nd|rd|th)?,?\s+(?P<y>\d{4})" + _TIME
    ),
    re.compile(r"(?P<name>[A-Za-z]{3,9})\.?[\s-]+(?P<y>\d{4})"),
]
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august"] + [
    "september",
    "october",
    "november",
    "december",
]


@dataclass(frozen=True)
class Number:
    """One cell as plain decimal text under each number style that accepts it."""

    point: str | None
    comma: str | None
    percent: bool = False
    currency: str | None = None


@dataclass
class ColumnReading:
    """What a column became, with one real example when its text was changed."""

    name: str
    type: str
    note: str | None = None


@dataclass
class TypedTable:
    """Typed data plus everything the person and the model should know about it."""

    frame: pd.DataFrame
    dates: dict[str, str | None]
    columns: list[ColumnReading]
    warnings: list[str] = field(default_factory=list)
    hints: str = ""


def _quote(value: object) -> str:
    """Show a short, single-line sample of someone's cell."""
    text = " ".join("".join(char if char.isprintable() else " " for char in str(value)).split())
    return f'"{text[:40]}…"' if len(text) > 40 else f'"{text}"'


def _is_missing(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() in _MISSING


def parse_number(value: Any) -> Number | None:
    """Read one cell as a number, or return None when it is something else."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    if not isinstance(value, str):
        text = repr(value)
        return Number(text, text) if math.isfinite(value) else None
    text = value.strip().replace("\u00a0", " ").replace("\u202f", " ").replace("\u2212", "-")
    if len(text) > 64 or not any(char.isdigit() for char in text):
        return None
    signs = 0
    if text.startswith("(") and text.endswith(")"):
        text, signs = text[1:-1].strip(), 1
    percent = text.endswith("%")
    text = text.removesuffix("%").rstrip()

    def take_sign(remaining: str) -> str:
        nonlocal signs
        if remaining[:1] in {"+", "-"}:
            signs += remaining[0] == "-"
            return remaining[1:].lstrip()
        return remaining

    text = take_sign(text)
    currency = None
    if match := _PREFIX.match(text):
        currency, text = match[1], take_sign(text[match.end() :])
    elif match := _SUFFIX.search(text):
        currency, text = match[1], text[: match.start()]
    if text.endswith("-"):
        text, signs = text[:-1].rstrip(), signs + 1
    if signs > 1 or (percent and currency):
        return None
    point = comma = None
    if _PLAIN.fullmatch(text):
        point = text
    elif _COMMA_GROUPS.fullmatch(text):
        point = text.replace(",", "")
    if _DOT_GROUPS.fullmatch(text) or _COMMA_DECIMAL.fullmatch(text):
        comma = text.replace(".", "").replace(",", ".")
    if match := _SPACE_GROUPS.fullmatch(text):
        joined, decimals = text.replace(" ", ""), match[1] or ""
        point = None if "," in decimals else joined
        comma = None if "." in decimals else joined.replace(",", ".")
    if point is None and comma is None:
        return None
    sign = "-" if signs else ""
    scale = (lambda t: format(Decimal(t).scaleb(-2), "f")) if percent else (lambda t: t)
    return Number(
        None if point is None else sign + scale(point),
        None if comma is None else sign + scale(comma),
        percent,
        _SAME_CURRENCY.get(currency, currency) if currency else None,
    )


def _build_date(parts: dict[str, str | None], month: int, day: int) -> datetime | None:
    year = int(parts["y"] or 0)
    if len(parts["y"] or "") == 2:
        year += 2000 if year < 70 else 1900
    hour, half = int(parts.get("h") or 0), (parts.get("ap") or "").lower()
    if half:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if half == "pm" else 0)
    try:
        return datetime(
            year, month, day, hour, int(parts.get("mi") or 0), int(parts.get("s") or 0), tzinfo=UTC
        )
    except ValueError:
        return None


def parse_date(value: Any, *, day_first: bool | None = None) -> datetime | None:
    """Read one date. A numeric day/month order must be supplied, never assumed."""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=UTC)
    if not isinstance(value, str) or not 6 <= len(value.strip()) <= 40:
        return None
    text = value.strip()
    if _ISO.fullmatch(text):
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    if match := _numeric_date(text):
        if day_first is None:
            return None
        first, second = int(match["a"]), int(match["b"])
        month, day = (second, first) if day_first else (first, second)
        return _build_date(match.groupdict(), month, day)
    for pattern in _NAMED_DATES:
        if not (match := pattern.fullmatch(text)):
            continue
        parts = match.groupdict()
        if parts.get("m"):
            month = int(parts["m"])
        else:
            name = parts["name"].lower()
            names = [full for full in _MONTHS if full.startswith("sep" if name == "sept" else name)]
            if len(names) != 1:
                return None
            month = _MONTHS.index(names[0]) + 1
        return _build_date(parts, month, int(parts.get("d") or 1))
    return None


def _numeric_date(value: Any) -> re.Match[str] | None:
    """Match 31/01/2026-style text; dotted dates need a full year to rule out versions."""
    if not isinstance(value, str):
        return None
    match = _NUMERIC_DATE.fullmatch(value.strip())
    return None if match and match["sep"] == "." and len(match["y"]) == 2 else match


def _day_first(values: Sequence[Any]) -> bool | None:
    """Use values above 12 to prove the order; None means unproven or contradictory."""
    pairs = [(int(m["a"]), int(m["b"])) for value in values if (m := _numeric_date(value))]
    day, month = any(a > 12 for a, _ in pairs), any(b > 12 for _, b in pairs)
    return None if day == month else day


class _Column:
    """One column's distinct values and their candidate readings."""

    def __init__(self, series: pd.Series) -> None:
        self.name = str(series.name)
        self.series = series
        # Reading each distinct value once keeps large repetitive files fast. Types
        # are part of the key because True == 1 in Python.
        distinct = {
            (type(item), item): item for item in series if item is not None and item == item
        }
        self.values = [item for item in distinct.values() if not _is_missing(item)]
        self.missing = [item for item in distinct.values() if _is_missing(item)]
        self.numbers = {(type(item), item): parse_number(item) for item in self.values}
        found = [number for number in self.numbers.values() if number]
        self.is_numeric = bool(found) and len(found) == len(self.values)
        self.point_ok = self.is_numeric and all(n.point is not None for n in found)
        self.comma_ok = self.is_numeric and all(n.comma is not None for n in found)
        self.styles_differ = any(n.point != n.comma for n in found)
        self.is_identifier = any(
            isinstance(item, str) and _IDENTIFIER.fullmatch(item.strip()) for item in self.values
        )
        self.numeric_dates = [item for item in self.values if _numeric_date(item)]
        self.day_first = _day_first(self.numeric_dates)

    def convert(self, reader: Callable[[Any], Any]) -> list[Any]:
        """Apply a reader to every row, keeping blanks and missing markers null."""
        cache = {(type(item), item): reader(item) for item in self.values}
        return [
            None if item is None or item != item else cache.get((type(item), item))
            for item in self.series
        ]


def _number_style(column: _Column, evidence: set[str], semicolons: bool) -> str | None:
    """Choose point or comma decimals; None means the file does not settle it."""
    if not (column.point_ok and column.comma_ok):
        return "point" if column.point_ok else "comma" if column.comma_ok else None
    if not column.styles_differ:
        return "point"
    if len(evidence) == 1:
        return next(iter(evidence))
    # Semicolon-separated files usually come from places that write 1.234,50.
    return None if evidence or semicolons else "point"


def _read_numbers(column: _Column, style: str | None, notes: list[str]) -> ColumnReading | None:
    found = [number for number in column.numbers.values() if number]
    label = _quote(column.name)
    sample = next((item for item in column.values if isinstance(item, str)), None)
    if style is None:
        notes.append(
            f"{label} was kept as text because values such as {_quote(sample)} could use a comma "
            "or a point for decimals."
        )
        return None
    if len({number.percent for number in found}) > 1:
        notes.append(f"{label} was kept as text because only some values have a % sign.")
        return None
    currencies = {number.currency for number in found if number.currency}
    if len(currencies) > 1:
        notes.append(
            f"{label} was kept as text because it mixes currencies: "
            f"{', '.join(sorted(currencies))}."
        )
        return None

    def reader(item: Any) -> str | None:
        number = column.numbers[(type(item), item)]
        return getattr(number, style) if number else None

    texts = column.convert(reader)
    if any(
        text and _INTEGER.fullmatch(text) and not -(2**63) <= int(text) <= 2**64 - 1
        for text in texts
    ):
        raise UploadError(
            "Integer values must fit within 64 bits; preserve larger identifiers as text."
        )
    try:
        numbers = pd.to_numeric(
            pd.Series(texts, index=column.series.index, dtype=object),
            errors="raise",
            dtype_backend="pyarrow",
        )
        if not all(math.isfinite(float(item)) for item in numbers.dropna()):
            raise UploadError("Numeric columns must contain finite values.")
    except UploadError:
        raise
    except (ValueError, OverflowError) as exc:
        raise UploadError("A numeric column could not be represented safely.") from exc
    column.series = numbers
    changed = next(
        (
            item
            for item in column.values
            if isinstance(item, str) and reader(item) != item.strip().removeprefix("+")
        ),
        None,
    )
    percent = found[0].percent
    note = None
    if changed is not None:
        verb = "is stored as" if percent else "was read as"
        note = f"{_quote(changed)} {verb} {reader(changed)}"
    return ColumnReading(column.name, "percent" if percent else "number", note)


def _read_dates(
    column: _Column, day_first: bool | None, notes: list[str]
) -> tuple[ColumnReading, list[datetime | None]] | None:
    """Convert a date column, or explain why its order cannot be known."""
    label = _quote(column.name)
    order = column.day_first if column.day_first is not None else day_first
    numeric = set(column.numeric_dates)
    odd = [
        item
        for item in column.values
        if not (parse_date(item, day_first=True) or parse_date(item, day_first=False))
    ]
    if odd:
        if len(odd) * 2 <= len(column.values):
            notes.append(
                f"{label} was kept as text because some values are not dates, "
                f"such as {_quote(odd[0])}."
            )
        return None
    if numeric and any(isinstance(item, date) for item in column.values):
        # Excel may already have swapped day and month in the cells it recognized.
        notes.append(
            f"{label} was kept as text because it mixes real Excel dates with typed ones, "
            f"such as {_quote(column.numeric_dates[0])}. Use one format, such as 2026-01-31."
        )
        return None
    parsed = {
        (type(item), item): parse_date(item, day_first=order if item in numeric else None)
        for item in column.values
    }
    if any(value is None for value in parsed.values()):
        notes.append(
            f"{label} was kept as text because {_quote(column.numeric_dates[0])} could be "
            "day/month or month/day. Use a format such as 2026-01-31."
        )
        return None
    typed = [
        item for item in column.values if isinstance(item, str) and not _ISO.fullmatch(item.strip())
    ]
    note = None
    if typed:
        example = parsed[(type(typed[0]), typed[0])]
        if example is not None:
            note = f"{_quote(typed[0])} was read as {example.day} {example:%B %Y}"
    return (
        ColumnReading(column.name, "date", note),
        column.convert(lambda item: parsed[(type(item), item)]),
    )


def _stray_value(column: _Column) -> Any | None:
    """Return the first non-number in a column that is mostly numbers."""
    readable = sum(number is not None for number in column.numbers.values())
    if column.is_identifier or not readable or readable * 2 < len(column.values):
        return None
    return next(
        (item for item in column.values if column.numbers[(type(item), item)] is None), None
    )


def _explain_text(column: _Column, notes: list[str]) -> None:
    """Point out a nearly numeric column so one stray cell is easy to fix."""
    odd = _stray_value(column)
    if odd is not None:
        notes.append(
            f"{_quote(column.name)} was kept as text because some values are not numbers, "
            f"such as {_quote(odd)}."
        )


def _unclear_number(column: _Column) -> str | None:
    """Say why a text column that looks numeric has no safe numeric reading."""
    if not column.is_numeric:
        return "some values are not numbers" if _stray_value(column) is not None else None
    found = [number for number in column.numbers.values() if number]
    currencies = sorted({number.currency for number in found if number.currency})
    if len(currencies) > 1:
        return f"mixes currencies {' and '.join(currencies)}"
    if len({number.percent for number in found}) > 1:
        return "only some values have a % sign"
    return "comma or point decimals"


def _hints(columns: Sequence[_Column], readings: Sequence[ColumnReading]) -> str:
    """Tell the model what the original text said that plain numbers no longer show."""

    def join(items: list[str]) -> str:
        text = ", ".join(items)
        return text if len(text) <= MAX_HINT_CHARS // 4 else "several columns"

    percent = [reading.name for reading in readings if reading.type == "percent"]
    currencies = [
        f"{column.name} in {next(iter(symbols))}"
        for column, reading in zip(columns, readings, strict=True)
        if reading.type == "number"
        and (symbols := {n.currency for n in column.numbers.values() if n and n.currency})
    ]
    kept = [
        column
        for column, reading in zip(columns, readings, strict=True)
        if reading.type == "text" and column.values and not column.is_identifier
    ]
    unclear_numbers = [
        f"{column.name} ({reason})" for column in kept if (reason := _unclear_number(column))
    ]
    unclear_dates = [
        column.name
        for column in kept
        if column.numeric_dates
        and all(
            parse_date(item, day_first=True) or parse_date(item, day_first=False)
            for item in column.values
        )
    ]
    text = ""
    if percent:
        text += f" Percentages stored as fractions, where 0.12 means 12%: {join(percent)}."
    if currencies:
        text += f" Currency written in the file: {join(currencies)}."
    if unclear_dates:
        text += (
            " Unclear dates kept as text, because each could be day/month or month/day: "
            f"{join(unclear_dates)}."
        )
    if unclear_numbers:
        text += (
            " Unclear numbers kept as text, which must not be converted or totalled: "
            f"{join(unclear_numbers)}."
        )
    return text


def _type_columns(frame: pd.DataFrame, *, semicolons: bool) -> TypedTable:
    """Infer every column, sharing number and date conventions across one file."""
    columns = [_Column(frame[name]) for name in frame.columns]
    styles = {
        "point" if column.point_ok else "comma"
        for column in columns
        if column.point_ok != column.comma_ok and not column.is_identifier
    }
    orders = {column.day_first for column in columns if column.day_first is not None}
    day_first = next(iter(orders)) if len(orders) == 1 else None
    dates: dict[str, str | None] = {"date_column": None, "date_start": None, "date_end": None}
    readings: list[ColumnReading] = []
    notes: list[str] = []
    result: dict[str, pd.Series] = {}
    for column in columns:
        texts = [item.strip().lower() for item in column.values if isinstance(item, str)]
        if any(text in _INFINITE for text in texts):
            raise UploadError(
                "Numeric columns cannot contain infinity. Use blanks for missing values."
            )
        reading = None
        if column.is_numeric and not column.is_identifier:
            reading = _read_numbers(column, _number_style(column, styles, semicolons), notes)
        elif column.values and (found := _read_dates(column, day_first, notes)):
            try:
                converted = pd.to_datetime(pd.Series(found[1], index=frame.index), utc=True)
            except (ValueError, OverflowError):
                notes.append(
                    f"{_quote(column.name)} was kept as text because its dates are out of range."
                )
            else:
                reading, column.series = found[0], converted
                if dates["date_column"] is None:
                    dates = {
                        "date_column": column.name,
                        "date_start": converted.min().date().isoformat(),
                        "date_end": converted.max().date().isoformat(),
                    }
        if reading is not None and column.missing:
            blank = f"{_quote(column.missing[0])} was read as blank, not zero"
            reading.note = f"{reading.note}; {blank}" if reading.note else blank
        if reading is None:
            if column.values and all(isinstance(item, bool) for item in column.values):
                column.series = column.series.astype("boolean[pyarrow]")
                reading = ColumnReading(column.name, "yes/no")
            else:
                if not any(note.startswith(_quote(column.name)) for note in notes):
                    _explain_text(column, notes)
                column.series = column.series.astype("string[pyarrow]")
                reading = ColumnReading(column.name, "text")
        readings.append(reading)
        result[column.name] = column.series
    typed = pd.DataFrame(result).convert_dtypes(dtype_backend="pyarrow")
    return TypedTable(typed, dates, readings, notes, _hints(columns, readings))


def _label(row: pd.Series) -> bool:
    """Recognize a row that starts with Total, Grand total or Subtotal."""
    first = next((item for item in row if item is not None and item == item), None)
    return isinstance(first, str) and bool(_TOTAL.fullmatch(first.strip()))


def _matches_sum(table: TypedTable, last: pd.Series) -> bool:
    """Confirm that a labeled last row really repeats the sum of the rows above."""
    for reading in table.columns:
        number = parse_number(last[reading.name])
        if reading.type != "number" or number is None:
            continue
        total = float(table.frame[reading.name].sum())
        if total and any(
            text is not None and math.isclose(float(text), total, rel_tol=1e-6, abs_tol=0.0101)
            for text in (number.point, number.comma)
        ):
            return True
    return False


def type_table(frame: pd.DataFrame, *, semicolons: bool = False) -> TypedTable:
    """Type a table, leaving out a final total only when it is proven to be one."""
    labeled = [position for position in range(len(frame)) if _label(frame.iloc[position])]
    table = None
    if len(frame) >= 3 and labeled and labeled[-1] == len(frame) - 1:
        rows = _type_columns(frame.iloc[:-1].copy(), semicolons=semicolons)
        if _matches_sum(rows, frame.iloc[-1]):
            table = rows
            labeled.pop()
            table.warnings.append("Left out the Total row at the end so it isn’t counted twice.")
    if table is None:
        table = _type_columns(frame, semicolons=semicolons)
    if labeled:
        table.warnings.append(
            f"{len(labeled)} row(s) look like totals and are still counted as data. "
            "Remove them if they repeat other rows."
        )
    if not any(reading.type in {"number", "percent"} for reading in table.columns):
        raise UploadError(
            "Include at least one numeric financial column, such as Amount or Revenue."
            + (f" {table.warnings[0]}" if table.warnings else "")
        )
    if table.dates["date_column"] is None:
        table.warnings.append(
            "No unambiguous date column was found; answers use the upload snapshot date."
        )
    return table
