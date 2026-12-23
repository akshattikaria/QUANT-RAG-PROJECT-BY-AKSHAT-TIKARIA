"""Messy but realistic spreadsheets, with every expected value worked out by hand."""

from __future__ import annotations

import io
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from openpyxl import Workbook

from column_types import parse_date, parse_number
from config import Settings
from retriever import SchemaRetriever
from uploads import UploadError, UploadStore


@pytest.fixture
def store(tmp_path: Path) -> UploadStore:
    settings = Settings(tmp_path / "data", tmp_path / "index", "unused", "unused", 2, 20)
    return UploadStore(settings, tmp_path / "workspace")


def read(
    store: UploadStore, content: str | bytes, name: str = "messy.csv"
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], str]:
    """Upload a file, then return its stored data, column readings and messages."""
    result = store.add_upload(name, content.encode() if isinstance(content, str) else content)
    frame = pd.read_parquet(store.snapshot_settings().data_dir / result["dataset"]["filename"])
    readings = {column["name"]: column for column in result["columns"]}
    return frame, readings, " ".join(result["warnings"])


def days(series: pd.Series) -> list[str]:
    return [value.strftime("%Y-%m-%d") for value in series]


@pytest.mark.parametrize(
    ("text", "point", "comma"),
    [
        ("1200", "1200", "1200"),
        ("1,200", "1200", "1.200"),
        ("1,234,567.89", "1234567.89", None),
        ("12,34,567.50", "1234567.50", None),
        ("$1,200.50", "1200.50", None),
        ("₹ 1,20,000", "120000", None),
        ("Rs. 500", "500", "500"),
        ("1200 USD", "1200", "1200"),
        ("(1,200.00)", "-1200.00", None),
        ("-$45.10", "-45.10", None),
        ("$-45.10", "-45.10", None),
        ("300-", "-300", "-300"),
        ("\u2212 7.5", "-7.5", None),
        ("1.234,56", None, "1234.56"),
        ("1 234,56 €", None, "1234.56"),
        ("1\u00a0234.56", "1234.56", None),
        ("12%", "0.12", "0.12"),
        ("-3.5 %", "-0.035", None),
        ("(5%)", "-0.05", "-0.05"),
        ("+5", "5", "5"),
    ],
)
def test_numbers_people_type(text: str, point: str | None, comma: str | None) -> None:
    number = parse_number(text)
    assert number is not None
    assert (number.point, number.comma) == (point, comma)


@pytest.mark.parametrize(
    "text",
    ["1,23", "1,2345", "12,34", "1.2.3", "--5", "(-5)", "$5%", "$", "5 apples", "INV-001", "1-2"]
    + ["555-1234", "1,,200", "", "5k", "1e5x", True],
)
def test_other_text_is_never_read_with_decimal_points(text: Any) -> None:
    number = parse_number(text)
    assert number is None or number.point is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2026-01-31", "2026-01-31"),
        ("2026/01/31", "2026-01-31"),
        ("31 Jan 2026", "2026-01-31"),
        ("31-Jan-26", "2026-01-31"),
        ("1st February 2026", "2026-02-01"),
        ("January 31, 2026", "2026-01-31"),
        ("Sept 5, 2026", "2026-09-05"),
        ("Jan 2026", "2026-01-01"),
        ("31/01/2026", None),
        ("31 Foo 2026", None),
        ("31 Feb 2026", None),
        ("2026", None),
        ("1.2.26", None),
    ],
)
def test_dates_people_type(text: str, expected: str | None) -> None:
    value = parse_date(text)
    assert (value.strftime("%Y-%m-%d") if value else None) == expected


def test_numeric_dates_follow_the_proven_order_only() -> None:
    assert parse_date("03/04/2026", day_first=True) == parse_date("3 April 2026")
    assert parse_date("03/04/2026", day_first=False) == parse_date("4 March 2026")
    assert parse_date("31/01/2026 2:30 PM", day_first=True) == parse_date("2026-01-31T14:30:00")
    assert parse_date("31/02/2026", day_first=True) is None


def test_typical_messy_export_is_understood_and_explained(store: UploadStore) -> None:
    frame, columns, messages = read(
        store,
        "Acme Ltd - Sales report\n"
        "\n"
        'Invoice Date,Region,"Net\nSales",Margin,Account,\n'
        '31/01/2026,North,"$1,200.00",12%,00123,\n'
        '05/02/2026,South,"($300.50)",7.5%,00456,\n'
        "28/02/2026,North,N/A,-3%,00789,\n"
        'Total,,"$899.50",,,\n',
    )
    assert list(frame.columns) == ["Invoice Date", "Region", "Net Sales", "Margin", "Account"]
    assert days(frame["Invoice Date"]) == ["2026-01-31", "2026-02-05", "2026-02-28"]
    assert frame["Net Sales"].sum() == pytest.approx(899.50)
    assert frame["Net Sales"].isna().tolist() == [False, False, True]
    assert frame["Margin"].tolist() == [0.12, 0.075, -0.03]
    assert frame["Account"].tolist() == ["00123", "00456", "00789"]
    assert columns["Invoice Date"] == {
        "name": "Invoice Date",
        "type": "date",
        "note": '"31/01/2026" was read as 31 January 2026',
    }
    assert columns["Net Sales"]["note"] == (
        '"$1,200.00" was read as 1200.00; "N/A" was read as blank, not zero'
    )
    assert columns["Margin"]["type"] == "percent"
    assert "0.12" in columns["Margin"]["note"]
    assert columns["Region"] == {"name": "Region", "type": "text", "note": None}
    assert "Skipped 1 title row" in messages
    assert "Left out the Total row" in messages


def test_model_is_told_about_percentages_and_currency(store: UploadStore) -> None:
    read(store, "Item,Cost,Rate\nA,₹500,5%\nB,₹700,8%\n", "costs.csv")
    settings = store.snapshot_settings()
    retriever = SchemaRetriever.load(settings.data_dir, settings.index_dir)
    text = retriever.retrieve("Total Cost in costs.csv")[0].page_content
    assert "0.12 means 12%: Rate" in text
    assert "Cost in INR" in text


@pytest.mark.parametrize(
    ("rows", "reason"),
    [
        ("03/04/2026,1\n05/06/2026,2\n", "day/month or month/day"),
        ("31/01/2026,1\n01/31/2026,2\n", "day/month or month/day"),
        ("$5,1\n€6,2\n", "mixes currencies"),
        ("5%,1\n6,2\n", "% sign"),
        ("5,1\n6,2\nTBD,3\n", 'not numbers, such as "TBD"'),
        ("2026-01-01,1\n2026-01-02,2\nsoon,3\n", 'not dates, such as "soon"'),
    ],
)
def test_uncertain_columns_stay_text_with_a_reason(
    store: UploadStore, rows: str, reason: str
) -> None:
    frame, columns, messages = read(store, "Value,Amount\n" + rows)
    assert columns["Value"]["type"] == "text"
    assert frame["Value"].tolist() == [row.split(",")[0] for row in rows.splitlines()]
    assert reason in messages


def test_one_proven_date_order_settles_the_whole_file(store: UploadStore) -> None:
    frame, _, _ = read(
        store, "Ordered,Shipped,Units\n03/04/2026,13/04/2026,1\n05/04/2026,20/04/2026,2\n"
    )
    assert days(frame["Ordered"]) == ["2026-04-03", "2026-04-05"]


def test_decimal_commas_need_evidence(store: UploadStore) -> None:
    frame, _, _ = read(
        store, "Datum;Betrag;Menge\n31.01.2026;1.234,50;1.500\n01.02.2026;8,25;2.000\n"
    )
    assert frame["Betrag"].tolist() == [1234.5, 8.25]
    assert frame["Menge"].tolist() == [1500, 2000]
    assert days(frame["Datum"]) == ["2026-01-31", "2026-02-01"]
    # Without proof, a semicolon file could mean 1200 or 1.2.
    _, columns, messages = read(store, "A;B\n1,200;5\n3,400;6\n")
    assert columns["A"]["type"] == "text"
    assert "comma or a point for decimals" in messages
    frame, _, _ = read(store, 'A,B\n"1,200",5\n"3,400",6\n')
    assert frame["A"].tolist() == [1200, 3400]


def test_total_row_is_only_removed_when_it_matches(store: UploadStore) -> None:
    frame, _, messages = read(store, "Team,Spend\nA,10\nB,20\nTotal,99\n")
    assert frame["Spend"].sum() == 129
    assert "look like totals and are still counted" in messages
    frame, _, messages = read(store, "Team,Spend\nA,10\nSubtotal,10\nB,20\nTotal,30\n")
    assert len(frame) == 4
    assert "2 row(s) look like totals" in messages
    frame, _, _ = read(store, "Company,Spend\nShell,10\nTotalEnergies,10\n")
    assert len(frame) == 2


def test_dash_is_blank_only_in_numeric_columns(store: UploadStore) -> None:
    frame, columns, _ = read(store, "Region,Spend\nNA,5\nEU,-\nNA,7\n")
    assert frame["Region"].tolist() == ["NA", "EU", "NA"]
    assert frame["Spend"].mean() == 6
    assert "not zero" in columns["Spend"]["note"]


def test_layout_problems_are_handled_or_explained(store: UploadStore) -> None:
    frame, _, messages = read(store, ",Amount\n0,5\n1,6\n")
    assert list(frame.columns) == ["Column 1", "Amount"]
    assert "Column 1" in messages
    frame, _, messages = read(store, "Café,Cost\nCrème,£5\n".encode("cp1252"))
    assert frame["Café"].tolist() == ["Crème"]
    assert "Windows text" in messages
    frame, _, _ = read(store, "Name\tCost\nA\t5\n".encode("utf-16"))
    assert frame["Cost"].tolist() == [5]
    with pytest.raises(UploadError, match="Data row 2 has 1 instead of 2"):
        read(store, "A,B\n1,2\n3\n")
    with pytest.raises(UploadError, match="column names could not be found"):
        read(store, "Report\n2026-01-01,5\n2026-01-02,6\n")
    with pytest.raises(UploadError, match='such as "x"'):
        read(store, "Amount\n5\n6\nx\n")


def workbook(rows: list[list[Any]], saved: dict[str, str] | None = None) -> bytes:
    """Build an XLSX file, adding the results Excel would have saved for formulas."""
    book = Workbook()
    sheet = book.active
    assert sheet is not None
    for row in rows:
        sheet.append(row)
    stream = io.BytesIO()
    book.save(stream)
    output = io.BytesIO()
    with zipfile.ZipFile(stream) as source, zipfile.ZipFile(output, "w") as target:
        for item in source.infolist():
            data = source.read(item)
            if item.filename == "xl/worksheets/sheet1.xml":
                text = data.decode()
                for cell, value in (saved or {}).items():
                    text, count = re.subn(
                        rf'(<c r="{cell}"[^>]*><f>[^<]*</f>)<v\s*/?>(?:</v>)?',
                        rf"\g<1><v>{value}</v>",
                        text,
                    )
                    assert count == 1
                data = text.encode()
            target.writestr(item, data)
    return output.getvalue()


def test_excel_formulas_use_saved_results(store: UploadStore) -> None:
    rows = [["Item", "Price", "Units", "Sales"], ["A", 10, 3, "=B2*C2"], ["B", 5, 4, "=B3*C3"]]
    frame, _, messages = read(store, workbook(rows, {"D2": "30", "D3": "20"}), "sales.xlsx")
    assert frame["Sales"].tolist() == [30, 20]
    assert "saved for 2 formula" in messages
    frame, _, messages = read(store, workbook(rows, {"D2": "30"}), "partial.xlsx")
    assert frame["Sales"].isna().tolist() == [False, True]
    assert "1 had none" in messages
    with pytest.raises(UploadError, match="no saved results"):
        read(store, workbook(rows), "unsaved.xlsx")


def test_excel_titles_and_mixed_dates(store: UploadStore) -> None:
    rows: list[list[Any]] = [
        ["Quarterly report"],
        [],
        ["Date", "Cost"],
        [datetime(2026, 1, 5), "$1,000"],
        [datetime(2026, 1, 6), 250.5],
    ]
    frame, _, _ = read(store, workbook(rows), "titled.xlsx")
    assert days(frame["Date"]) == ["2026-01-05", "2026-01-06"]
    assert frame["Cost"].sum() == 1250.5
    # Excel may have swapped 5 Jan and 1 May here, so the column cannot be trusted.
    rows[4][0] = "31/01/2026"
    _, columns, messages = read(store, workbook(rows), "mixed.xlsx")
    assert columns["Date"]["type"] == "text"
    assert "mixes real Excel dates" in messages


def test_model_is_told_which_columns_are_unclear(store: UploadStore) -> None:
    content = (
        "Due,Price,Rate,Cost,Name,Code,Units\n03/04/2026,$5,5%,100,Ann,001,1\n"
        "05/06/2026,€6,6,TBC,Bob,002,2\n"
    )
    read(store, content, "unclear.csv")
    settings = store.snapshot_settings()
    retriever = SchemaRetriever.load(settings.data_dir, settings.index_dir)
    text = retriever.retrieve("Units in unclear.csv")[0].page_content
    assert "could be day/month or month/day: Due." in text
    assert (
        "must not be converted or totalled: Price (mixes currencies $ and EUR), "
        "Rate (only some values have a % sign), Cost (some values are not numbers)."
    ) in text
    # Sample cells are shown to the person but never placed in the model's context.
    assert "03/04/2026" not in text and "TBC" not in text


def test_long_hints_stay_within_the_description_limit(store: UploadStore) -> None:
    names = [f"{kind} {'x' * 200} {n}" for kind in ("Due", "Price", "Rate", "Cost") for n in "12"]
    cells = ["03/04/2026"] * 2 + ["$5"] * 2 + ["5%"] * 2 + ["$7"] * 2
    second = ["05/06/2026"] * 2 + ["€6"] * 2 + ["6%"] * 2 + ["$8"] * 2
    read(store, "\n".join(",".join(row) for row in (names, cells, second)), "n" * 124 + ".csv")
    settings = store.snapshot_settings()
    SchemaRetriever.load(settings.data_dir, settings.index_dir)
