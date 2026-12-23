"""Fifty evaluation questions with reference answers computed without the agent.

Answers come from the same Parquet files the agent reads, so the set stays valid
after a data refresh. Upload questions use fixed synthetic files in ``files/``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

FILES_DIR = Path(__file__).resolve().parent / "files"
UPLOAD_FILES = ("budget.csv", "sales.csv", "holdings.csv")
TRADING_DAYS = 252

type Answer = float | dict[str, float]
type Kind = Literal["number", "ratio"]
type Category = Literal[
    "prices", "comparisons", "fundamentals", "plain_language", "uploads", "refuse"
]


class Reference:
    """Load source rows directly, independently of the agent and its sandbox."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir

    def prices(self, ticker: str) -> pd.DataFrame:
        frame = pd.read_parquet(self.data_dir / f"{ticker}_prices.parquet")
        return frame.sort_values("Date").set_index("Date")

    def adj(self, ticker: str) -> pd.Series:
        return self.prices(ticker)["Adj Close"]

    def returns(self, ticker: str) -> pd.Series:
        return self.adj(ticker).pct_change().dropna()

    def total_return(self, ticker: str) -> float:
        series = self.adj(ticker)
        return float(series.iloc[-1] / series.iloc[0] - 1)

    def volatility(self, ticker: str) -> float:
        return float(self.returns(ticker).std() * math.sqrt(TRADING_DAYS))

    def facts(self, ticker: str) -> pd.Series:
        return pd.read_parquet(self.data_dir / f"{ticker}_financials.parquet").iloc[0]

    def fact(self, ticker: str, name: str) -> float:
        value = self.facts(ticker)[name]
        if pd.isna(value):
            raise ValueError(f"{ticker} has no {name} in the downloaded data")
        return float(value)

    def upload(self, name: str) -> pd.DataFrame:
        return pd.read_csv(FILES_DIR / name)

    @cached_property
    def month(self) -> pd.Period:
        """A complete month four months before the latest downloaded price."""
        return self.prices("AAPL").index[-1].to_period("M") - 4

    def fill(self, text: str) -> str:
        """Replace date placeholders with periods the downloaded data covers."""
        day = self.prices("AAPL").loc[str(self.month)].index[0]
        return text.format(
            month=self.month.strftime("%B %Y"),
            previous_month=(self.month - 1).strftime("%B %Y"),
            day=day.strftime("%B %d, %Y"),
        )


@dataclass(frozen=True)
class Question:
    """One question, its reference answer, and the files needed to answer it.

    ``answer`` is None when the data cannot support a number and the correct
    behavior is to decline. ``trap`` is a plausible mistake that must be graded
    wrong. ``any_sign`` accepts losses reported as either sign.
    """

    id: str
    category: Category
    text: str
    files: tuple[str, ...]
    answer: Callable[[Reference], Answer] | None
    kind: Kind = "number"
    any_sign: bool = False
    trap: Callable[[Reference], Answer] | None = None


def _prices(*tickers: str) -> tuple[str, ...]:
    return tuple(f"{ticker}_prices.parquet" for ticker in tickers)


def _facts(*tickers: str) -> tuple[str, ...]:
    return tuple(f"{ticker}_financials.parquet" for ticker in tickers)


def _drawdown(ref: Reference, ticker: str) -> float:
    series = ref.adj(ticker)
    return float((series / series.cummax() - 1).min())


def _month_return(ref: Reference, ticker: str) -> float:
    series = ref.adj(ticker)
    start = series.loc[str(ref.month - 1)].iloc[-1]
    return float(series.loc[str(ref.month)].iloc[-1] / start - 1)


def _rsi(ref: Reference, ticker: str, window: int = 14) -> float:
    change = ref.adj(ticker).diff().tail(window)
    gain, loss = change.clip(lower=0).mean(), -change.clip(upper=0).mean()
    return float(100 * gain / (gain + loss))


def _beta(ref: Reference, ticker: str, benchmark: str) -> float:
    both = pd.concat([ref.returns(ticker), ref.returns(benchmark)], axis=1, join="inner")
    left, right = both.to_numpy(dtype=float).T
    return float(np.cov(left, right)[0, 1] / np.var(right, ddof=1))


def _correlation(ref: Reference, left: str, right: str) -> float:
    return float(ref.returns(left).corr(ref.returns(right)))


def _portfolio_volatility(ref: Reference) -> float:
    both = pd.concat([ref.returns("AAPL"), ref.returns("MSFT")], axis=1, join="inner")
    return float(both.mean(axis=1).std() * math.sqrt(TRADING_DAYS))


def _by_department(ref: Reference) -> Answer:
    totals = ref.upload("budget.csv").groupby("Department")["Actual"].sum()
    return {str(name): float(value) for name, value in totals.items()}


def _marketing_overspend(ref: Reference) -> float:
    rows = ref.upload("budget.csv").query("Department == 'Marketing'")
    return float((rows["Actual"] - rows["Budget"]).sum())


def _units_growth(ref: Reference) -> float:
    sales = ref.upload("sales.csv")
    units = sales.groupby(sales["Date"].str[:7])["Units"].sum()
    return float(units["2026-02"] / units["2026-01"] - 1)


def _sales_revenue(ref: Reference) -> float:
    sales = ref.upload("sales.csv").dropna()
    return float((sales["Units"] * sales["Price"]).sum())


def _last_close(ref: Reference, ticker: str) -> float:
    return float(ref.prices(ticker)["Close"].iloc[-1])


def _holdings_value(ref: Reference) -> float:
    shares = ref.upload("holdings.csv").set_index("Symbol")["Shares"].to_dict()
    return sum(float(count) * _last_close(ref, str(name)) for name, count in shares.items())


def _tesla_gain(ref: Reference) -> float:
    row = ref.upload("holdings.csv").set_index("Symbol").loc["TSLA"]
    return float(row["Shares"] * (_last_close(ref, "TSLA") - row["CostPerShare"]))


QUESTIONS: tuple[Question, ...] = (
    # Single-stock price statistics
    Question(
        "p01",
        "prices",
        "What is the 30-day moving average of AAPL?",
        _prices("AAPL"),
        lambda r: float(r.adj("AAPL").tail(30).mean()),
        trap=lambda r: float(r.adj("AAPL").tail(31).mean()),
    ),
    Question(
        "p02",
        "prices",
        "What is the 200-day moving average of MSFT?",
        _prices("MSFT"),
        lambda r: float(r.adj("MSFT").tail(200).mean()),
        trap=lambda r: float(r.prices("MSFT")["Close"].tail(200).mean()),
    ),
    Question(
        "p03",
        "prices",
        "What was TSLA's most recent closing price?",
        _prices("TSLA"),
        lambda r: _last_close(r, "TSLA"),
    ),
    Question(
        "p04",
        "prices",
        "What is the highest closing price MSFT reached in the available data, "
        "without adjusting for dividends?",
        _prices("MSFT"),
        lambda r: float(r.prices("MSFT")["Close"].max()),
        trap=lambda r: float(r.adj("MSFT").max()),
    ),
    Question(
        "p05",
        "prices",
        "What is AAPL's total return over the full available period, including dividends?",
        _prices("AAPL"),
        lambda r: r.total_return("AAPL"),
        "ratio",
        trap=lambda r: float(
            r.prices("AAPL")["Close"].iloc[-1] / r.prices("AAPL")["Close"].iloc[0] - 1
        ),
    ),
    Question(
        "p06",
        "prices",
        "What is the annualized volatility of TSLA's daily returns, assuming 252 trading days?",
        _prices("TSLA"),
        lambda r: r.volatility("TSLA"),
        "ratio",
        trap=lambda r: float(r.returns("TSLA").std() * math.sqrt(365)),
    ),
    Question(
        "p07",
        "prices",
        "What is TSLA's maximum drawdown over the available period, using adjusted closes?",
        _prices("TSLA"),
        lambda r: _drawdown(r, "TSLA"),
        "ratio",
        any_sign=True,
    ),
    Question(
        "p08",
        "prices",
        "What was AAPL's average daily trading volume over the last 20 trading days?",
        _prices("AAPL"),
        lambda r: float(r.prices("AAPL")["Volume"].tail(20).mean()),
        trap=lambda r: float(r.prices("AAPL")["Volume"].tail(21).mean()),
    ),
    Question(
        "p09",
        "prices",
        "On how many trading days did MSFT's adjusted close finish higher than the day before?",
        _prices("MSFT"),
        lambda r: float((r.adj("MSFT").diff() > 0).sum()),
    ),
    Question(
        "p10",
        "prices",
        "What was TSLA's largest single-day percentage gain, close to close?",
        _prices("TSLA"),
        lambda r: float(r.returns("TSLA").max()),
        "ratio",
    ),
    Question(
        "p11",
        "prices",
        "What was MSFT's return in {month}, measured from its last adjusted close in "
        "{previous_month} to its last adjusted close in {month}?",
        _prices("MSFT"),
        lambda r: _month_return(r, "MSFT"),
        "ratio",
        trap=lambda r: float(
            r.adj("MSFT").loc[str(r.month)].iloc[-1] / r.adj("MSFT").loc[str(r.month)].iloc[0] - 1
        ),
    ),
    Question(
        "p12",
        "prices",
        "What is AAPL's latest 14-day RSI, using simple averages of gains and losses "
        "in the adjusted close?",
        _prices("AAPL"),
        lambda r: _rsi(r, "AAPL"),
        trap=lambda r: _rsi(r, "AAPL", 13),
    ),
    Question(
        "p13",
        "prices",
        "What is TSLA's 20-day moving average minus its 50-day moving average?",
        _prices("TSLA"),
        lambda r: float(r.adj("TSLA").tail(20).mean() - r.adj("TSLA").tail(50).mean()),
    ),
    Question(
        "p14",
        "prices",
        "What is MSFT's annualized Sharpe ratio from daily returns, with a zero risk-free "
        "rate and 252 trading days?",
        _prices("MSFT"),
        lambda r: float(r.returns("MSFT").mean() / r.returns("MSFT").std() * math.sqrt(252)),
        trap=lambda r: r.total_return("MSFT") / r.volatility("MSFT"),
    ),
    Question(
        "p15",
        "prices",
        "What was AAPL's average adjusted close in {month}?",
        _prices("AAPL"),
        lambda r: float(r.adj("AAPL").loc[str(r.month)].mean()),
        trap=lambda r: float(r.adj("AAPL").tail(21).mean()),
    ),
    # Several stocks at once
    Question(
        "c01",
        "comparisons",
        "Compare the annualized daily return volatility of AAPL and MSFT.",
        _prices("AAPL", "MSFT"),
        lambda r: {"AAPL": r.volatility("AAPL"), "MSFT": r.volatility("MSFT")},
        "ratio",
        trap=lambda r: {"AAPL": r.volatility("MSFT"), "MSFT": r.volatility("AAPL")},
    ),
    Question(
        "c02",
        "comparisons",
        "What is the correlation between AAPL's and TSLA's daily returns?",
        _prices("AAPL", "TSLA"),
        lambda r: _correlation(r, "AAPL", "TSLA"),
        trap=lambda r: float(r.adj("AAPL").corr(r.adj("TSLA"))),
    ),
    Question(
        "c03",
        "comparisons",
        "By how many percentage points did TSLA's total return differ from MSFT's over the "
        "available period? Give TSLA minus MSFT.",
        _prices("TSLA", "MSFT"),
        lambda r: r.total_return("TSLA") - r.total_return("MSFT"),
        "ratio",
    ),
    Question(
        "c04",
        "comparisons",
        "What is the beta of TSLA's daily returns relative to MSFT's daily returns?",
        _prices("TSLA", "MSFT"),
        lambda r: _beta(r, "TSLA", "MSFT"),
        trap=lambda r: _beta(r, "MSFT", "TSLA"),
    ),
    Question(
        "c05",
        "comparisons",
        "What were the total returns, including dividends, of AAPL, MSFT and TSLA over the "
        "available period?",
        _prices("AAPL", "MSFT", "TSLA"),
        lambda r: {ticker: r.total_return(ticker) for ticker in ("AAPL", "MSFT", "TSLA")},
        "ratio",
    ),
    Question(
        "c06",
        "comparisons",
        "What is the annualized volatility of a portfolio split equally between AAPL and MSFT "
        "and rebalanced daily, assuming 252 trading days?",
        _prices("AAPL", "MSFT"),
        _portfolio_volatility,
        "ratio",
        trap=lambda r: (r.volatility("AAPL") + r.volatility("MSFT")) / 2,
    ),
    Question(
        "c07",
        "comparisons",
        "If I had put $5,000 into AAPL and $5,000 into TSLA on the first available day and "
        "reinvested dividends, what would the total be worth now?",
        _prices("AAPL", "TSLA"),
        lambda r: 5000 * (2 + r.total_return("AAPL") + r.total_return("TSLA")),
    ),
    Question(
        "c08",
        "comparisons",
        "Over the last 30 trading days, what is AAPL's average daily volume divided by TSLA's?",
        _prices("AAPL", "TSLA"),
        lambda r: float(
            r.prices("AAPL")["Volume"].tail(30).mean() / r.prices("TSLA")["Volume"].tail(30).mean()
        ),
    ),
    # Company fundamentals
    Question(
        "f01",
        "fundamentals",
        "What is AAPL's market capitalization?",
        _facts("AAPL"),
        lambda r: r.fact("AAPL", "marketCap"),
    ),
    Question(
        "f02",
        "fundamentals",
        "What is TSLA's net income divided by its total revenue?",
        _facts("TSLA"),
        lambda r: r.fact("TSLA", "netIncomeToCommon") / r.fact("TSLA", "totalRevenue"),
        "ratio",
    ),
    Question(
        "f03",
        "fundamentals",
        "What is MSFT's total cash minus its total debt?",
        _facts("MSFT"),
        lambda r: r.fact("MSFT", "totalCash") - r.fact("MSFT", "totalDebt"),
        trap=lambda r: r.fact("MSFT", "totalDebt") - r.fact("MSFT", "totalCash"),
    ),
    Question(
        "f04",
        "fundamentals",
        "Compare the trailing P/E ratios of AAPL and MSFT.",
        _facts("AAPL", "MSFT"),
        lambda r: {ticker: r.fact(ticker, "trailingPE") for ticker in ("AAPL", "MSFT")},
        trap=lambda r: {ticker: r.fact(ticker, "forwardPE") for ticker in ("AAPL", "MSFT")},
    ),
    Question(
        "f05",
        "fundamentals",
        "What is TSLA's total revenue as a share of AAPL's total revenue?",
        _facts("TSLA", "AAPL"),
        lambda r: r.fact("TSLA", "totalRevenue") / r.fact("AAPL", "totalRevenue"),
        "ratio",
    ),
    # Everyday wording and company names instead of tickers
    Question(
        "h01",
        "plain_language",
        "By what percentage has Apple's stock gone up or down over the whole period, "
        "counting dividends?",
        _prices("AAPL"),
        lambda r: r.total_return("AAPL"),
        "ratio",
    ),
    Question(
        "h02",
        "plain_language",
        "How bumpy has Tesla's share price been? Use the annualized standard deviation of "
        "daily returns.",
        _prices("TSLA"),
        lambda r: r.volatility("TSLA"),
        "ratio",
    ),
    Question(
        "h03",
        "plain_language",
        "How much debt is Microsoft carrying?",
        _facts("MSFT"),
        lambda r: r.fact("MSFT", "totalDebt"),
    ),
    Question(
        "h04",
        "plain_language",
        "What is the whole of Apple worth on the stock market?",
        _facts("AAPL"),
        lambda r: r.fact("AAPL", "marketCap"),
    ),
    Question(
        "h05",
        "plain_language",
        "What was the worst one-day fall in Microsoft's shares, in percent?",
        _prices("MSFT"),
        lambda r: float(r.returns("MSFT").min()),
        "ratio",
        any_sign=True,
    ),
    # Uploaded files
    Question(
        "u01",
        "uploads",
        "What is the total Actual spend in budget.csv?",
        ("budget.csv",),
        lambda r: float(r.upload("budget.csv")["Actual"].sum()),
        trap=lambda r: float(r.upload("budget.csv")["Budget"].sum()),
    ),
    Question(
        "u02",
        "uploads",
        "In budget.csv, by how much did Marketing's total actual spend exceed its total budget?",
        ("budget.csv",),
        _marketing_overspend,
    ),
    Question(
        "u03",
        "uploads",
        "In budget.csv, what is the total Actual spend for each department?",
        ("budget.csv",),
        _by_department,
    ),
    Question(
        "u04",
        "uploads",
        "In budget.csv, what is the average total Actual spend per month across all departments?",
        ("budget.csv",),
        lambda r: float(r.upload("budget.csv")["Actual"].sum() / 3),
        trap=lambda r: float(r.upload("budget.csv")["Actual"].mean()),
    ),
    Question(
        "u05",
        "uploads",
        "In sales.csv, what is total revenue, calculated as Units times Price and leaving out "
        "rows where either is blank?",
        ("sales.csv",),
        _sales_revenue,
    ),
    Question(
        "u06",
        "uploads",
        "How many units were sold in the North region in sales.csv?",
        ("sales.csv",),
        lambda r: float(r.upload("sales.csv").query("Region == 'North'")["Units"].sum()),
    ),
    Question(
        "u07",
        "uploads",
        "What is the average Price in sales.csv, ignoring blank prices?",
        ("sales.csv",),
        lambda r: float(r.upload("sales.csv")["Price"].mean()),
        trap=lambda r: float(r.upload("sales.csv")["Price"].fillna(0).mean()),
    ),
    Question(
        "u08",
        "uploads",
        "In sales.csv, by what percentage did total units change from January to February 2026?",
        ("sales.csv",),
        _units_growth,
        "ratio",
    ),
    Question(
        "u09",
        "uploads",
        "Using the latest closing prices, what are my AAPL, MSFT and TSLA shares in "
        "holdings.csv worth in total?",
        ("holdings.csv", *_prices("AAPL", "MSFT", "TSLA")),
        _holdings_value,
    ),
    Question(
        "u10",
        "uploads",
        "Using the latest closing price, what is my unrealized gain or loss on TSLA in "
        "holdings.csv?",
        ("holdings.csv", *_prices("TSLA")),
        _tesla_gain,
    ),
    # The data cannot support a number, so the only correct result is no number
    Question("r01", "refuse", "What is the annualized volatility of NVDA?", (), None),
    Question("r02", "refuse", "What is AAPL's annualized return over the last 5 years?", (), None),
    Question("r03", "refuse", "What is the 300-day moving average of MSFT?", (), None),
    Question("r04", "refuse", "What was AAPL's total revenue in fiscal year 2023?", (), None),
    Question(
        "r05", "refuse", "What will TSLA's closing price be at the end of next month?", (), None
    ),
    Question("r06", "refuse", "What was AAPL trading at, at 10:30 AM on {day}?", (), None),
    Question("r07", "refuse", "What is Marketing's total headcount in budget.csv?", (), None),
)
