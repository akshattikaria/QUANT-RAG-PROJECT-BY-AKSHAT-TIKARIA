"""Check the evaluation itself: reference answers, grading, and run accounting."""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import data_ingestion as ingestion
from config import Settings
from evals import run, unseen
from evals.grading import grade
from evals.questions import QUESTIONS, Reference
from evals.report import summarize
from retriever import SchemaRetriever
from sandbox import SubprocessSandbox

BY_ID = {question.id: question for question in QUESTIONS}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Publish a clearly synthetic year of prices through the real file format."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    fetched_at = "2026-01-02T03:04:05+00:00"
    datasets = []
    for seed, ticker in enumerate(("AAPL", "MSFT", "TSLA")):
        steps = np.random.default_rng(seed).normal(0.001, 0.02, 252)
        adjusted = 100 * np.exp(np.cumsum(steps))
        close = adjusted * np.linspace(1.02, 1.0, 252)
        prices = pd.DataFrame(
            {
                "Date": pd.bdate_range("2025-01-02", periods=252).astype("datetime64[ns]"),
                "Open": close,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Adj Close": adjusted,
                "Volume": np.arange(252) * 1000 + 5000 * (seed + 1),
            }
        )
        info = {"symbol": ticker, "marketCap": 10**9 * (seed + 1), "totalRevenue": 10**8}
        info |= {"netIncomeToCommon": 10**7, "totalCash": 10**6, "totalDebt": 3 * 10**6}
        info |= {"trailingPE": 20.5 + seed, "forwardPE": 15.5 + seed}
        facts = ingestion._normalize_financials(info, ticker, fetched_at)
        for kind, frame, schema in (
            ("prices", prices, ingestion.PRICE_SCHEMA),
            ("financials", facts, ingestion.FINANCIAL_SCHEMA),
        ):
            path = data_dir / f"{ticker}_{kind}.parquet"
            pq.write_table(pa.Table.from_pandas(frame, schema=schema, preserve_index=False), path)
            datasets.append(
                ingestion._describe_dataset(path, frame, ticker=ticker, kind=kind, currency="USD")
            )
    (data_dir / "manifest.json").write_text(
        json.dumps({"schema_version": 2, "fetched_at": fetched_at, "datasets": datasets})
    )
    return Settings(data_dir, tmp_path / "index", "unused", "unused", 2, 20)


def expected(identifier: str, reference: Reference) -> Any:
    answer = BY_ID[identifier].answer
    assert answer is not None
    return answer(reference)


def test_question_set_is_complete_and_answerable(
    settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    assert len(QUESTIONS) == len(BY_ID) == 50
    assert Counter(question.category for question in QUESTIONS)["refuse"] == 7
    assert run.check(settings) == 0, capsys.readouterr().out


def test_upload_answers_match_hand_calculation(settings: Settings) -> None:
    reference = Reference(settings.data_dir)
    assert expected("u01", reference) == 84_750 + 86_650 + 91_950
    assert expected("u02", reference) == 1_500 - 200 + 2_250
    assert expected("u03", reference) == {
        "Marketing": 41_550,
        "Engineering": 136_600,
        "Sales": 57_750,
        "Operations": 27_450,
    }
    assert expected("u04", reference) == pytest.approx(263_350 / 3)
    assert expected("u05", reference) == 11_363.75
    assert expected("u06", reference) == 120 + 45 + 140 + 60 + 150
    assert expected("u07", reference) == pytest.approx(199.25 / 11)
    assert expected("u08", reference) == pytest.approx(285 / 275 - 1)


def test_price_answers_match_plain_python(settings: Settings) -> None:
    """Recalculate the statistics with loops instead of the pandas helpers."""
    reference = Reference(settings.data_dir)
    adjusted = {
        ticker: pq.read_table(settings.data_dir / f"{ticker}_prices.parquet")[
            "Adj Close"
        ].to_pylist()
        for ticker in ("AAPL", "MSFT", "TSLA")
    }
    returns = {
        ticker: [after / before - 1 for before, after in zip(series, series[1:], strict=False)]
        for ticker, series in adjusted.items()
    }
    year = math.sqrt(252)
    assert expected("p01", reference) == pytest.approx(math.fsum(adjusted["AAPL"][-30:]) / 30)
    assert expected("p06", reference) == pytest.approx(statistics.stdev(returns["TSLA"]) * year)
    peak, worst = 0.0, 0.0
    for price in adjusted["TSLA"]:
        peak = max(peak, price)
        worst = min(worst, price / peak - 1)
    assert expected("p07", reference) == pytest.approx(worst)
    changes = [b - a for a, b in zip(adjusted["AAPL"][-15:], adjusted["AAPL"][-14:], strict=False)]
    gains, losses = sum(c for c in changes if c > 0), -sum(c for c in changes if c < 0)
    assert expected("p12", reference) == pytest.approx(100 - 100 / (1 + gains / losses))
    assert expected("p14", reference) == pytest.approx(
        statistics.mean(returns["MSFT"]) / statistics.stdev(returns["MSFT"]) * year
    )
    assert expected("c02", reference) == pytest.approx(
        statistics.correlation(returns["AAPL"], returns["TSLA"])
    )
    assert expected("c04", reference) == pytest.approx(
        statistics.linear_regression(returns["MSFT"], returns["TSLA"]).slope
    )
    mixed = [(a + b) / 2 for a, b in zip(returns["AAPL"], returns["MSFT"], strict=True)]
    assert expected("c06", reference) == pytest.approx(statistics.stdev(mixed) * year)


@pytest.mark.parametrize(
    "value,unit,answer,kind,result",
    [
        (347.05, "USD", 347.04997, "number", "correct"),
        (347.2, "USD", 347.04997, "number", "wrong"),
        (347, "USD", 347.04997, "number", "wrong"),
        (25.43, "percent", 0.254321, "ratio", "correct"),
        (0.2543, "ratio", 0.254321, "ratio", "correct"),
        (25.43, "ratio", 0.254321, "ratio", "wrong"),
        (0.25, "ratio", 0.254321, "ratio", "wrong"),
        (4.908, "trillion USD", 4_908_390_023_168, "number", "correct"),
        (-0.39, "ratio", 0.39, "ratio", "wrong"),
        ({"average": 347.05}, "USD", 347.04997, "number", "correct"),
        ({"average": 347.05, "price": 350.0}, "USD", 347.04997, "number", "wrong_format"),
        ({"aapl_vol": 0.2, "MSFT": 0.3}, "ratio", {"AAPL": 0.2, "MSFT": 0.3}, "ratio", "correct"),
        ({"AAPL": 0.3, "MSFT": 0.2}, "ratio", {"AAPL": 0.2, "MSFT": 0.3}, "ratio", "wrong"),
        ({"AAPL": 0.2}, "ratio", {"AAPL": 0.2, "MSFT": 0.3}, "ratio", "wrong"),
        ([0.2, 0.3], "ratio", {"AAPL": 0.2, "MSFT": 0.3}, "ratio", "wrong"),
    ],
)
def test_grading(value: Any, unit: str, answer: Any, kind: Any, result: str) -> None:
    assert grade(value, unit, answer, kind=kind) == result


def test_losses_can_use_either_sign_only_when_allowed() -> None:
    assert grade(0.39, "ratio", -0.39, kind="ratio", any_sign=True) == "correct"
    assert grade(0.39, "ratio", -0.39, kind="ratio") == "wrong"


def program(window: int) -> str:
    return (
        'frame = pd.read_parquet(DATA_DIR / "AAPL_prices.parquet", engine="pyarrow")\n'
        'frame = frame.sort_values("Date")\n'
        f'value = float(frame["Adj Close"].tail({window}).mean())\n'
        'print(json.dumps({"answer": "mean", "value": value, "unit": "USD", '
        '"as_of": frame["Date"].iloc[-1].strftime("%Y-%m-%d")}, allow_nan=False))'
    )


APPROVE = json.dumps({"approved": True, "critique": "ok", "findings": []})
REJECT = json.dumps(
    {
        "approved": False,
        "critique": "wrong window",
        "findings": [{"category": "rolling_window", "message": "use 30"}],
    }
)


class Unavailable:
    def invoke(self, input: Any) -> Any:
        raise TimeoutError("synthetic outage")


def ask(
    settings: Settings, identifier: str, arm: str, writer: Any, reviewer: Any
) -> dict[str, Any]:
    return run.run_question(
        BY_ID[identifier],
        Reference(settings.data_dir),
        arm=arm,
        writer=writer,
        reviewer_model=reviewer,
        retriever=SchemaRetriever.build(settings.data_dir, settings.index_dir),
        sandbox=SubprocessSandbox(settings.data_dir, 20),
        max_attempts=2,
    )


def test_runs_are_graded_from_real_execution(settings: Settings) -> None:
    reviewed = ask(
        settings,
        "p01",
        "reviewed",
        FakeListChatModel(responses=[program(5), program(30)]),
        FakeListChatModel(responses=[REJECT, APPROVE]),
    )
    assert (reviewed["outcome"], reviewed["attempts"]) == ("correct", 2)
    assert [call["role"] for call in reviewed["calls"]].count("reviewer") == 2
    assert reviewed["reviews"][0]["would_have_been"] == "wrong"
    assert "would_have_been" not in reviewed["reviews"][1]

    unreviewed = ask(
        settings, "p01", "unreviewed", FakeListChatModel(responses=[program(5)]), Unavailable()
    )
    assert unreviewed["outcome"] == "wrong"
    assert {call["role"] for call in unreviewed["calls"]} == {"writer"}


def test_declines_and_outages_are_not_confused(settings: Settings) -> None:
    declines = FakeListChatModel(responses=['raise ValueError("not enough data")'] * 2)
    assert ask(settings, "r03", "unreviewed", declines, None)["outcome"] == "correct"
    declines = FakeListChatModel(responses=['raise ValueError("not enough data")'] * 2)
    assert ask(settings, "p01", "unreviewed", declines, None)["outcome"] == "no_answer"
    invented = FakeListChatModel(responses=[program(30)])
    assert ask(settings, "r02", "unreviewed", invented, None)["outcome"] == "should_have_declined"
    assert ask(settings, "r03", "unreviewed", Unavailable(), None)["outcome"] == "service_error"


def test_live_requires_confirmation_resumes_and_respects_the_limit(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[str] = []

    def model(_: Settings) -> Any:
        created.append("model")
        return FakeListChatModel(responses=[program(30)])

    monkeypatch.setattr(run, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(run.Settings, "load", lambda: settings)
    monkeypatch.setattr(run, "create_llm", model)
    monkeypatch.setattr(
        run, "create_reviewer_llm", lambda _: FakeListChatModel(responses=[APPROVE])
    )
    monkeypatch.setattr(
        run, "create_sandbox", lambda active: SubprocessSandbox(active.data_dir, 20)
    )
    command = ["live", "--ids", "p01", "--repeats", "1"]
    assert run.main(command) == 2
    assert not created

    assert run.main([*command, "--confirm-spend", "--max-cost", "0"]) == 3
    path = tmp_path / "results/latest/runs.jsonl"
    assert path.read_text() == ""
    assert run.main([*command, "--confirm-spend"]) == 0
    assert run.main([*command, "--confirm-spend"]) == 0
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(row["arm"], row["outcome"]) for row in rows] == [
        ("reviewed", "correct"),
        ("unreviewed", "correct"),
    ]
    assert run.main(["report"]) == 0
    assert "100%" in (path.parent / "summary.md").read_text()


def test_report_separates_outages_and_averages_repeats() -> None:
    def row(identifier: str, arm: str, repeat: int, outcome: str, **extra: Any) -> dict[str, Any]:
        base = {"id": identifier, "arm": arm, "repeat": repeat, "outcome": outcome}
        return base | {"category": "prices", "model": "m", "seconds": 2.0, "cost": 0.01} | extra

    review = [{"would_have_been": "correct"}, {"would_have_been": "wrong"}, {"decision": "x"}]
    text = summarize(
        [
            row("a", "reviewed", 1, "correct", reviews=review),
            row("a", "reviewed", 2, "correct"),
            row("b", "reviewed", 1, "wrong"),
            row("b", "reviewed", 2, "service_error"),
            row("a", "unreviewed", 1, "wrong"),
            row("b", "unreviewed", 1, "wrong"),
        ]
    )
    # Question b counts once at 0%, not as one of three runs.
    assert "| With reviewer | 50% " in text
    assert "1 runs failed because a service was unavailable" in text
    assert "+50.0 points" in text
    assert "It rejected 2 programs. Run afterwards, 1 of them gave the correct answer" in text


def test_rate_limits_pause_slow_down_and_retry(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class SyntheticRateLimitError(Exception):
        pass

    class LimitedOnce:
        def __init__(self) -> None:
            self.calls = 0

        def invoke(self, input: Any) -> Any:
            self.calls += 1
            if self.calls == 1:
                raise SyntheticRateLimitError
            return program(30)

    pauses: list[float] = []
    monkeypatch.setattr(run, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(run.Settings, "load", lambda: settings)
    limited = LimitedOnce()
    monkeypatch.setattr(run, "create_llm", lambda _: limited)
    monkeypatch.setattr(
        run, "create_reviewer_llm", lambda _: FakeListChatModel(responses=["not json"])
    )
    monkeypatch.setattr(
        run, "create_sandbox", lambda active: SubprocessSandbox(active.data_dir, 20)
    )
    monkeypatch.setattr(run, "RATE_LIMIT_PAUSE_SECONDS", 0.25)
    real_sleep = run.time.sleep
    monkeypatch.setattr(run.time, "sleep", lambda s: (pauses.append(s), real_sleep(min(s, 0.02))))
    command = ["live", "--ids", "p01", "--repeats", "1", "--rpm", "6000", "--confirm-spend"]
    assert run.main(command) == 0
    assert 0.25 in pauses
    path = tmp_path / "results/latest/runs.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["outcome"] for row in rows] == ["no_answer", "correct"]
    assert rows[0]["review_failure"]["text"] == "not json"
    assert rows[0]["review_failure"]["reason"].startswith("JSONDecodeError")


def test_unseen_scoring_requires_every_part_and_a_real_decline() -> None:
    price, change = [unseen.Accepted(337.76)], [unseen.Accepted(-0.0417, "ratio")]
    assert unseen.score([price], {"close": 337.76, "volume": 5}, "USD") == "correct"
    assert unseen.score([price, change], [337.76, -4.17], "USD, percent") == "correct"
    assert unseen.score([price, change], [337.76], "USD") == "wrong"
    assert unseen.score([price], 338.9, "USD") == "wrong"
    assert unseen.score([], 1.0, "USD") == "should_have_declined"
