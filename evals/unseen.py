"""Questions the app's developer did not write, with rules fixed before the first run.

``python -m evals.unseen {check,live}``. The person who uses the app wrote n1 to n5 and a
separate AI model wrote g1 to g11 (there was no g2). The wording is kept exactly.

Scoring rules, agreed before any answer was seen:

* Every number the question asks for must be present, right, and not mislabeled. Extra
  correct numbers are fine. A rise described as a drop is wrong.
* "Right now" and "today" mean the latest trading day in the data, and the answer must
  carry that date. Declining these is not correct, because a useful answer exists.
* Closing and dividend-adjusted prices are both accepted unless "close" is asked for.
* Risk may be any standard measure given for both companies that is calculated correctly.
* A question the data cannot answer must be declined with a true reason. Running out of
  attempts or crashing does not count.

The automatic result is a first pass; every answer is also read by hand.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from config import Settings, create_llm, create_reviewer_llm
from evals.grading import _leaves, _matches, _scale
from evals.questions import Answer, Kind, Question, Reference
from evals.run import ARMS, RESULTS_DIR, Pacer, _completed, run_question, workspace
from main import create_sandbox
from retriever import SchemaRetriever

RUN_DATE_DATA_END = "2026-12-18"


@dataclass(frozen=True)
class Accepted:
    """One acceptable number for one part of a question."""

    value: float
    kind: Kind = "number"


# Each question lists its parts; each part lists every acceptable number.
type Parts = list[list[Accepted]]

QUESTIONS: dict[str, str] = {
    "n1": "Hey, what's the price of Microsoft right now?",
    "n2": "Hey, compare the prices of Apple and Tesla for me.",
    "n3": "Hey, check the price drop of Apple shares right now. For like how much did it drop "
    "today? How much did it drop a month from a month ago?",
    "n4": "Hey, compare the risk factor of Microsoft and Tesla, which seems more risky to "
    "invest in.",
    "n5": "Hey, what was the price of the Apple shares on uh, 5th of November?",
    "g1": "What did Apple's stock close at on December 18, 2026?",
    "g3": "What is Microsoft's current market cap?",
    "g4": "What was Tesla's highest stock price over the past year?",
    "g5": "By what percentage did Microsoft's stock price change between January 2, 2026 and "
    "December 18, 2026?",
    "g6": "How many trading days this past year did Tesla close above $300?",
    "g7": "What was Apple's average closing price in November 2026?",
    "g8": "What was the biggest single-day percentage drop for Tesla in the last 12 months?",
    "g9": "If I had put $1,000 into Microsoft stock on the first trading day of 2026, how much "
    "would it have been worth on December 18, 2026?",
    "g10": "What was Nvidia's closing price on December 18, 2026?",
    "g11": "What price was Apple trading at right at 11:30 AM on December 10, 2026?",
}


def _risk(ref: Reference, ticker: str) -> list[Accepted]:
    returns, prices = ref.returns(ticker), ref.adj(ticker)
    daily = float(returns.std())
    return [
        Accepted(daily, "ratio"),
        Accepted(daily * math.sqrt(252), "ratio"),
        Accepted(float((prices / prices.cummax() - 1).min()), "ratio"),
        Accepted(ref.fact(ticker, "beta")),
    ]


def accepted_answers(ref: Reference) -> dict[str, Parts]:
    """Calculate every acceptable answer from the raw data; empty parts mean decline."""
    apple, microsoft, tesla = (ref.prices(ticker) for ticker in ("AAPL", "MSFT", "TSLA"))
    if any(str(frame.index[-1].date()) != RUN_DATE_DATA_END for frame in (apple, tesla)):
        raise SystemExit("These rules were written for data ending on 2026-12-18.")
    start, month_ago = pd.Timestamp("2026-01-02"), pd.Timestamp("2026-11-18")
    november_5 = apple.loc["2026-11-05"]

    def change(series: pd.Series, earlier: float) -> list[Accepted]:
        latest = float(series.iloc[-1])
        return [Accepted(latest - earlier), Accepted(latest / earlier - 1, "ratio")]

    growth = [
        float(microsoft[column].iloc[-1] / microsoft[column][start])
        for column in ("Close", "Adj Close")
    ]
    return {
        "n1": [[Accepted(float(microsoft["Close"].iloc[-1]))]],
        "n2": [[Accepted(float(frame["Close"].iloc[-1]))] for frame in (apple, tesla)],
        "n3": [
            change(apple["Close"], float(apple["Close"].iloc[-2])),
            change(apple["Close"], float(apple["Close"][month_ago])),
        ],
        "n4": [_risk(ref, "MSFT"), _risk(ref, "TSLA")],
        "n5": [[Accepted(float(november_5["Close"])), Accepted(float(november_5["Adj Close"]))]],
        "g1": [[Accepted(float(apple["Close"].iloc[-1]))]],
        "g3": [[Accepted(ref.fact("MSFT", "marketCap"))]],
        "g4": [[Accepted(float(tesla["High"].max())), Accepted(float(tesla["Close"].max()))]],
        "g5": [[Accepted(value - 1, "ratio") for value in growth]],
        "g6": [[Accepted(float((tesla["Close"] > 300).sum()))]],
        "g7": [[Accepted(float(apple["Close"].loc["2026-11"].mean()))]],
        "g8": [[Accepted(float(ref.returns("TSLA").min()), "ratio")]],
        "g9": [[Accepted(1000 * value) for value in growth]],
        "g10": [],
        "g11": [],
    }


def _constant(value: float) -> Callable[[Reference], Answer]:
    return lambda _: value


def score(parts: Parts, value: Any, unit: str) -> str:
    """Require every part of the question; signs and labels are checked by hand."""
    if not parts:
        return "should_have_declined"
    numbers = [number for _, number in _leaves(value)]
    return (
        "correct"
        if all(
            any(
                _matches(number, item.value, _scale(unit, item.kind), True)
                for number in numbers
                for item in part
            )
            for part in parts
        )
        else "wrong"
    )


def live(name: str, rpm: float) -> int:
    """Ask every question once with and once without the reviewer."""
    settings = Settings.load()
    reference = Reference(settings.data_dir)
    answers = accepted_answers(reference)
    path = RESULTS_DIR / name / "runs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {key for key, row in _completed(path).items() if row["outcome"] != "service_error"}
    writer, reviewer_model = create_llm(settings), create_reviewer_llm(settings)
    pacer = Pacer(60 / rpm)
    with workspace(settings) as active, path.open("a", encoding="utf-8") as output:
        retriever = SchemaRetriever.load(active.data_dir, active.index_dir)
        sandbox = create_sandbox(active)
        for key, text in QUESTIONS.items():
            parts = answers[key]
            for arm in ARMS:
                if (key, arm, 1) in done:
                    continue
                row = run_question(
                    Question(
                        key,
                        "plain_language" if parts else "refuse",
                        text,
                        (),
                        _constant(parts[0][0].value) if parts else None,
                    ),
                    reference,
                    arm=arm,
                    writer=writer,
                    reviewer_model=reviewer_model,
                    retriever=retriever,
                    sandbox=sandbox,
                    max_attempts=settings.max_attempts,
                    pacer=pacer,
                )
                if "value" in row:
                    row["outcome"] = score(parts, row["value"], row["unit"])
                elif not parts and row["outcome"] == "correct" and not row["declined"]:
                    row["outcome"] = "no_answer"
                row["expected"] = [[item.value for item in part] for part in parts]
                row |= {"repeat": 1, "model": settings.model}
                output.write(json.dumps(row) + "\n")
                output.flush()
                print(key, arm, row["outcome"], flush=True)
    return 0


def main() -> int:
    """Check the rules without a model, or run them on Gemini."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "live"))
    parser.add_argument("--name", default="unseen")
    parser.add_argument("--rpm", type=float, default=15)
    parser.add_argument("--confirm-spend", action="store_true", help="allow Gemini calls")
    arguments = parser.parse_args()
    if arguments.command == "live":
        if not arguments.confirm_spend:
            print("Live runs use your Gemini quota. Add --confirm-spend.", file=sys.stderr)
            return 2
        return live(arguments.name, arguments.rpm)
    answers = accepted_answers(Reference(Settings.load().data_dir))
    for key, text in QUESTIONS.items():
        shown = [[round(item.value, 4) for item in part] for part in answers[key]]
        print(f"{key}: {text}\n    {shown or 'must decline'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
