"""Summarize recorded evaluation runs as Markdown."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

ARM_NAMES = {"reviewed": "With reviewer", "unreviewed": "Without reviewer"}
CATEGORY_NAMES = {
    "prices": "Stock prices",
    "comparisons": "Comparisons",
    "fundamentals": "Company fundamentals",
    "plain_language": "Everyday wording",
    "uploads": "Uploaded files",
    "refuse": "Should decline",
}


def _by_question(rows: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Average repeats first, because repeats of one question are not independent."""
    scores: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        scores[row["id"]].append(row["outcome"] == "correct")
    return {key: sum(values) / len(values) for key, values in scores.items()}


def interval(values: list[float]) -> tuple[float, float]:
    """95% bootstrap interval over questions, with a fixed seed for repeatability."""
    samples = np.random.default_rng(0).choice(values, size=(10_000, len(values)))
    low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def _table(header: list[str], body: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return [*lines, *("| " + " | ".join(row) + " |" for row in body), ""]


def _percent(value: float) -> str:
    return f"{value:.0%}"


def summarize(rows: list[dict[str, Any]]) -> str:
    """Report accuracy, consistency, speed, cost, failures, and the reviewer's effect."""
    graded = [row for row in rows if row["outcome"] != "service_error"]
    arms = {
        arm: found for arm in ARM_NAMES if (found := [row for row in graded if row["arm"] == arm])
    }
    models = ", ".join(sorted({row["model"] for row in rows}))
    repeats = max(row["repeat"] for row in rows)
    lines = [
        "# Accuracy results",
        "",
        f"Model: {models}. {len({row['id'] for row in rows})} questions, up to {repeats} runs "
        f"each per setup. {len(rows) - len(graded)} runs failed because a service was "
        "unavailable and are excluded.",
        "",
    ]
    if not arms:
        return "\n".join(lines)

    overall = []
    for arm, found in arms.items():
        scores = list(_by_question(found).values())
        low, high = interval(scores)
        seconds = [row["seconds"] for row in found]
        overall.append(
            [
                ARM_NAMES[arm],
                f"{_percent(float(np.mean(scores)))} ({_percent(low)} to {_percent(high)})",
                f"{sum(score == 1 for score in scores)}/{len(scores)}",
                f"{np.median(seconds):.1f}s / {np.percentile(seconds, 95):.1f}s",
                f"${np.mean([row['cost'] for row in found]):.4f}",
            ]
        )
    lines += _table(
        [
            "Setup",
            "Accuracy (95% interval)",
            "Right every time",
            "Typical / slow time",
            "Cost per question",
        ],
        overall,
    )

    lines += ["## By question type", ""]
    lines += _table(
        ["Type", *(ARM_NAMES[arm] for arm in arms)],
        [
            [
                name,
                *(
                    _percent(float(np.mean(list(scores.values())))) if scores else "-"
                    for scores in (
                        _by_question(row for row in found if row["category"] == category)
                        for found in arms.values()
                    )
                ),
            ]
            for category, name in CATEGORY_NAMES.items()
        ],
    )

    lines += ["## Outcomes", ""]
    outcomes = {arm: Counter(row["outcome"] for row in found) for arm, found in arms.items()}
    lines += _table(
        ["Outcome", *(ARM_NAMES[arm] for arm in arms)],
        [
            [name.replace("_", " "), *(str(outcomes[arm][name]) for arm in arms)]
            for name in ("correct", "wrong", "wrong_format", "no_answer", "should_have_declined")
        ],
    )

    declined = {
        arm: [row for row in found if row["category"] == "refuse" and row.get("declined")]
        for arm, found in arms.items()
    }
    lines += [
        "Questions that should be declined and were, with a stated reason: "
        + ", ".join(f"{ARM_NAMES[arm]} {len(found)}" for arm, found in declined.items())
        + ".",
        "",
    ]

    if len(arms) == 2:
        left, right = (_by_question(arms[arm]) for arm in ("reviewed", "unreviewed"))
        shared = sorted(left.keys() & right.keys())
        lines += ["## Does the reviewer help?", ""]
        if shared:
            changes = [left[key] - right[key] for key in shared]
            low, high = interval(changes)
            verdict = (
                "The interval includes zero, so this run does not show a clear effect."
                if low <= 0 <= high
                else "The interval excludes zero."
            )
            lines += [
                f"Accuracy change with the reviewer: {100 * np.mean(changes):+.1f} points "
                f"({100 * low:+.1f} to {100 * high:+.1f}). {verdict}",
                "",
            ]
        rejected = Counter(
            review["would_have_been"]
            for row in arms["reviewed"]
            for review in row.get("reviews", [])
            if "would_have_been" in review
        )
        lines += [
            f"It rejected {rejected.total()} programs. Run afterwards, {rejected['correct']} of "
            f"them gave the correct answer, {rejected['no_answer']} gave no answer, and "
            f"{rejected.total() - rejected['correct'] - rejected['no_answer']} gave a wrong one.",
            "",
        ]
    return "\n".join(lines)
