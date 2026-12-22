"""Grade executed numbers against reference answers without another language model."""

from __future__ import annotations

import math
from collections.abc import Iterator
from decimal import Decimal
from typing import Any, Literal

from evals.questions import Answer, Kind

type Grade = Literal["correct", "wrong", "wrong_format"]

RELATIVE_TOLERANCE = 1e-4
MIN_SIGNIFICANT_DIGITS = 3


def _scale(unit: str, kind: Kind) -> float:
    """Honor the stated unit, so 25.4 percent equals 0.254 but 25.4 alone does not."""
    text = unit.lower()
    if kind == "ratio":
        return 0.01 if "%" in text or "percent" in text else 1.0
    for word, factor in (("trillion", 1e12), ("billion", 1e9), ("million", 1e6), ("thousand", 1e3)):
        if word in text:
            return factor
    return 1.0


def _matches(value: float, expected: float, scale: float, any_sign: bool) -> bool:
    """Accept full precision, or the reference rounded to the digits actually given."""
    if any_sign:
        value, expected = abs(value), abs(expected)
    if math.isclose(value * scale, expected, rel_tol=RELATIVE_TOLERANCE, abs_tol=1e-9):
        return True
    if value.is_integer():
        return False
    shown = Decimal(repr(value))
    exponent = shown.as_tuple().exponent
    if not isinstance(exponent, int):
        return False
    if len(shown.as_tuple().digits) < MIN_SIGNIFICANT_DIGITS:
        return False
    return math.isclose(round(expected / scale, max(-exponent, 0)), value, rel_tol=1e-12)


def _leaves(value: Any, path: str = "") -> Iterator[tuple[str, float]]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, f"{path}/{key}")
    elif isinstance(value, list):
        for item in value:
            yield from _leaves(item, path)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield path, float(value)


def grade(
    value: Any, unit: str, expected: Answer, *, kind: Kind = "number", any_sign: bool = False
) -> Grade:
    """Compare one result; ``wrong_format`` means the right number was not singled out."""
    scale = _scale(unit, kind)
    leaves = list(_leaves(value))
    if isinstance(expected, dict):
        found = {
            label: [number for path, number in leaves if label.lower() in path.lower()]
            for label in expected
        }
        hits = {
            label: [_matches(number, expected[label], scale, any_sign) for number in numbers]
            for label, numbers in found.items()
        }
        if all(result == [True] for result in hits.values()):
            return "correct"
        return "wrong_format" if all(any(result) for result in hits.values()) else "wrong"
    results = [_matches(number, expected, scale, any_sign) for _, number in leaves]
    if results == [True]:
        return "correct"
    return "wrong_format" if any(results) else "wrong"
