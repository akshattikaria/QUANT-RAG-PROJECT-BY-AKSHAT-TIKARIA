"""Real-worker integration of static policy diagnostics and reviewed self-repair."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from test_agent import ScriptedModel, approving_reviewer
from test_retriever import make_manifest

from agent import QuantAgent
from retriever import SchemaRetriever
from sandbox import SubprocessSandbox


def test_static_rejection_is_rewritten_reviewed_and_only_then_executed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even a reviewer-approved import violation cannot reach the REPL."""
    data, index = tmp_path / "data", tmp_path / "index"
    make_manifest(data)  # Explicit synthetic data, no external service or credentials.
    retriever = SchemaRetriever.build(data, index)
    code = """import pandas as pd
frame = pd.read_parquet(DATA_DIR / 'AAPL_prices.parquet', engine='pyarrow')
print(json.dumps({'answer':'Mean of the synthetic observation',
                  'value':float(frame['Close'].mean()),'unit':'USD',
                  'as_of':frame['Date'].max().strftime('%Y-%m-%d')}, allow_nan=False))
"""
    writer = ScriptedModel(["import os\n" + code, code])
    backend = SubprocessSandbox(data)
    launched: list[bytes] = []
    original = backend._run_process

    def record(command: list[str], payload: bytes, **kwargs: Any) -> Any:
        launched.append(payload)
        return original(command, payload, **kwargs)

    monkeypatch.setattr(backend, "_run_process", record)
    result = QuantAgent(writer, retriever, backend, reviewer=approving_reviewer()).answer(
        "What is the mean AAPL Close in the synthetic fixture?"
    )
    assert result.value == 1.0
    assert result.attempts == 2
    assert len(launched) == 1
    assert b"import os" not in launched[0]
    assert "StaticAnalysisError" in writer.calls[1][-1].content
    assert "Imports are limited" in writer.calls[1][-1].content
    assert [review.attempt for review in result.reviews] == [1, 2]
    assert all(review.decision == "approved" for review in result.reviews)
