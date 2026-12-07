"""Exercise orchestration with scripted model and sandbox responses.

Scripted responses are protocol test values. The local subprocess integration
uses an explicitly synthetic Parquet fixture; it is not real market validation.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage

from agent import AgentError, QuantAgent


@dataclass
class StubExecution:
    """A sandbox execution envelope for testing the control flow."""

    success: bool
    output: str = ""
    error: str | None = None


class ScriptedModel:
    """Return predetermined model content and retain messages for assertions."""

    def __init__(self, responses: Sequence[Any]) -> None:
        self.responses = iter(responses)
        self.calls: list[list[BaseMessage]] = []

    def invoke(self, input: Sequence[BaseMessage]) -> Any:
        self.calls.append(list(input))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


class StubRetriever:
    """Provide one schema context without reading or inventing market data."""

    def __init__(self, documents: list[Document] | None = None) -> None:
        self.documents = (
            documents
            if documents is not None
            else [
                Document(
                    page_content="AAPL prices schema: Date, Adj Close, Volume",
                    metadata={
                        "file": "AAPL_prices.parquet",
                        "ticker": "AAPL",
                        "kind": "prices",
                        "format": "parquet",
                        "sha256": "a" * 64,
                        "date_start": "2025-01-03",
                        "date_end": "2026-01-02",
                        "currency": "USD",
                    },
                )
            ]
        )
        self.calls: list[str] = []

    def retrieve(self, query: str, k: int = 4) -> list[Document]:
        self.calls.append(query)
        return self.documents


class ScriptedSandbox:
    """Record execution attempts without executing code on the test host."""

    def __init__(self, responses: Sequence[StubExecution]) -> None:
        self.responses = iter(responses)
        self.calls: list[tuple[str, list[str], dict[str, str]]] = []

    def execute(
        self,
        code: str,
        allowed_files: Sequence[str],
        expected_sha256: Mapping[str, str] | None = None,
    ) -> StubExecution:
        self.calls.append((code, list(allowed_files), dict(expected_sha256 or {})))
        return next(self.responses)


def valid_output(value: Any = 123.456789) -> str:
    """Serialize a valid output-contract example."""
    return json.dumps(
        {
            "answer": "Protocol test result",
            "value": value,
            "unit": "USD",
            "as_of": "2026-01-02",
        }
    )


def test_success_preserves_executed_value_without_final_llm_rewrite() -> None:
    model = ScriptedModel([AIMessage(content="print('computed JSON')")])
    sandbox = ScriptedSandbox([StubExecution(True, valid_output())])
    retriever = StubRetriever()
    result = QuantAgent(model, retriever, sandbox).answer("AAPL moving average")

    assert result.value == 123.456789
    assert result.attempts == 1
    assert len(model.calls) == 1
    assert retriever.calls == ["AAPL moving average"]
    assert sandbox.calls[0][1] == ["AAPL_prices.parquet"]
    assert sandbox.calls[0][2] == {"AAPL_prices.parquet": "a" * 64}
    assert result.sources[0]["sha256"] == "a" * 64
    assert json.loads(json.dumps(result.to_dict()))["value"] == result.value
    assert "trading observations" in model.calls[0][0].content
    assert 'pandas.read_parquet(..., engine="pyarrow")' in model.calls[0][0].content
    assert "already a typed" in model.calls[0][0].content
    assert "DATA_DIR" in model.calls[0][0].content
    assert "/data" not in model.calls[0][0].content


@pytest.mark.parametrize("error", ["SyntaxError: invalid syntax", "KeyError: 'close'"])
def test_python_error_is_given_to_model_and_corrected(error: str) -> None:
    model = ScriptedModel(["bad program", "corrected program"])
    sandbox = ScriptedSandbox(
        [StubExecution(False, error=error), StubExecution(True, valid_output())]
    )
    result = QuantAgent(model, StubRetriever(), sandbox).answer("AAPL average")

    assert result.attempts == 2
    assert result.code == "corrected program"
    assert model.calls[1][-2].content == "bad program"
    assert error in model.calls[1][-1].content
    assert len(sandbox.calls) == 2


def test_generated_error_is_repair_context_but_never_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A generated exception may contain sensitive values that must stay out of logs."""
    sentinel = "private-generated-error-sentinel"
    model = ScriptedModel(["bad program", "corrected program"])
    sandbox = ScriptedSandbox(
        [StubExecution(False, error=f"ValueError: {sentinel}"), StubExecution(True, valid_output())]
    )
    result = QuantAgent(model, StubRetriever(), sandbox).answer("AAPL average")
    assert result.attempts == 2
    assert sentinel in model.calls[1][-1].content
    assert sentinel not in caplog.text


@pytest.mark.parametrize(
    "invalid",
    [
        "Result: 123",
        '{"answer":"x","value":NaN,"unit":"USD","as_of":"2026-01-02"}',
        '{"answer":"x","value":Infinity,"unit":"USD","as_of":"2026-01-02"}',
        '{"answer":"x","value":1e999,"unit":"USD","as_of":"2026-01-02"}',
        valid_output(True),
        valid_output(None),
        valid_output([]),
        valid_output({"result": "123"}),
        valid_output() + "\n{}",
        valid_output().replace("2026-01-02", "2026-02-30"),
        valid_output().replace("2026-01-02", "2099-01-01"),
        valid_output().replace("2026-01-02", "2000-01-01"),
        valid_output().replace('"value":', '"value": 1, "value":'),
    ],
)
def test_invalid_numeric_output_triggers_repair(invalid: str) -> None:
    model = ScriptedModel(["first", "second"])
    sandbox = ScriptedSandbox(
        [
            StubExecution(True, invalid),
            StubExecution(True, valid_output({"a": [1.0, 2]})),
        ]
    )
    result = QuantAgent(model, StubRetriever(), sandbox).answer("AAPL analysis")

    assert result.attempts == 2
    assert result.value == {"a": [1.0, 2]}


def test_exhausted_repairs_never_return_partial_or_model_answer() -> None:
    model = ScriptedModel(["first", "second"])
    sandbox = ScriptedSandbox([StubExecution(False, error="KeyError: x")] * 2)
    with pytest.raises(AgentError, match="failed after 2 attempts: KeyError"):
        QuantAgent(model, StubRetriever(), sandbox, max_attempts=2).answer("AAPL")
    assert len(model.calls) == len(sandbox.calls) == 2


def test_no_context_does_not_call_model_or_sandbox() -> None:
    model = ScriptedModel([])
    sandbox = ScriptedSandbox([])
    with pytest.raises(AgentError, match="No financial data context"):
        QuantAgent(model, StubRetriever([]), sandbox).answer("unknown ticker")
    assert model.calls == sandbox.calls == []


def test_gemini_text_blocks_and_single_code_fence() -> None:
    model = ScriptedModel(
        [AIMessage(content=[{"type": "text", "text": "```python\nprint('json')\n```"}])]
    )
    sandbox = ScriptedSandbox([StubExecution(True, valid_output())])
    result = QuantAgent(model, StubRetriever(), sandbox).answer("AAPL")
    assert result.code == "print('json')"


def test_empty_model_content_is_repaired_without_execution() -> None:
    model = ScriptedModel(["", "complete program"])
    sandbox = ScriptedSandbox([StubExecution(True, valid_output())])
    result = QuantAgent(model, StubRetriever(), sandbox).answer("AAPL")
    assert result.attempts == 2
    assert len(sandbox.calls) == 1


def test_llm_transport_failure_is_not_treated_as_python_error() -> None:
    model = ScriptedModel([RuntimeError("sensitive transport details")])
    sandbox = ScriptedSandbox([])
    with pytest.raises(
        AgentError, match=r"Language model request failed \(RuntimeError\)"
    ) as raised:
        QuantAgent(model, StubRetriever(), sandbox).answer("AAPL")
    assert "sensitive" not in str(raised.value)
    assert sandbox.calls == []


@pytest.mark.parametrize("attempts", [0, 11, True, 1.5])
def test_invalid_retry_limits_rejected(attempts: Any) -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        QuantAgent(ScriptedModel([]), StubRetriever(), ScriptedSandbox([]), attempts)


@pytest.mark.parametrize("query", ["", " ", "x" * 8_001])
def test_invalid_queries_rejected(query: str) -> None:
    with pytest.raises(ValueError, match="query"):
        QuantAgent(ScriptedModel([]), StubRetriever(), ScriptedSandbox([])).answer(query)


@pytest.mark.parametrize("checksum", [None, "invalid", "a" * 63, "g" * 64])
def test_source_checksum_required_before_model_generation(checksum: Any) -> None:
    retriever = StubRetriever()
    retriever.documents[0].metadata["sha256"] = checksum
    model = ScriptedModel([])
    sandbox = ScriptedSandbox([])
    with pytest.raises(AgentError, match="SHA-256"):
        QuantAgent(model, retriever, sandbox).answer("AAPL")
    assert model.calls == sandbox.calls == []


def test_fundamental_as_of_must_equal_snapshot_day() -> None:
    retriever = StubRetriever()
    retriever.documents[0].metadata.update(
        kind="financials",
        file="AAPL_financials.parquet",
        fetched_at="2026-01-02T12:00:00+00:00",
        date_start=None,
        date_end=None,
    )
    sandbox = ScriptedSandbox(
        [
            StubExecution(True, valid_output().replace("2026-01-02", "2026-01-03")),
            StubExecution(True, valid_output()),
        ]
    )
    model = ScriptedModel(["wrong date", "snapshot date"])
    result = QuantAgent(model, retriever, sandbox).answer("AAPL market capitalization")
    assert result.attempts == 2
    assert result.as_of == "2026-01-02"
    assert "date coverage" in model.calls[1][-1].content
    assert all(call[2] == {"AAPL_financials.parquet": "a" * 64} for call in sandbox.calls)


@pytest.mark.parametrize("has_dates", [True, False])
def test_custom_dataset_uses_coverage_or_its_own_upload_date(has_dates: bool) -> None:
    """An upload's as_of semantics must not inherit an unrelated Yahoo snapshot."""
    retriever = StubRetriever()
    retriever.documents[0].metadata.update(
        kind="custom",
        source="user_upload",
        display_name="budget.csv",
        fetched_at="2026-01-02T12:00:00+00:00",
        date_start="2026-01-01" if has_dates else None,
        date_end="2026-01-02" if has_dates else None,
        date_column="Month" if has_dates else None,
    )
    model = ScriptedModel(["wrong date", "correct date"])
    sandbox = ScriptedSandbox(
        [
            StubExecution(True, valid_output().replace("2026-01-02", "2025-01-03")),
            StubExecution(True, valid_output()),
        ]
    )
    result = QuantAgent(model, retriever, sandbox).answer("Total in uploaded budget.csv")
    assert result.attempts == 2
    assert result.as_of == "2026-01-02"
    assert "uploaded snapshot" in model.calls[0][0].content
    assert "date coverage" in model.calls[1][-1].content


def test_real_subprocess_backend_repairs_keyerror_without_docker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise actual REPL repair against a small, explicitly synthetic typed dataset."""
    import pandas as pd

    import sandbox as execution

    def forbidden_docker(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Local subprocess analysis must not inspect or invoke Docker")

    monkeypatch.setattr(execution.shutil, "which", forbidden_docker)
    monkeypatch.setattr(execution.DockerSandbox, "_command", forbidden_docker)
    monkeypatch.setattr(execution.DockerSandbox, "_remove_container", forbidden_docker)
    source = tmp_path / "TEST_prices.parquet"
    pd.DataFrame(
        {
            "Date": pd.date_range("2000-01-01", periods=3, freq="D"),
            "Adj Close": [1.0, 3.0, 5.0],
        }
    ).to_parquet(source, engine="pyarrow", index=False)
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    retriever = StubRetriever(
        [
            Document(
                page_content="Synthetic protocol fixture: Date timestamp, Adj Close double",
                metadata={
                    "file": source.name,
                    "ticker": "TEST",
                    "kind": "prices",
                    "format": "parquet",
                    "sha256": checksum,
                    "date_start": "2000-01-01",
                    "date_end": "2000-01-03",
                    "currency": "USD",
                },
            )
        ]
    )
    script = """import json
import pandas as pd
frame = pd.read_parquet(DATA_DIR / "TEST_prices.parquet", engine="pyarrow")
value = float(frame["Adj Close"].mean())
print(json.dumps({"answer": "Synthetic fixture mean", "value": value,
                  "unit": "USD", "as_of": frame["Date"].max().strftime("%Y-%m-%d")},
                 allow_nan=False))
"""
    model = ScriptedModel([script.replace('frame["Adj Close"]', 'frame["missing"]'), script])
    backend = execution.SubprocessSandbox(tmp_path, timeout_seconds=20)
    result = QuantAgent(model, retriever, backend).answer("Calculate TEST fixture mean")

    assert result.value == pytest.approx(3.0)
    assert result.attempts == 2
    assert result.as_of == "2000-01-03"
    assert result.sources[0]["sha256"] == checksum
    assert "KeyError" in model.calls[1][-1].content
    assert hashlib.sha256(source.read_bytes()).hexdigest() == checksum
