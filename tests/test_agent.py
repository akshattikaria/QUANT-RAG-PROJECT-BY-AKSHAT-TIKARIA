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

from agent import (
    SYSTEM_PROMPT,
    AgentError,
    AnalysisDeclined,
    QuantAgent,
    ResultValidationError,
    _validate_direction,
    _validate_invested,
    _validate_percent,
    _validate_start,
    _with_live_note,
)
from reviewer import REVIEWER_PROMPT, ReviewerAgent, ReviewRecord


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


def approving_reviewer() -> ReviewerAgent:
    """Explicit protocol-test approval; never used by production analysis."""
    response = json.dumps(
        {"approved": True, "critique": "Scripted protocol-test approval.", "findings": []}
    )
    return ReviewerAgent(ScriptedModel([response] * 10))


def rejected_review(category: str = "lookahead_bias") -> str:
    """Return an explicit scripted quantitative critique for the revision path."""
    return json.dumps(
        {
            "approved": False,
            "critique": "The candidate uses observations unavailable at the decision date.",
            "findings": [
                {
                    "category": category,
                    "message": (
                        "Use a trailing window and lag positions before multiplying returns."
                    ),
                }
            ],
        }
    )


def approved_review() -> str:
    """Represent a review with no identified quantitative flaw in protocol tests."""
    return json.dumps({"approved": True, "critique": "No logic flaw identified.", "findings": []})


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
    result = QuantAgent(model, retriever, sandbox, reviewer=approving_reviewer()).answer(
        "AAPL moving average"
    )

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
    result = QuantAgent(model, StubRetriever(), sandbox, reviewer=approving_reviewer()).answer(
        "AAPL average"
    )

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
    result = QuantAgent(model, StubRetriever(), sandbox, reviewer=approving_reviewer()).answer(
        "AAPL average"
    )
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
    result = QuantAgent(model, StubRetriever(), sandbox, reviewer=approving_reviewer()).answer(
        "AAPL analysis"
    )

    assert result.attempts == 2
    assert result.value == {"a": [1.0, 2]}


def test_exhausted_repairs_never_return_partial_or_model_answer() -> None:
    model = ScriptedModel(["first", "second"])
    sandbox = ScriptedSandbox([StubExecution(False, error="KeyError: x")] * 2)
    with pytest.raises(AgentError, match="failed after 2 attempts: KeyError"):
        QuantAgent(
            model, StubRetriever(), sandbox, max_attempts=2, reviewer=approving_reviewer()
        ).answer("AAPL")
    assert len(model.calls) == len(sandbox.calls) == 2


def test_no_context_does_not_call_model_or_sandbox() -> None:
    model = ScriptedModel([])
    sandbox = ScriptedSandbox([])
    with pytest.raises(AgentError, match="No financial data context"):
        QuantAgent(model, StubRetriever([]), sandbox, reviewer=approving_reviewer()).answer(
            "unknown ticker"
        )
    assert model.calls == sandbox.calls == []


def test_gemini_text_blocks_and_single_code_fence() -> None:
    model = ScriptedModel(
        [AIMessage(content=[{"type": "text", "text": "```python\nprint('json')\n```"}])]
    )
    sandbox = ScriptedSandbox([StubExecution(True, valid_output())])
    result = QuantAgent(model, StubRetriever(), sandbox, reviewer=approving_reviewer()).answer(
        "AAPL"
    )
    assert result.code == "print('json')"


def test_empty_model_content_is_repaired_without_execution() -> None:
    model = ScriptedModel(["", "complete program"])
    sandbox = ScriptedSandbox([StubExecution(True, valid_output())])
    result = QuantAgent(model, StubRetriever(), sandbox, reviewer=approving_reviewer()).answer(
        "AAPL"
    )
    assert result.attempts == 2
    assert len(sandbox.calls) == 1


def test_llm_transport_failure_is_not_treated_as_python_error() -> None:
    model = ScriptedModel([RuntimeError("sensitive transport details")])
    sandbox = ScriptedSandbox([])
    with pytest.raises(
        AgentError, match=r"Language model request failed \(RuntimeError\)"
    ) as raised:
        QuantAgent(model, StubRetriever(), sandbox, reviewer=approving_reviewer()).answer("AAPL")
    assert "sensitive" not in str(raised.value)
    assert sandbox.calls == []


@pytest.mark.parametrize("attempts", [0, 11, True, 1.5])
def test_invalid_retry_limits_rejected(attempts: Any) -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        QuantAgent(
            ScriptedModel([]),
            StubRetriever(),
            ScriptedSandbox([]),
            attempts,
            reviewer=approving_reviewer(),
        )


@pytest.mark.parametrize("query", ["", " ", "x" * 8_001])
def test_invalid_queries_rejected(query: str) -> None:
    with pytest.raises(ValueError, match="query"):
        QuantAgent(
            ScriptedModel([]), StubRetriever(), ScriptedSandbox([]), reviewer=approving_reviewer()
        ).answer(query)


@pytest.mark.parametrize("checksum", [None, "invalid", "a" * 63, "g" * 64])
def test_source_checksum_required_before_model_generation(checksum: Any) -> None:
    retriever = StubRetriever()
    retriever.documents[0].metadata["sha256"] = checksum
    model = ScriptedModel([])
    sandbox = ScriptedSandbox([])
    with pytest.raises(AgentError, match="SHA-256"):
        QuantAgent(model, retriever, sandbox, reviewer=approving_reviewer()).answer("AAPL")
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
    result = QuantAgent(model, retriever, sandbox, reviewer=approving_reviewer()).answer(
        "AAPL market capitalization"
    )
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
    result = QuantAgent(model, retriever, sandbox, reviewer=approving_reviewer()).answer(
        "Total in uploaded budget.csv"
    )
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
    script = """import pandas as pd
frame = pd.read_parquet(DATA_DIR / "TEST_prices.parquet", engine="pyarrow")
value = float(frame["Adj Close"].mean())
print(json.dumps({"answer": "Synthetic fixture mean", "value": value,
                  "unit": "USD", "as_of": frame["Date"].max().strftime("%Y-%m-%d")},
                 allow_nan=False))
"""
    logical_error = script.replace('frame["Adj Close"].mean()', 'frame["Adj Close"].head(2).mean()')
    model = ScriptedModel(
        [logical_error, script.replace('frame["Adj Close"]', 'frame["missing"]'), script]
    )
    reviewer_model = ScriptedModel(
        [rejected_review("rolling_window"), approved_review(), approved_review()]
    )
    backend = execution.SubprocessSandbox(tmp_path, timeout_seconds=20)
    result = QuantAgent(model, retriever, backend, reviewer=ReviewerAgent(reviewer_model)).answer(
        "Calculate TEST fixture mean"
    )

    assert result.value == pytest.approx(3.0)
    assert result.attempts == 3
    assert result.as_of == "2000-01-03"
    assert result.sources[0]["sha256"] == checksum
    assert "REVIEWER_CRITIQUE" in model.calls[1][-1].content
    assert "KeyError" in model.calls[2][-1].content
    assert [review.decision for review in result.reviews] == [
        "revision_required",
        "approved",
        "approved",
    ]
    assert len(reviewer_model.calls) == 3
    assert hashlib.sha256(source.read_bytes()).hexdigest() == checksum


@pytest.mark.parametrize("category", ["lookahead_bias", "rolling_window", "data_leakage"])
def test_quantitative_critique_rewrites_before_any_execution(category: str) -> None:
    """A rejection changes the author conversation but never reaches the REPL."""
    writer = ScriptedModel(["biased program", "corrected program"])
    reviewer_model = ScriptedModel([rejected_review(category), approved_review()])
    sandbox = ScriptedSandbox([StubExecution(True, valid_output())])
    result = QuantAgent(
        writer,
        StubRetriever(),
        sandbox,
        reviewer=ReviewerAgent(reviewer_model),
    ).answer("Calculate a trailing AAPL strategy return")

    assert result.attempts == 2
    assert [call[0] for call in sandbox.calls] == ["corrected program"]
    assert [record.decision for record in result.reviews] == ["revision_required", "approved"]
    assert category in writer.calls[1][-1].content
    assert "not executed" in writer.calls[1][-1].content
    assert "lag positions" in writer.calls[1][-1].content
    assert result.reviews[0].code_sha256 == hashlib.sha256(b"biased program").hexdigest()
    assert result.reviews[1].code_sha256 == hashlib.sha256(result.code.encode()).hexdigest()
    assert result.reviews[0].attempt == 1
    assert result.reviews[1].attempt == 2
    for candidate, call in zip(
        ["biased program", "corrected program"], reviewer_model.calls, strict=True
    ):
        assert len(call) == 2  # No author claims, runtime diagnostics, or previous review history.
        payload = json.loads(call[1].content)
        assert payload["python_code"] == candidate
        assert payload["question"] == result.query
        assert payload["RETRIEVED_DATA_CONTEXT"][0]["metadata"]["file"] == "AAPL_prices.parquet"


def test_all_reviews_rejected_exhaust_budget_without_execution() -> None:
    writer = ScriptedModel(["first bias", "second bias"])
    model = ScriptedModel([rejected_review(), rejected_review()])
    sandbox = ScriptedSandbox([])
    with pytest.raises(AgentError, match="failed after 2 attempts") as raised:
        QuantAgent(writer, StubRetriever(), sandbox, 2, reviewer=ReviewerAgent(model)).answer(
            "AAPL strategy return"
        )
    assert sandbox.calls == []
    assert len(writer.calls) == len(model.calls) == 2
    assert [review.decision for review in raised.value.reviews] == [
        "revision_required",
        "revision_required",
    ]


@pytest.mark.parametrize("response", [RuntimeError("private-provider-sentinel"), "not JSON"])
def test_review_failure_never_executes_or_rewrites_blindly(
    response: Any, caplog: pytest.LogCaptureFixture
) -> None:
    writer = ScriptedModel(["candidate program"])
    model = ScriptedModel([response, response])
    sandbox = ScriptedSandbox([])
    with pytest.raises(AgentError, match="review could not be completed") as raised:
        QuantAgent(writer, StubRetriever(), sandbox, reviewer=ReviewerAgent(model)).answer("AAPL")
    assert sandbox.calls == []
    assert len(writer.calls) == 1
    # Only a badly formatted reply is requested again, and only once.
    assert len(model.calls) == (1 if isinstance(response, Exception) else 2)
    assert raised.value.reviews[0].decision == "error"
    assert "private-provider-sentinel" not in str(raised.value)
    assert "private-provider-sentinel" not in caplog.text


def test_runtime_repair_must_pass_a_fresh_review() -> None:
    writer = ScriptedModel(["first program", "biased repair", "correct repair"])
    model = ScriptedModel([approved_review(), rejected_review(), approved_review()])
    sandbox = ScriptedSandbox(
        [StubExecution(False, error="KeyError: x"), StubExecution(True, valid_output())]
    )
    result = QuantAgent(writer, StubRetriever(), sandbox, reviewer=ReviewerAgent(model)).answer(
        "AAPL"
    )
    assert result.attempts == 3
    assert [call[0] for call in sandbox.calls] == ["first program", "correct repair"]
    assert [review.attempt for review in result.reviews] == [1, 2, 3]
    assert "KeyError: x" in writer.calls[1][-1].content
    assert "REVIEWER_CRITIQUE" in writer.calls[2][-1].content


def test_writer_failure_preserves_previous_review_audit() -> None:
    writer = ScriptedModel(["biased program", RuntimeError("sensitive writer failure")])
    model = ScriptedModel([rejected_review()])
    sandbox = ScriptedSandbox([])
    with pytest.raises(AgentError, match="Language model request failed") as raised:
        QuantAgent(writer, StubRetriever(), sandbox, reviewer=ReviewerAgent(model)).answer("AAPL")
    assert len(raised.value.reviews) == 1
    assert raised.value.reviews[0].decision == "revision_required"
    assert sandbox.calls == []


@pytest.mark.parametrize("override", [{"attempt": 2}, {"code_sha256": "b" * 64}])
def test_mismatched_review_cannot_authorize_a_different_candidate(
    override: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    reviewer = approving_reviewer()
    record = ReviewRecord(
        **{
            "attempt": 1,
            "code_sha256": hashlib.sha256(b"candidate").hexdigest(),
            "decision": "approved",
            "critique": "Approved other candidate.",
            "findings": (),
            **override,
        }
    )
    monkeypatch.setattr(reviewer, "review", lambda *args, **kwargs: record)
    sandbox = ScriptedSandbox([])
    with pytest.raises(AgentError) as raised:
        QuantAgent(
            ScriptedModel(["candidate"]), StubRetriever(), sandbox, reviewer=reviewer
        ).answer("AAPL")
    assert sandbox.calls == []
    assert raised.value.reviews[0].attempt == 1
    assert raised.value.reviews[0].code_sha256 == hashlib.sha256(b"candidate").hexdigest()
    assert raised.value.reviews[0].decision == "error"


def test_sandbox_infrastructure_failure_preserves_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = ScriptedSandbox([])

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("private executor failure")

    monkeypatch.setattr(sandbox, "execute", fail)
    with pytest.raises(AgentError, match="Sandbox infrastructure failed") as raised:
        QuantAgent(
            ScriptedModel(["candidate"]), StubRetriever(), sandbox, reviewer=approving_reviewer()
        ).answer("AAPL")
    assert raised.value.reviews[0].decision == "approved"
    assert "private executor" not in str(raised.value)


def test_program_split_across_text_blocks_is_joined_exactly() -> None:
    """Gemini can split one reply into blocks in the middle of a filename."""
    code = 'frame = pd.read_parquet(DATA_DIR / "AAPL_prices.parquet", engine="pyarrow")'
    blocks = [{"type": "text", "text": code[:47]}, {"type": "text", "text": code[47:]}]
    model = ScriptedModel([AIMessage(content=blocks)])
    sandbox = ScriptedSandbox([StubExecution(True, valid_output())])
    result = QuantAgent(model, StubRetriever(), sandbox, reviewer=approving_reviewer()).answer(
        "AAPL"
    )
    assert result.code == code


def test_reviewed_decline_returns_its_reason_instead_of_a_number() -> None:
    reason = "The data covers one year, so a five-year return cannot be calculated."
    sandbox = ScriptedSandbox([StubExecution(True, json.dumps({"cannot_answer": reason}))])
    agent = QuantAgent(
        ScriptedModel(["print('decline')"]), StubRetriever(), sandbox, reviewer=approving_reviewer()
    )
    with pytest.raises(AnalysisDeclined) as declined:
        agent.answer("AAPL five-year return")
    assert declined.value.reason == reason
    assert [review.decision for review in declined.value.reviews] == ["approved"]


@pytest.mark.parametrize(
    "output",
    [
        {"cannot_answer": ""},
        {"cannot_answer": 5},
        {"cannot_answer": "x" * 501},
        {"cannot_answer": "hidden\x00text"},
        {"cannot_answer": "No data", "value": 1.0},
    ],
)
def test_malformed_declines_are_repaired_not_shown(output: dict[str, Any]) -> None:
    sandbox = ScriptedSandbox(
        [StubExecution(True, json.dumps(output)), StubExecution(True, valid_output())]
    )
    agent = QuantAgent(
        ScriptedModel(["print('bad')", "print('good')"]),
        StubRetriever(),
        sandbox,
        reviewer=approving_reviewer(),
    )
    assert agent.answer("AAPL").attempts == 2


@pytest.mark.parametrize(
    ("answer", "value"),
    [
        ("Apple dropped by -9.03 USD today.", {"drop_today": -9.03}),
        ("The investment fell by $-23.00.", -23.0035),
        ("Microsoft rose by 16.90 USD.", -16.902),
        ("Apple fell 9.03 USD today.", 9.029998),
        ("Tesla declined by 14.52%.", 0.14523),
        ("It fell from 12 to 10 and then rose by 3.00.", [-3.0]),
    ],
)
def test_direction_words_must_match_the_calculated_sign(answer: str, value: Any) -> None:
    with pytest.raises(ResultValidationError, match="answer says"):
        _validate_direction(answer, value)


@pytest.mark.parametrize(
    ("answer", "value"),
    [
        ("Apple rose by 9.03 today and fell by 14.69 over a month.", [9.029998, -14.69000244]),
        ("Total units increased by 3.64% from January.", 3.6363),
        ("Tesla fell 14.52% on 2026-07-23.", -0.14523),
        ("It dropped by 1,234.50 dollars.", -1234.5),
        ("Volatility is 0.35; Tesla is riskier.", 0.35),
        ("Spend rose by about a third; the total is 40.", -40),
    ],
)
def test_direction_check_accepts_consistent_answers(answer: str, value: Any) -> None:
    _validate_direction(answer, value)


def test_wrong_direction_is_sent_back_for_repair() -> None:
    def output(answer: str) -> StubExecution:
        payload = {"answer": answer, "value": 9.03, "unit": "USD", "as_of": "2026-01-02"}
        return StubExecution(True, json.dumps(payload))

    writer = ScriptedModel(["first program", "repaired program"])
    sandbox = ScriptedSandbox([output("Apple dropped by 9.03."), output("Apple rose by 9.03.")])
    result = QuantAgent(writer, StubRetriever(), sandbox, reviewer=approving_reviewer()).answer(
        "How much did AAPL drop?"
    )
    assert result.answer == "Apple rose by 9.03."
    assert result.attempts == 2
    assert "signed change" in str(writer.calls[1][-1].content)


@pytest.mark.parametrize("reviewed", [False, True])
def test_programs_run_without_review_unless_a_reviewer_is_configured(reviewed: bool) -> None:
    writer = ScriptedModel(["print('program')"])
    reviewer = approving_reviewer() if reviewed else None
    result = QuantAgent(
        writer,
        StubRetriever(),
        ScriptedSandbox([StubExecution(True, valid_output())]),
        1,
        reviewer=reviewer,
    ).answer("AAPL")
    assert [review.decision for review in result.reviews] == (["approved"] if reviewed else [])
    assert ("Reviewer Agent" in str(writer.calls[0][0].content)) is reviewed


@pytest.mark.parametrize(
    "extra",
    [
        {"value": None},
        {"answer": "No headcount column", "value": None, "unit": "none", "as_of": "2026-01-02"},
        {"value": []},
    ],
)
def test_a_decline_with_empty_extra_fields_still_gives_its_reason(extra: dict[str, Any]) -> None:
    """A real run used all three attempts and showed an error instead of this reason."""
    reason = "budget.csv has no headcount column."
    sandbox = ScriptedSandbox([StubExecution(True, json.dumps({"cannot_answer": reason} | extra))])
    with pytest.raises(AnalysisDeclined) as declined:
        QuantAgent(ScriptedModel(["program"]), StubRetriever(), sandbox).answer("Headcount?")
    assert declined.value.reason == reason


@pytest.mark.parametrize("payload", [{"answer": "No data"}, {**json.loads(valid_output(None))}])
def test_an_empty_answer_is_told_how_to_decline(payload: dict[str, Any]) -> None:
    writer = ScriptedModel(["first", "second"])
    sandbox = ScriptedSandbox(
        [
            StubExecution(True, json.dumps(payload)),
            StubExecution(True, json.dumps({"cannot_answer": "No headcount column."})),
        ]
    )
    with pytest.raises(AnalysisDeclined):
        QuantAgent(writer, StubRetriever(), sandbox).answer("Headcount?")
    assert "cannot_answer" in str(writer.calls[1][-1].content)


@pytest.mark.parametrize(
    ("query", "answer"),
    [
        # A real answer that the reviewer approved: the file starts on 2025-12-19.
        ("$1,000 in on the first trading day of 2026?", "First trading day of 2026 (2025-12-19)"),
        ("How is Apple doing year to date?", "Up 24% from 2025-12-19 to 2026-12-18"),
        ("What changed since March 2026?", "Up from 2025-12-19"),
        ("If I put $2000 in at the start of 2026?", "Bought on 2025-12-19"),
        ("Growth since the beginning of 2026?", "It rose by 3%."),
        ("Growth since the beginning of 2026?", "It rose by 3% as of 2026-12-18."),
    ],
)
def test_a_start_before_the_named_year_or_not_stated_is_rejected(query: str, answer: str) -> None:
    with pytest.raises(ResultValidationError, match="2026"):
        _validate_start(query, answer, "2026-12-18")


@pytest.mark.parametrize(
    ("query", "answer", "as_of"),
    [
        ("$1,000 in on the first trading day of 2026?", "Bought on 2026-01-02", "2026-12-18"),
        ("Close on the first trading day of 2026?", "450 on 2026-01-02", "2026-01-02"),
        ("Growth since the start of 2026?", "From the 2025-12-31 close", "2026-12-18"),
        ("Compare 2025 with the start of 2026", "2025-06-02 and 2026-01-02", "2026-12-18"),
        ("The start of 2026 against the year before?", "2025-06-02", "2026-12-18"),
        ("$5,000 in on the first available day?", "Bought on 2025-12-19", "2026-12-18"),
        ("What is Apple's price?", "Closing price", "2026-12-18"),
    ],
)
def test_the_start_check_accepts_correct_dates_and_other_questions(
    query: str, answer: str, as_of: str
) -> None:
    _validate_start(query, answer, as_of)


@pytest.mark.parametrize(
    ("query", "column", "accepted"),
    [
        ("If I had put $1,000 into Microsoft in 2026, what is it worth?", "Close", False),
        ("If I invested 5000 in Apple, what would I have now?", "Close", False),
        ("If I had put $1,000 into Microsoft in 2026, what is it worth?", "Adj Close", True),
        ("Put $1,000 into Apple at the closing price: worth now?", "Close", True),
        ("I put $1,000 into Apple; ignoring dividends, what now?", "Close", True),
        ("What are my 10 Apple shares worth?", "Close", True),
    ],
)
def test_invested_money_counts_dividends(query: str, column: str, accepted: bool) -> None:
    code = f"pd.read_parquet(DATA_DIR / 'AAPL_prices.parquet')['{column}']"
    if accepted:
        _validate_invested(query, code, [PRICE_SOURCE])
    else:
        with pytest.raises(ResultValidationError, match="dividends"):
            _validate_invested(query, code, [PRICE_SOURCE])
    _validate_invested(query, "upload_savings.parquet", [PRICE_SOURCE])


PRICE_SOURCE = {"kind": "prices", "file": "AAPL_prices.parquet", "date_end": "2026-12-18"}


def test_answers_about_now_say_that_prices_are_not_live() -> None:
    answer = _with_live_note(
        "What is Apple's price right now?",
        "The closing price is 337.76.",
        'pd.read_parquet(DATA_DIR / "AAPL_prices.parquet")',
        "2026-12-18",
        [PRICE_SOURCE],
    )
    assert answer == (
        "The closing price is 337.76. Live prices are not available; "
        "daily prices end on 2026-12-18."
    )


@pytest.mark.parametrize(
    ("query", "answer", "code", "as_of"),
    [
        ("Apple's price on 2026-12-18?", "337.76", "AAPL_prices.parquet", "2026-12-18"),
        ("Price now?", "Live prices are not available.", "AAPL_prices.parquet", "2026-12-18"),
        ("Current market cap?", "4.9T", "AAPL_financials.parquet", "2026-12-18"),
        ("Budget left today?", "300", "upload_budget.parquet", "2026-12-18"),
        ("Price now?", "337.76", "AAPL_prices.parquet", "2026-11-05"),
        ("Price now?", "x" * 1_990, "AAPL_prices.parquet", "2026-12-18"),
    ],
)
def test_the_live_price_note_is_added_only_where_it_applies(
    query: str, answer: str, code: str, as_of: str
) -> None:
    assert _with_live_note(query, answer, code, as_of, [PRICE_SOURCE]) == answer


def test_the_agent_applies_the_start_check_and_the_live_price_note() -> None:
    def output(day: str) -> StubExecution:
        payload = json.loads(valid_output()) | {"answer": f"Bought on {day}."}
        return StubExecution(True, json.dumps(payload))

    writer = ScriptedModel(["wrong start", 'right start "AAPL_prices.parquet"'])
    sandbox = ScriptedSandbox([output("2024-12-19"), output("2025-01-03")])
    result = QuantAgent(writer, StubRetriever(), sandbox).answer(
        "If I bought AAPL on the first trading day of 2025, what is it worth now?"
    )
    assert result.attempts == 2
    assert "2024-12-19" in str(writer.calls[1][-1].content)
    assert result.answer == (
        "Bought on 2025-01-03. Live prices are not available; daily prices end on 2026-01-02."
    )


@pytest.mark.parametrize("prompt", [SYSTEM_PROMPT, REVIEWER_PROMPT])
def test_writer_and_reviewer_agree_on_price_columns_and_live_prices(prompt: str) -> None:
    text = " ".join(prompt.replace("'", "").split())
    adjusted = text.index("for what an investor earned and for statistics")
    assert text[:adjusted].endswith(("Use Adj Close ", "Adj Close is correct "))
    price_rule = text[text.rindex("Unless the question names one", 0, adjusted) : adjusted]
    assert "a price change in dollars or in percent" in price_rule
    assert "what a stated number of shares is worth" in price_rule.replace("\n", " ")
    assert "what money put in earlier is worth later" in text[adjusted:]
    assert "currency not stated" in text
    assert "live prices are not available" in text


def test_writer_is_warned_when_the_reviewer_suggests_a_blocked_method() -> None:
    """A replay of a real run that used every attempt on a method the policy blocks."""
    rejection = json.dumps(
        {
            "critique": "Group by month, for example with .dt.to_period('M') and then .mean().",
            "findings": [{"category": "other", "message": "Extract the month from Date."}],
            "approved": False,
        }
    )
    blocked_program = "df = pd.DataFrame({'a': [1]})\nprint(df.agg('sum'))"
    writer = ScriptedModel([blocked_program, "corrected program"])
    result = QuantAgent(
        writer,
        StubRetriever(),
        ScriptedSandbox([StubExecution(True, valid_output())]),
        reviewer=ReviewerAgent(ScriptedModel([rejection, approved_review()])),
    ).answer("What is the average monthly spend?")
    note = str(writer.calls[1][-1].content).partition("REVIEWER_CRITIQUE")[0]
    assert result.attempts == 2
    assert "do not use them: .to_period()." in note
    assert "%Y-%m" in note
    assert ".agg()" in note and "also have failed the static policy" in note


@pytest.mark.parametrize(
    ("answer", "value", "unit"),
    [
        ("The total return is 0.238487 or 23.85%.", 0.23848667, "%"),
        ("The maximum drawdown is -38.96%.", -0.38960162, "percent"),
        ("Total returns using dividend-adjusted prices.", {"AAPL": 0.2385, "MSFT": -0.0618}, "%"),
        ("The return was 120.00%.", 1.2, "%"),
    ],
)
def test_a_fraction_cannot_be_labelled_as_a_percentage(answer: str, value: Any, unit: str) -> None:
    with pytest.raises(ResultValidationError, match="multiplied by 100"):
        _validate_percent(answer, value, unit)


@pytest.mark.parametrize(
    ("answer", "value", "unit"),
    [
        ("The total return is 23.85%.", 23.848667, "%"),
        ("Total returns over the period.", {"AAPL": 23.85, "MSFT": -6.18}, "%"),
        ("The price rose by 0.45% on the day.", 0.4512, "%"),
        ("The annualized volatility is 48.52%.", 0.4852, "ratio"),
        ("There was no change.", 0.0, "%"),
    ],
)
def test_percent_check_accepts_matching_labels(answer: str, value: Any, unit: str) -> None:
    _validate_percent(answer, value, unit)


def test_mislabelled_percentage_is_sent_back_for_repair() -> None:
    def output(value: float) -> StubExecution:
        payload = {"answer": "It is 23.85%.", "value": value, "unit": "%", "as_of": "2026-01-02"}
        return StubExecution(True, json.dumps(payload))

    writer = ScriptedModel(["first program", "repaired program"])
    sandbox = ScriptedSandbox([output(0.2385), output(23.85)])
    result = QuantAgent(writer, StubRetriever(), sandbox, reviewer=approving_reviewer()).answer(
        "What is AAPL's total return?"
    )
    assert (result.value, result.attempts) == (23.85, 2)
    assert "multiplied by 100" in str(writer.calls[1][-1].content)
