"""Run the evaluation: ``python -m evals.run {check,retrieval,estimate,live,report}``.

Only ``live`` contacts Gemini, and only with ``--confirm-spend``. It appends every
run to a JSONL file, so an interrupted evaluation resumes without repeating work.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage

from agent import (
    SYSTEM_PROMPT,
    AgentError,
    AnalysisDeclined,
    QuantAgent,
    ResultValidationError,
    _parse_result,
)
from config import PROJECT_ROOT, Settings, create_llm, create_reviewer_llm
from evals.grading import grade
from evals.questions import FILES_DIR, QUESTIONS, UPLOAD_FILES, Question, Reference
from evals.report import summarize
from main import create_sandbox
from retriever import RetrievalError, SchemaRetriever
from reviewer import REVIEWER_PROMPT, ReviewerAgent, ReviewerError, ReviewRecord
from sandbox import ExecutionBackend
from uploads import UploadStore

RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
RATE_LIMIT_PAUSE_SECONDS = 60
ARMS = ("reviewed", "unreviewed")
# Standard paid price per million tokens for gemini-3.5-flash-lite, checked 2026-12-22.
INPUT_PRICE, OUTPUT_PRICE = 0.30, 2.50


def cost(input_tokens: int, output_tokens: int) -> float:
    """Price tokens at the paid tier; the free tier costs nothing."""
    return (input_tokens * INPUT_PRICE + output_tokens * OUTPUT_PRICE) / 1_000_000


@dataclass
class Pacer:
    """Space out model calls, keeping the waiting time out of measured latency."""

    interval: float = 0.0
    waited: float = 0.0
    _next: float = 0.0

    def wait(self) -> None:
        delay = max(0.0, self._next - time.monotonic())
        if delay:
            time.sleep(delay)
            self.waited += delay
        self._next = time.monotonic() + self.interval


@dataclass
class RecordingModel:
    """Measure each model call without changing its input or output."""

    model: Any
    role: str
    pacer: Pacer = field(default_factory=Pacer)
    last_text: str = ""
    calls: list[dict[str, Any]] = field(default_factory=list)

    def invoke(self, input: Sequence[BaseMessage]) -> Any:
        self.pacer.wait()
        started = time.monotonic()
        call: dict[str, Any] = {"role": self.role, "input": 0, "output": 0, "error": None}
        self.calls.append(call)
        try:
            response = self.model.invoke(input)
        except Exception as exc:
            call["error"] = type(exc).__name__
            raise
        finally:
            call["seconds"] = round(time.monotonic() - started, 3)
        self.last_text = str(getattr(response, "content", response))
        usage = getattr(response, "usage_metadata", None) or {}
        call["input"] = int(usage.get("input_tokens", 0))
        call["output"] = int(usage.get("output_tokens", 0))
        return response


class RecordingReviewer(ReviewerAgent):
    """Keep reviewed programs so rejected ones can be checked afterwards."""

    def __init__(self, llm: RecordingModel) -> None:
        super().__init__(llm)
        self.recording = llm
        self.failure: dict[str, str] | None = None
        self.reviewed: list[tuple[ReviewRecord, str, list[dict[str, Any]]]] = []

    def review(
        self, query: str, code: str, context: list[dict[str, Any]], *, attempt: int
    ) -> ReviewRecord:
        try:
            record = super().review(query, code, context, attempt=attempt)
        except ReviewerError as exc:
            self.failure = {
                "reason": f"{type(exc.__cause__).__name__}: {exc.__cause__}"[:500],
                "text": self.recording.last_text[:4000],
            }
            raise
        self.reviewed.append((record, code, context))
        return record


class ApprovingReviewer(ReviewerAgent):
    """The comparison arm: approve everything without calling a model."""

    def __init__(self) -> None:
        super().__init__(llm=None)  # type: ignore[arg-type]

    def review(
        self, query: str, code: str, context: list[dict[str, Any]], *, attempt: int
    ) -> ReviewRecord:
        return ReviewRecord(
            attempt=attempt,
            code_sha256=hashlib.sha256(code.encode("utf-8")).hexdigest(),
            decision="approved",
            critique="Review skipped for the unreviewed evaluation arm.",
            findings=(),
        )


def _grade(question: Question, reference: Reference, value: Any, unit: str) -> str:
    if question.answer is None:
        return "should_have_declined"
    return grade(
        value, unit, question.answer(reference), kind=question.kind, any_sign=question.any_sign
    )


def _rejected_outcome(
    question: Question,
    reference: Reference,
    sandbox: ExecutionBackend,
    code: str,
    context: list[dict[str, Any]],
) -> str:
    """Execute a rejected program to learn whether the rejection was justified."""
    checksums = {item["metadata"]["file"]: item["metadata"]["sha256"] for item in context}
    execution = sandbox.execute(code, list(checksums), checksums)
    if not execution.success:
        return "no_answer"
    try:
        parsed = _parse_result(execution.output)
    except ResultValidationError:
        return "no_answer"
    return _grade(question, reference, parsed["value"], parsed["unit"])


def run_question(
    question: Question,
    reference: Reference,
    *,
    arm: str,
    writer: Any,
    reviewer_model: Any,
    retriever: SchemaRetriever,
    sandbox: ExecutionBackend,
    max_attempts: int,
    pacer: Pacer | None = None,
) -> dict[str, Any]:
    """Ask once and grade the result, separating service failures from wrong answers."""
    pacer = pacer or Pacer()
    recording_writer = RecordingModel(writer, "writer", pacer)
    recording_reviewer = RecordingModel(reviewer_model, "reviewer", pacer)
    reviewer: ReviewerAgent = (
        RecordingReviewer(recording_reviewer) if arm == "reviewed" else ApprovingReviewer()
    )
    text = reference.fill(question.text)
    row: dict[str, Any] = {
        "id": question.id,
        "category": question.category,
        "arm": arm,
        "question": text,
        "expected": question.answer(reference) if question.answer else None,
    }
    waited, started = pacer.waited, time.monotonic()
    try:
        result = QuantAgent(
            recording_writer, retriever, sandbox, max_attempts, reviewer=reviewer
        ).answer(text)
        row |= {
            "outcome": _grade(question, reference, result.value, result.unit),
            "value": result.value,
            "unit": result.unit,
            "as_of": result.as_of,
            "answer": result.answer,
            "attempts": result.attempts,
            "code": result.code,
        }
    except AgentError as exc:
        calls = recording_writer.calls + recording_reviewer.calls
        if any(call["error"] for call in calls) or str(exc).startswith("Sandbox infrastructure"):
            row["outcome"] = "service_error"
        else:
            row["outcome"] = "correct" if question.answer is None else "no_answer"
        row["error"] = str(exc)[:1000]
        row["declined"] = isinstance(exc, AnalysisDeclined)
    row["seconds"] = round(time.monotonic() - started - (pacer.waited - waited), 3)
    row["calls"] = recording_writer.calls + recording_reviewer.calls
    row["cost"] = sum(cost(call["input"], call["output"]) for call in row["calls"])
    if isinstance(reviewer, RecordingReviewer):
        row["review_failure"] = reviewer.failure
        row["reviews"] = [
            record.to_dict()
            | (
                {
                    "code": code,
                    "would_have_been": _rejected_outcome(
                        question, reference, sandbox, code, context
                    ),
                }
                if record.decision == "revision_required"
                else {}
            )
            for record, code, context in reviewer.reviewed
        ]
    return row


@contextmanager
def workspace(settings: Settings) -> Iterator[Settings]:
    """Combine market data with the sample uploads, away from the real workspace."""
    with tempfile.TemporaryDirectory(prefix="quant-rag-eval-") as temporary:
        store = UploadStore(settings, Path(temporary) / "workspace")
        for name in UPLOAD_FILES:
            store.add_upload(name, (FILES_DIR / name).read_bytes())
        yield store.snapshot_settings()


def retrieval_results(
    retriever: SchemaRetriever, reference: Reference
) -> list[tuple[Question, list[str], list[str]]]:
    """Return needed and missing files per answerable question; no model is involved."""
    results = []
    for question in QUESTIONS:
        if question.answer is None:
            continue
        documents = retriever.retrieve(reference.fill(question.text), k=4)
        found = {str(doc.metadata.get("display_name") or doc.metadata["file"]) for doc in documents}
        needed = list(question.files)
        results.append((question, needed, [name for name in needed if name not in found]))
    return results


def _select(ids: Sequence[str] | None) -> list[Question]:
    if not ids:
        return list(QUESTIONS)
    chosen = [question for question in QUESTIONS if question.id in ids]
    if len(chosen) != len(set(ids)):
        raise SystemExit("Unknown question id")
    return chosen


def check(settings: Settings) -> int:
    """Confirm every reference answer exists and every known mistake is graded wrong."""
    reference = Reference(settings.data_dir)
    problems = 0
    for question in QUESTIONS:
        if question.answer is None:
            continue
        expected = question.answer(reference)
        if _grade(question, reference, expected, "") != "correct":
            problems += 1
            print(f"{question.id}: reference answer does not grade as correct")
        if question.trap and _grade(question, reference, question.trap(reference), "") != "wrong":
            problems += 1
            print(f"{question.id}: a known mistake is too close to the reference answer")
    traps = sum(question.trap is not None for question in QUESTIONS)
    print(f"{len(QUESTIONS)} questions, {traps} known mistakes, {problems} problems")
    return 1 if problems else 0


def show_retrieval(settings: Settings) -> int:
    """Report how often search supplies every file a question needs."""
    with workspace(settings) as active:
        results = retrieval_results(
            SchemaRetriever.load(active.data_dir, active.index_dir), Reference(settings.data_dir)
        )
    for question, _, missing in results:
        if missing:
            print(f"{question.id} [{question.category}] missing {', '.join(missing)}")
    complete = sum(not missing for _, _, missing in results)
    print(f"All needed files found for {complete}/{len(results)} questions")
    return 0


def show_estimate(settings: Settings, ids: Sequence[str] | None, repeats: int) -> int:
    """Estimate calls and paid-tier cost from real prompt sizes; no model is called."""
    questions = _select(ids)
    reference = Reference(settings.data_dir)
    writer_chars = reviewer_chars = 0
    with workspace(settings) as active:
        retriever = SchemaRetriever.load(active.data_dir, active.index_dir)
        for question in questions:
            try:
                documents = retriever.retrieve(reference.fill(question.text), k=4)
            except RetrievalError:
                continue
            context = sum(
                len(json.dumps({"schema": doc.page_content, "metadata": doc.metadata}))
                for doc in documents
            )
            writer_chars += len(SYSTEM_PROMPT) + context
            reviewer_chars += len(REVIEWER_PROMPT) + context + 1_500
    # Low: first attempt succeeds with short output. High: every run uses all
    # attempts, output includes long hidden reasoning, and prompts keep growing.
    for label, attempts, output, growth in (("low", 1, 500, 1.0), ("high", 3, 3_000, 1.3)):
        writer_calls = len(questions) * repeats * len(ARMS) * attempts
        reviewer_calls = len(questions) * repeats * attempts
        input_tokens = (writer_chars * len(ARMS) + reviewer_chars) / 4 * repeats * attempts * growth
        calls = writer_calls + reviewer_calls
        print(
            f"{label}: {calls} calls, {input_tokens / 1e6:.2f}M input tokens, "
            f"${cost(int(input_tokens), calls * output):.2f}"
        )
    return 0


def _completed(path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    """Read finished runs; service errors are retried when an evaluation resumes."""
    rows: dict[tuple[str, str, int], dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            rows[(row["id"], row["arm"], row["repeat"])] = row
    return rows


def _rate_limited(row: dict[str, Any]) -> bool:
    return any("RateLimit" in (call["error"] or "") for call in row["calls"])


def live(settings: Settings, arguments: argparse.Namespace) -> int:
    """Run real Gemini calls, starting no new question once the cost limit is reached."""
    if not arguments.confirm_spend:
        print("Live runs use your Gemini quota. Add --confirm-spend to continue.", file=sys.stderr)
        return 2
    settings = replace(settings, reviewer_model=settings.reviewer_model or settings.model)
    path = RESULTS_DIR / arguments.name / "runs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest_sha = hashlib.sha256((settings.data_dir / "manifest.json").read_bytes()).hexdigest()
    rows = _completed(path)
    if any(row["data_sha256"] != manifest_sha for row in rows.values()):
        print("The market data changed since this run began; use a new --name.", file=sys.stderr)
        return 2
    spent = sum(row["cost"] for row in rows.values())
    reference = Reference(settings.data_dir)
    writer, reviewer_model = create_llm(settings), create_reviewer_llm(settings)
    service_errors = 0
    pacer = Pacer(60 / arguments.rpm)
    with workspace(settings) as active, path.open("a", encoding="utf-8") as output:
        retriever = SchemaRetriever.load(active.data_dir, active.index_dir)
        sandbox = create_sandbox(active)
        for repeat in range(1, arguments.repeats + 1):
            for question in _select(arguments.ids):
                for arm in ARMS:
                    key = (question.id, arm, repeat)
                    if key in rows and rows[key]["outcome"] != "service_error":
                        continue
                    if spent >= arguments.max_cost:
                        print(f"Stopped at the ${arguments.max_cost:.2f} limit.", file=sys.stderr)
                        return 3
                    for _ in range(3):
                        row = run_question(
                            question,
                            reference,
                            arm=arm,
                            writer=writer,
                            reviewer_model=reviewer_model,
                            retriever=retriever,
                            sandbox=sandbox,
                            max_attempts=settings.max_attempts,
                            pacer=pacer,
                        )
                        spent += row["cost"]
                        if not _rate_limited(row):
                            break
                        # Per-minute quotas reset within a minute; then go slower.
                        pacer.interval *= 1.5
                        print(f"Rate limited; now {60 / pacer.interval:.0f} calls per minute")
                        time.sleep(RATE_LIMIT_PAUSE_SECONDS)
                    row |= {
                        "repeat": repeat,
                        "model": settings.model,
                        "reviewer_model": settings.reviewer_model,
                        "data_sha256": manifest_sha,
                    }
                    output.write(json.dumps(row) + "\n")
                    output.flush()
                    print(
                        f"{repeat} {question.id} {arm}: {row['outcome']} (${spent:.4f})", flush=True
                    )
                    # Repeated outages would only burn quota; resume later instead.
                    failed = row["outcome"] == "service_error"
                    service_errors = service_errors + 1 if failed else 0
                    if service_errors >= 5:
                        print("Stopped after 5 service errors in a row.", file=sys.stderr)
                        return 4
    return 0


def show_report(name: str) -> int:
    """Write a Markdown summary next to the recorded runs."""
    path = RESULTS_DIR / name / "runs.jsonl"
    rows = list(_completed(path).values())
    if not rows:
        print(f"No recorded runs in {path}", file=sys.stderr)
        return 2
    text = summarize(rows)
    (path.parent / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse a command and run it against the project's configured data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "retrieval", "estimate", "live", "report"))
    parser.add_argument("--name", default="latest", help="results folder name")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ids", nargs="+", help="limit to these question ids")
    parser.add_argument("--max-cost", type=float, default=2.0, help="stop at this many USD")
    parser.add_argument("--rpm", type=float, default=15, help="most model calls per minute")
    parser.add_argument("--confirm-spend", action="store_true", help="allow Gemini calls")
    arguments = parser.parse_args(argv)
    if arguments.repeats < 1 or arguments.rpm <= 0 or Path(arguments.name).name != arguments.name:
        parser.error("--repeats and --rpm must be positive and --name must be a plain folder name")
    if arguments.command == "report":
        return show_report(arguments.name)
    settings = Settings.load()
    if arguments.command == "check":
        return check(settings)
    if arguments.command == "retrieval":
        return show_retrieval(settings)
    if arguments.command == "estimate":
        return show_estimate(settings, arguments.ids, arguments.repeats)
    return live(settings, arguments)


if __name__ == "__main__":
    raise SystemExit(main())
