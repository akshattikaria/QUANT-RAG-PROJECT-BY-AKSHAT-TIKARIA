"""Prepare the public demo's data and record its example answers.

    uv run python -m demo.prepare data       # read the CSV files through the real upload code
    uv run python -m demo.prepare examples   # answer the examples once; uses about 8 Gemini calls

Both write files that are committed, so publishing the demo needs neither Python nor a key.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from agent import AnalysisDeclined, QuantAgent
from config import Settings, create_llm
from main import create_sandbox
from retriever import SchemaRetriever
from sandbox import ExecutionBackend, ExecutionResult
from uploads import UploadStore

DEMO = Path(__file__).resolve().parent
SOURCES = ("exchange-rates.csv", "coffee-shop-sales.csv")
EXAMPLES = {
    "Most profitable product": "Which product made the most profit, and how much was it?",
    "Effect of a price rise": "How much did cappuccino profit change from September to "
    "October 2026?",
    "Biggest one-day fall": "On which day did the euro fall the most against the Indian rupee, "
    "and by what percentage?",
    "Dollar volatility": "What is the annualized volatility of the US dollar rate against the "
    "euro, using daily returns and 252 trading days?",
    "Something it can't answer": "How much rent does the coffee shop pay each month?",
}


class RememberingSandbox:
    """Keep the last program, because a declined question returns only its reason."""

    def __init__(self, backend: ExecutionBackend) -> None:
        self.backend = backend
        self.last_program = ""

    def execute(
        self,
        code: str,
        allowed_files: Sequence[str],
        expected_sha256: Mapping[str, str] | None = None,
    ) -> ExecutionResult:
        """Run the program through the configured sandbox."""
        self.last_program = code
        return self.backend.execute(code, allowed_files, expected_sha256)


def prepare_data() -> None:
    """Convert both CSV files exactly as an upload would be, then keep the published copy."""
    with TemporaryDirectory() as temporary:
        root = Path(temporary).resolve()
        settings = replace(
            Settings.load(), data_dir=root / "none", index_dir=root / "none", workspace_dir=None
        )
        store = UploadStore(settings, root / "workspace")
        for name in SOURCES:
            upload = store.add_upload(name, (DEMO / "data" / name).read_bytes())
            print(json.dumps(upload["columns"], indent=1), upload["warnings"])
        published = store.snapshot_settings()
        shutil.rmtree(DEMO / "datasets", ignore_errors=True)
        shutil.copytree(published.data_dir, DEMO / "datasets")


def record_examples() -> None:
    """Save each example's real program and answer; never write one by hand."""
    settings = replace(Settings.load(), data_dir=DEMO / "datasets")
    with TemporaryDirectory() as temporary:
        retriever = SchemaRetriever.build(settings.data_dir, Path(temporary))
        sandbox = RememberingSandbox(create_sandbox(settings))
        agent = QuantAgent(create_llm(settings), retriever, sandbox, settings.max_attempts)
        examples: list[dict[str, Any]] = []
        for label, question in EXAMPLES.items():
            example: dict[str, Any] = {"label": label, "question": question}
            try:
                result = asdict(agent.answer(question))
                example |= {"code": result["code"], "result": result}
            except AnalysisDeclined as declined:
                example |= {"code": sandbox.last_program, "declined": declined.reason}
            examples.append(example)
            print(label, "->", example.get("declined") or example["result"]["answer"])
    recorded = {
        "model": settings.model,
        "recorded_on": datetime.now(UTC).date().isoformat(),
        "examples": examples,
    }
    (DEMO / "examples.json").write_text(json.dumps(recorded, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    commands = {"data": prepare_data, "examples": record_examples}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    commands[sys.argv[1]]()
