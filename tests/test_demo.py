"""The public demo runs the real agent files, on data that matches its source files."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from code_policy import validate_code
from retriever import _manifest_documents
from uploads import _csv_frame, type_table

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
EXAMPLES = json.loads((DEMO / "examples.json").read_text(encoding="utf-8"))["examples"]
MANIFEST = json.loads((DEMO / "datasets" / "manifest.json").read_text(encoding="utf-8"))
RATES = next(
    entry["file"] for entry in MANIFEST["datasets"] if entry["display_name"].startswith("exchange")
)

# A separate process, because the stand-ins replace LangChain for the whole interpreter.
DRIVER = """
import json, sys
sys.path[:0] = sys.argv[1:3]
import browser_agent
browser_agent.install_stand_ins()
from pathlib import Path
agent = browser_agent.BrowserAgent(Path(sys.argv[2]) / "datasets")
print(json.dumps([
    json.loads(browser_agent.handle(agent, json.dumps(request)))
    for request in json.load(sys.stdin)
]))
"""


def run_browser_agent(requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Send requests through the same JSON entry point that the web page uses."""
    completed = subprocess.run(
        [sys.executable, "-c", DRIVER, str(ROOT), str(DEMO)],
        input=json.dumps(requests),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    result: list[dict[str, Any]] = json.loads(completed.stdout)
    return result


def step(question: str, replies: list[str], executions: list[dict[str, Any]]) -> dict[str, Any]:
    return {"kind": "step", "question": question, "replies": replies, "executions": executions}


@pytest.mark.parametrize("entry", MANIFEST["datasets"], ids=lambda entry: entry["display_name"])
def test_published_data_matches_its_source_file(entry: dict[str, Any]) -> None:
    raw, _, semicolons = _csv_frame((DEMO / "data" / entry["display_name"]).read_bytes())
    expected = type_table(raw, semicolons=semicolons).frame
    actual = pd.read_parquet(DEMO / "datasets" / entry["file"])
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def test_demo_publishes_no_yahoo_data_and_no_local_paths() -> None:
    _manifest_documents(DEMO / "datasets")
    assert {entry["kind"] for entry in MANIFEST["datasets"]} == {"custom"}
    published = [path for path in DEMO.rglob("*") if path.suffix in {".json", ".js", ".csv", ".py"}]
    for path in published:
        assert not re.search(r"/Users/|AIza[\w-]{20}", path.read_text(encoding="utf-8")), path


def test_every_saved_example_still_gives_its_saved_answer() -> None:
    first = run_browser_agent([step(item["question"], [item["code"]], []) for item in EXAMPLES])
    assert [answer["status"] for answer in first] == ["run_program"] * len(EXAMPLES)
    executions = run_browser_agent([answer | {"kind": "run"} for answer in first])
    final = run_browser_agent(
        [
            step(item["question"], [item["code"]], [execution])
            for item, execution in zip(EXAMPLES, executions, strict=True)
        ]
    )
    for item, answer in zip(EXAMPLES, final, strict=True):
        if "declined" in item:
            assert answer == {"status": "declined", "reason": item["declined"]}
        else:
            assert answer["result"]["value"] == pytest.approx(item["result"]["value"], rel=1e-9)
            assert answer["result"]["answer"] == item["result"]["answer"]
        validate_code(item["code"], [entry["file"] for entry in MANIFEST["datasets"]])


def test_a_blocked_program_never_reaches_execution_and_errors_are_repaired() -> None:
    question = "What was the average euro price in US dollars?"
    blocked = "import os\nprint(os.environ)"
    broken = f'print(pd.read_parquet(DATA_DIR / "{RATES}", engine="pyarrow")["Nope"])'
    asked, after_block, to_run = run_browser_agent(
        [
            step(question, [], []),
            step(question, [blocked], []),
            step(question, [blocked, broken], []),
        ]
    )
    assert asked["status"] == after_block["status"] == "ask_model"
    assert [message["role"] for message in asked["messages"]] == ["system", "user"]
    assert "StaticAnalysisError" in after_block["messages"][-1]["text"]
    assert to_run["code"] == broken
    [execution] = run_browser_agent([to_run | {"kind": "run"}])
    assert execution["success"] is False
    [repair, spent] = run_browser_agent(
        [
            step(question, [blocked, broken], [execution]),
            step(question, [blocked, broken, blocked], [execution]),
        ]
    )
    assert "KeyError" in repair["messages"][-1]["text"]
    assert spent == {"status": "failed"}


def test_model_messages_match_the_server() -> None:
    """The browser must send Gemini exactly what the measured server version sends."""
    from agent import QuantAgent
    from retriever import SchemaRetriever

    class Stop(Exception):
        pass

    class Recorder:
        def invoke(self, messages: Any) -> Any:
            self.sent = [str(message.content) for message in messages]
            raise Stop

    recorder = Recorder()
    question = EXAMPLES[0]["question"]
    with pytest.MonkeyPatch.context() as patch, pytest.raises(RuntimeError):
        patch.setattr("retriever._atomic_write", lambda path, content: None)
        store = SchemaRetriever.build(DEMO / "datasets", DEMO)
        QuantAgent(recorder, store, sandbox=None).answer(question)  # type: ignore[arg-type]
    [browser] = run_browser_agent([step(question, [], [])])
    assert [message["text"] for message in browser["messages"]] == recorder.sent
