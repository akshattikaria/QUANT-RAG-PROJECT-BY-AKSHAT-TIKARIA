"""Run the project's own agent inside a web browser, for the public demo.

Pyodide loads this file next to unmodified copies of agent.py, reviewer.py, retriever.py,
code_policy.py, sandbox.py and sandbox_worker.py. Three things differ from the server:

- The few LangChain and FAISS names those files import are replaced by small stand-ins,
  because the real packages do not run in a browser. Search ranks the same vectors by the
  same exact inner product.
- Calling Gemini needs the visitor's key, which this worker never receives. ``step`` stops
  and returns the messages to send; the page makes the call and runs ``step`` again with the
  reply added to its log. The agent has no randomness, so replaying the log is exact.
- Programs run in this worker, inside the visitor's own browser. The page stops the whole
  worker when a program takes too long.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

import numpy as np

MAX_ATTEMPTS = 3


@dataclass
class _Message:
    content: str


class _System(_Message):
    role = "system"


class _Human(_Message):
    role = "user"


class _AI(_Message):
    role = "model"


@dataclass
class _Document:
    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str | None = None


def install_stand_ins() -> None:
    """Provide only the names that the project's modules import from missing packages."""
    provided: dict[str, dict[str, Any]] = {
        "faiss": {},
        "langchain_core": {},
        "langchain_core.messages": {
            "BaseMessage": _Message,
            "SystemMessage": _System,
            "HumanMessage": _Human,
            "AIMessage": _AI,
        },
        "langchain_core.documents": {"Document": _Document},
        "langchain_core.embeddings": {"Embeddings": object},
        "langchain_community": {},
        "langchain_community.docstore": {},
        "langchain_community.docstore.in_memory": {"InMemoryDocstore": None},
        "langchain_community.vectorstores": {"FAISS": None},
        "langchain_community.vectorstores.utils": {"DistanceStrategy": None},
        "langchain_experimental": {},
        "langchain_experimental.tools": {"PythonREPLTool": None},
    }
    for name, attributes in provided.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        sys.modules[name] = module


def install_time_zones(target: Path = Path("/usr/share/zoneinfo")) -> None:
    """Put the time zone list where PyArrow looks; without it, formatting a date can fail."""
    if not target.exists():
        import tzdata

        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(Path(tzdata.__file__).parent / "zoneinfo")


class _Waiting(BaseException):
    """Leave the agent when the page has to do something; not an agent failure."""

    def __init__(self, request: dict[str, Any]) -> None:
        super().__init__(request["status"])
        self.request = request


class _ReplayedModel:
    """Return replies the page already collected, then ask for the next one."""

    def __init__(self, replies: Sequence[str]) -> None:
        self._replies = iter(replies)

    def invoke(self, messages: Sequence[Any]) -> str:
        reply = next(self._replies, None)
        if reply is None:
            raise _Waiting(
                {
                    "status": "ask_model",
                    "messages": [{"role": item.role, "text": item.content} for item in messages],
                }
            )
        return reply


class BrowserAgent:
    """Keep the verified datasets loaded between questions."""

    def __init__(self, data_dir: Path) -> None:
        """Verify every dataset against its manifest, as the server does."""
        import retriever

        documents, manifest_sha, companies = retriever._manifest_documents(data_dir)
        embeddings = retriever.SchemaEmbeddings()
        vectors = np.asarray(
            embeddings.embed_documents([item.page_content for item in documents]), dtype=np.float32
        )

        class ExactSearch:
            """Rank by inner product, which is what the server's FAISS index computes."""

            def similarity_search(self, query: str, k: int) -> list[Any]:
                scores = vectors @ np.asarray(embeddings.embed_query(query), dtype=np.float32)
                return [documents[index] for index in np.argsort(-scores, kind="stable")[:k]]

        store: Any = ExactSearch()
        self._retriever = retriever.SchemaRetriever(
            store, documents, data_dir, manifest_sha, companies
        )
        self._data_dir = data_dir

    def execute(
        self, code: str, allowed_files: Sequence[str], checksums: Mapping[str, str]
    ) -> dict[str, Any]:
        """Run one program that passed the policy check, on checksum-verified copies."""
        import sandbox
        import sandbox_worker

        with TemporaryDirectory(prefix="quant-rag-") as temporary:
            snapshot = Path(temporary) / "data"
            sandbox._ExecutionBase(self._data_dir)._snapshot_data(
                snapshot, allowed_files, checksums
            )
            return sandbox_worker.execute_user_code(code, snapshot)

    def step(
        self, question: str, replies: Sequence[str], executions: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        """Continue one question until the page is needed or the agent has finished."""
        import agent
        import sandbox

        finished = iter(executions)

        class ReplayedSandbox:
            def execute(
                self,
                code: str,
                allowed_files: Sequence[str],
                expected_sha256: Mapping[str, str] | None = None,
            ) -> sandbox.ExecutionResult:
                if (rejected := sandbox._ExecutionBase._preflight(code, allowed_files)) is not None:
                    return rejected
                outcome = next(finished, None)
                if outcome is None:
                    raise _Waiting(
                        {
                            "status": "run_program",
                            "code": code,
                            "files": list(allowed_files),
                            "checksums": dict(expected_sha256 or {}),
                        }
                    )
                return sandbox.ExecutionResult(**outcome)

        try:
            result = agent.QuantAgent(
                _ReplayedModel(replies), self._retriever, ReplayedSandbox(), MAX_ATTEMPTS
            ).answer(question)
        except _Waiting as waiting:
            return waiting.request
        except agent.AnalysisDeclined as declined:
            return {"status": "declined", "reason": declined.reason}
        except agent.AgentError:
            return {"status": "failed"}
        return {"status": "answered", "result": asdict(result)}


def handle(browser_agent: BrowserAgent, request: str) -> str:
    """Exchange JSON text with the page, so no live objects cross the boundary."""
    message = json.loads(request)
    if message["kind"] == "step":
        answer = browser_agent.step(message["question"], message["replies"], message["executions"])
    else:
        answer = browser_agent.execute(message["code"], message["files"], message["checksums"])
    return json.dumps(answer, allow_nan=False)
