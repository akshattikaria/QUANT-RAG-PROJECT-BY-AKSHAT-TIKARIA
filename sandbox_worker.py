"""Container-only worker wrapping LangChain's Python REPL with a JSON protocol.

Never import this module as a host-side execution fallback. Generated Python is
untrusted; Docker isolation and host-enforced resource limits are mandatory.
"""

from __future__ import annotations

import io
import json
import math
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from langchain_experimental.tools import PythonREPLTool

MAX_INPUT_BYTES = 400_000  # JSON escaping can expand the 64 KiB source limit.
MAX_OUTPUT_BYTES = 32_768


class OutputLimitError(RuntimeError):
    """Raised as soon as user-visible output exceeds the worker budget."""


class LimitedTextBuffer(io.StringIO):
    """A bounded stdout/stderr buffer that prevents ordinary output exhaustion."""

    def __init__(self) -> None:
        """Initialize the byte counter independently from the text cursor."""
        super().__init__()
        self.byte_count = 0

    def write(self, text: str) -> int:
        """Store text up to the byte budget, then fail the execution."""
        self.byte_count += len(text.encode("utf-8", errors="replace"))
        if self.byte_count > MAX_OUTPUT_BYTES:
            raise OutputLimitError("Python output exceeded 32 KiB")
        return super().write(text)


def execute_user_code(code: str) -> dict[str, Any]:
    """Capture Python errors before PythonREPLTool turns them into text."""
    output = LimitedTextBuffer()
    namespace = {"pd": pd, "np": np, "Path": Path, "json": json, "math": math}
    try:
        with redirect_stdout(output), redirect_stderr(output):
            compiled = compile(code, "<quant-rag-generated>", "exec")
            exec(compiled, namespace, namespace)  # noqa: S102 -- isolated container only
        return {"success": True, "output": output.getvalue(), "error": None}
    except BaseException as error:  # noqa: BLE001 -- isolate user SystemExit too
        # SystemExit must also become a failed attempt; fatal process termination
        # and resource kills are handled by the host runner.
        return {
            "success": False,
            "output": output.getvalue(),
            "error": f"{type(error).__name__}: {str(error)[:3000]}",
        }


def main() -> int:
    """Read one code request, invoke the REPL, and emit one result envelope."""
    try:
        raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
        if len(raw) > MAX_INPUT_BYTES:
            raise ValueError("Worker input exceeds its size limit")
        request = json.loads(raw)
        code = request["code"]
        if not isinstance(code, str) or len(code.encode("utf-8")) > 65_536:
            raise ValueError("Worker code must be at most 65536 UTF-8 bytes")
        tool = PythonREPLTool()
        repl_globals: dict[str, Any] = {"_quant_execute": execute_user_code, "_quant_code": code}
        repl_locals: dict[str, Any] = {}
        tool.python_repl.globals = repl_globals
        tool.python_repl.locals = repl_locals
        tool.invoke("_quant_result = _quant_execute(_quant_code)")
        # PythonREPL uses separate globals/locals; assignment lands in locals.
        result = repl_locals.get("_quant_result")
        if result is None:
            result = repl_globals.get("_quant_result")
        if not isinstance(result, dict):
            raise TypeError("Python REPL did not return a structured result")
    except BaseException as error:  # noqa: BLE001 -- isolate user SystemExit too
        result = {
            "success": False,
            "output": "",
            "error": f"{type(error).__name__}: {str(error)[:3000]}",
        }
    sys.stdout.write(json.dumps(result, ensure_ascii=True, allow_nan=False))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
