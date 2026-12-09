"""Python REPL worker for Docker and explicitly selected local subprocess mode.

The parent process selects the execution boundary and supplies the input folder.
Local subprocess mode does not isolate filesystem or network permissions.
"""

from __future__ import annotations

import builtins
import io
import json
import math
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from langchain_experimental.tools import PythonREPLTool

# -I excludes the script directory. Add only this trusted installation directory,
# never the working directory or the uploaded-data snapshot, for the shared policy.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import code_policy  # noqa: E402

MAX_INPUT_BYTES = 400_000  # JSON escaping can expand the 64 KiB source limit.
MAX_OUTPUT_BYTES = 32_768
# NumPy/datetime C extensions import these helpers using the active frame's
# builtins when formatting arrays/dtypes or parsing dates. Generated source
# cannot import them: the AST still admits only the five public module names.
_C_EXTENSION_IMPORTS = frozenset(
    {"numpy._core._dtype", "numpy._core.arrayprint", "time", "_strptime"}
)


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


def _quant_import(
    name: str,
    globals: dict[str, Any] | None = None,
    locals: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    """Back up the AST import policy while supporting known C-extension helpers."""
    if level != 0 or name not in code_policy.ALLOWED_IMPORTS | _C_EXTENSION_IMPORTS:
        raise ImportError("Only approved quantitative libraries may be imported")
    return builtins.__import__(name, globals, locals, fromlist, level)


def execute_user_code(code: str, data_dir: Path) -> dict[str, Any]:
    """Capture Python errors before PythonREPLTool turns them into text."""
    output = LimitedTextBuffer()
    try:
        # Recheck in the child so direct worker calls cannot skip the parent gate.
        code_policy.validate_code(
            code, [path.name for path in data_dir.iterdir() if path.suffix == ".parquet"]
        )
        allowed_builtins = {name: getattr(builtins, name) for name in code_policy.SAFE_BUILTINS}
        allowed_builtins["__import__"] = _quant_import
        namespace = {
            "__builtins__": allowed_builtins,
            "pd": pd,
            "np": np,
            "json": SimpleNamespace(dumps=json.dumps),
            "math": math,
            "DATA_DIR": data_dir,
        }
        with redirect_stdout(output), redirect_stderr(output):
            compiled = compile(code, "<quant-rag-generated>", "exec")
            # This is the purpose of the isolated worker, after mandatory AST validation.
            exec(compiled, namespace, namespace)  # nosec B102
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
        directory = request.get("data_dir", "/data")
        if not isinstance(directory, str) or not Path(directory).is_absolute():
            raise ValueError("Worker data directory must be an absolute path")
        tool = PythonREPLTool()
        repl_globals: dict[str, Any] = {
            "_quant_execute": execute_user_code,
            "_quant_code": code,
            "_quant_data_dir": Path(directory),
        }
        repl_locals: dict[str, Any] = {}
        tool.python_repl.globals = repl_globals
        tool.python_repl.locals = repl_locals
        tool.invoke("_quant_result = _quant_execute(_quant_code, _quant_data_dir)")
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
