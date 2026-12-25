"""Real local Python worker contracts using synthetic typed Parquet fixtures."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

import sandbox
from sandbox import SubprocessSandbox


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """Create typed synthetic rows in a path containing spaces."""
    directory = tmp_path / "test data with spaces"
    directory.mkdir()
    pd.DataFrame(
        {
            "Date": pd.to_datetime(["2000-01-01", "2000-01-02"]),
            "Close": pd.Series([1.0, 3.0], dtype="float64"),
            "Volume": pd.Series([10, 20], dtype="int64"),
        }
    ).to_parquet(directory / "fixture.parquet", index=False)
    return directory


@pytest.fixture(autouse=True)
def no_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    """A subprocess test fails if backend code even inspects Docker availability."""
    monkeypatch.setattr(sandbox.shutil, "which", lambda _: pytest.fail("Docker lookup forbidden"))
    monkeypatch.setattr(
        sandbox.DockerSandbox,
        "_command",
        lambda *args: pytest.fail("Docker commands forbidden"),
    )
    monkeypatch.setattr(
        sandbox.DockerSandbox,
        "_remove_container",
        lambda *args: pytest.fail("Docker cleanup forbidden"),
    )


def execute(source: Path, code: str, timeout: int = 30) -> sandbox.ExecutionResult:
    """Invoke the real child process against a checksum-pinned test snapshot."""
    filename = "fixture.parquet"
    checksum = hashlib.sha256((source / filename).read_bytes()).hexdigest()
    return SubprocessSandbox(source, timeout_seconds=timeout).execute(
        code, [filename], {filename: checksum}
    )


def trusted_transport_probe(source: Path, code: str) -> sandbox.ExecutionResult:
    """Exercise process transport with fixed test-owned code, outside generated-code execution.

    Raw descriptors and process spawning are deliberately prohibited to generated
    scripts. These trusted probes independently test the transport's containment
    and cleanup mechanisms without weakening or monkeypatching the AST policy.
    """
    runner = SubprocessSandbox(source)
    return runner._run_process(
        [sys.executable, "-I", "-c", code],
        b"",
        cwd=source,
        env=runner._environment(source),
        manage_process_group=True,
    )


def test_real_parquet_computation_and_snapshot_cleanup(
    source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same DATA_DIR contract works with strict types and private local paths."""
    directories: list[Path] = []
    original = SubprocessSandbox._snapshot_data

    def snapshot(self: SubprocessSandbox, destination: Path, *args: object) -> None:
        directories.append(destination)
        original(self, destination, *args)

    monkeypatch.setattr(SubprocessSandbox, "_snapshot_data", snapshot)
    result = execute(
        source,
        "df = pd.read_parquet(DATA_DIR / 'fixture.parquet')\n"
        "assert str(df['Date'].dtype) == 'datetime64[ns]'\n"
        "assert str(df['Volume'].dtype) == 'int64'\n"
        "print(json.dumps({'value': float(df['Close'].mean())}))",
    )
    assert result.success, result.error
    payload = json.loads(result.output)
    assert payload["value"] == 2.0
    assert directories and all(not directory.exists() for directory in directories)
    assert pd.read_parquet(source / "fixture.parquet")["Close"].tolist() == [1.0, 3.0]


@pytest.mark.parametrize(
    ("code", "error"),
    [
        ("if invalid syntax", "SyntaxError"),
        ("pd.read_parquet(DATA_DIR / 'fixture.parquet')['missing']", "KeyError"),
        ("raise SystemExit(2)", "SystemExit"),
    ],
)
def test_python_errors_are_structured(source: Path, code: str, error: str) -> None:
    """Python exceptions arrive through the same agent-repair envelope as Docker."""
    result = execute(source, code)
    assert not result.success
    assert error in (result.error or "")


def test_quantitative_libraries_and_c_extension_helpers(source: Path) -> None:
    """Safe date and array operations retain their internal import dependencies."""
    result = execute(
        source,
        "import math\n"
        "import statistics\n"
        "from datetime import datetime\n"
        "df = pd.read_parquet(DATA_DIR / 'fixture.parquet')\n"
        "assert str(np.dtype('int64')) == 'int64'\n"
        "assert str(np.array([1, 2])) == '[1 2]'\n"
        "stamp = datetime.strptime('2024-01-02', '%Y-%m-%d')\n"
        "assert stamp.strftime('%Y-%m-%d') == '2024-01-02'\n"
        "assert pd.Timestamp('2024-01-02').strftime('%Y') == '2024'\n"
        "assert statistics.mean(df['Close']) == 2.0\n"
        "assert math.sqrt(4) == 2.0\n"
        "print(json.dumps({'value': float(df['Close'].rolling(2).mean().iloc[-1])}))",
    )
    assert result.success, result.error
    assert json.loads(result.output)["value"] == 2.0


def test_each_attempt_has_fresh_state(source: Path) -> None:
    """A previous REPL namespace cannot affect a later execution attempt."""
    first = execute(source, "private_state = 42\nprint('set')")
    assert first.success, first.error
    second = execute(source, "print(private_state)")
    assert not second.success
    assert "NameError" in (second.error or "")


def test_parent_credentials_are_not_inherited(
    source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child environment omits arbitrary secrets, proxies and tracing variables."""
    for name in ("GOOGLE_API_KEY", "HTTP_PROXY", "LANGSMITH_API_KEY", "APP_PRIVATE_SECRET"):
        monkeypatch.setenv(name, "synthetic-parent-secret")
    result = trusted_transport_probe(
        source,
        "import json, os\n"
        "assert all(name not in os.environ for name in "
        "('GOOGLE_API_KEY','HTTP_PROXY','LANGSMITH_API_KEY','APP_PRIVATE_SECRET'))\n"
        "assert os.environ['OPENBLAS_NUM_THREADS'] == '1'\n"
        "assert os.environ['ARROW_IO_THREADS'] == '1'\n"
        "print(json.dumps({'success': True, 'output': 'clean', 'error': None}))",
    )
    assert result.success, result.error
    assert result.output.strip() == "clean"


def test_changed_input_never_starts_a_child(source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Source provenance is checked before launching local executable code."""
    monkeypatch.setattr(
        sandbox.subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected child")
    )
    result = SubprocessSandbox(source).execute(
        "print('never')", ["fixture.parquet"], {"fixture.parquet": "0" * 64}
    )
    assert not result.success
    assert "DataIntegrityError" in (result.error or "")


def test_worker_rechecks_policy_before_compilation(source: Path) -> None:
    """A direct worker request cannot bypass the parent's static-analysis gate."""
    from sandbox_worker import execute_user_code

    marker = source / "forbidden-worker-write.txt"
    result = execute_user_code(f"open({str(marker)!r}, 'w').write('blocked')", source)
    assert result["success"] is False
    assert "StaticAnalysisError" in result["error"]
    assert not marker.exists()


def test_oversized_source_never_starts_a_child(
    source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Input bounds also apply when Docker is disabled."""
    monkeypatch.setattr(
        sandbox.subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected child")
    )
    result = SubprocessSandbox(source).execute("x" * 65_537, ["fixture.parquet"])
    assert not result.success
    assert "InputError" in (result.error or "")


def test_worker_output_limit(source: Path) -> None:
    """Large ordinary Python output is bounded within the worker."""
    result = execute(source, "print('x' * 40000)")
    assert not result.success
    assert "OutputLimitError" in (result.error or "")


def test_raw_output_limit(source: Path) -> None:
    """Direct file-descriptor output cannot bypass the parent's output limit."""
    result = trusted_transport_probe(source, "import os\nwhile True: os.write(1, b'x' * 4096)")
    assert not result.success
    assert "OutputLimitError" in (result.error or "")


def test_invalid_worker_protocol_is_reported(source: Path) -> None:
    """A child that bypasses the worker envelope is an execution failure."""
    result = trusted_transport_probe(source, "import os\nos.write(1, b'not-json')\nos._exit(0)")
    assert not result.success
    assert "SandboxProtocolError" in (result.error or "")


def test_timeout_removes_snapshot(source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An infinite program is killed before the temporary input folder is removed."""
    directories: list[Path] = []
    original = SubprocessSandbox._snapshot_data

    def snapshot(self: SubprocessSandbox, destination: Path, *args: object) -> None:
        directories.append(destination)
        original(self, destination, *args)

    monkeypatch.setattr(SubprocessSandbox, "_snapshot_data", snapshot)
    result = execute(source, "while True: pass", timeout=3)
    assert not result.success
    assert "TimeoutError" in (result.error or "")
    assert directories and all(not directory.exists() for directory in directories)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group cleanup")
def test_completed_worker_group_is_not_signalled_twice(
    source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A macOS zombie-only group can reject a second successful cleanup signal."""
    original = os.killpg
    signalled: list[int] = []

    def kill_group(pid: int, sig: int) -> None:
        if pid in signalled:
            raise PermissionError("process group already terminated")
        signalled.append(pid)
        original(pid, sig)

    monkeypatch.setattr(sandbox.os, "killpg", kill_group)
    result = execute(source, "print('done')")
    assert result.success, result.error
    assert result.output.strip() == "done"
    assert len(signalled) == 1


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group cleanup")
def test_descendants_are_killed_after_worker_exit(source: Path) -> None:
    """A background child remaining in the worker group cannot outlive execution."""
    result = trusted_transport_probe(
        source,
        "import json, os, subprocess, sys\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        "print(json.dumps({'success': True, 'output': json.dumps({'pid': child.pid}), "
        "'error': None}))",
    )
    assert result.success, result.error
    pid = json.loads(result.output)["pid"]
    # On Linux an adopted zombie may await the container's PID 1 reaper, but it
    # has already terminated; other POSIX hosts normally report ProcessLookup.
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        status = Path(f"/proc/{pid}/stat")
        if status.exists():
            try:
                if status.read_text().split()[2] == "Z":
                    return
            except FileNotFoundError:
                return  # The host's process reaper won the race.
        time.sleep(0.02)
    pytest.fail("worker descendant remained alive after cleanup")


def test_weekday_month_name_and_text_match_run_in_the_worker(tmp_path: Path) -> None:
    from sandbox_worker import execute_user_code

    code = (
        "days = pd.Series(pd.to_datetime(['2026-08-29', '2026-08-30']))\n"
        "text = pd.Series(['Cold brew', 'Espresso'])\n"
        "print(json.dumps([days.dt.day_name().tolist(), days.dt.month_name().tolist(),\n"
        "    days.dt.weekday.tolist(), days.iloc[0].weekday(), days.iloc[0].day_name(),\n"
        "    int(text.str.contains('cold', case=False).sum())]))\n"
    )
    result = execute_user_code(code, tmp_path)
    assert result["success"], result["error"]
    assert json.loads(result["output"]) == [
        ["Saturday", "Sunday"],
        ["August", "August"],
        [5, 6],
        5,
        "Saturday",
        1,
    ]
