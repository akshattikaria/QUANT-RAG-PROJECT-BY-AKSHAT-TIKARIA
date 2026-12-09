"""Isolation contracts and optional real-container tests, with synthetic Parquet fixtures."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from itertools import pairwise
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest

import sandbox
from sandbox import DockerSandbox, ExecutionResult, SubprocessSandbox


@pytest.fixture
def parquet_directory(tmp_path: Path) -> Path:
    """Create a tiny explicitly synthetic fixture for boundary tests only."""
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame(
        {
            "Date": pd.to_datetime(["2000-01-01"]),
            "Close": pd.Series([1.0], dtype="float64"),
            "Volume": pd.Series([10], dtype="int64"),
        }
    ).to_parquet(data / "fixture_prices.parquet", engine="pyarrow", index=False)
    (data / ".env").write_text("GOOGLE_API_KEY=fixture-only-never-mount\n", encoding="utf-8")
    return data


def test_isolation_flags_and_proxy_clearing(parquet_directory: Path, tmp_path: Path) -> None:
    """The actual invocation includes every required container boundary."""
    runner = DockerSandbox(parquet_directory)
    command = runner._command(tmp_path / "snapshot", "quant-rag-test")
    pairs = list(pairwise(command))
    for expected in [
        ("--network", "none"),
        ("--user", "65532:65532"),
        ("--cap-drop", "ALL"),
        ("--security-opt", "no-new-privileges:true"),
        ("--memory", "512m"),
        ("--memory-swap", "512m"),
        ("--pids-limit", "64"),
        ("--cpus", "1"),
        ("--pull", "never"),
    ]:
        assert expected in pairs
    assert "--read-only" in command
    assert any("target=/data,readonly" in item for item in command)
    for name in (*sandbox.PROXY_NAMES, "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        assert ("--env", f"{name}=") in pairs
    assert ("--env", "ARROW_IO_THREADS=1") in pairs
    assert command[-1] == "quant-rag-sandbox:local"


def test_only_allowlisted_snapshots_are_mounted(parquet_directory: Path, tmp_path: Path) -> None:
    """Neither neighboring credentials nor unused Parquet files enter the container."""
    pd.DataFrame({"value": [99]}).to_parquet(
        parquet_directory / "unused.parquet", engine="pyarrow", index=False
    )
    destination = tmp_path / "snapshot"
    DockerSandbox(parquet_directory)._snapshot_data(destination, ["fixture_prices.parquet"])
    assert [path.name for path in destination.iterdir()] == ["fixture_prices.parquet"]
    assert (destination / "fixture_prices.parquet").stat().st_mode & 0o222 == 0


@pytest.mark.parametrize(
    "filename", ["../secret.parquet", "/tmp/secret.parquet", ".env", "a\\b.parquet"]
)
def test_input_path_escape_is_rejected(
    parquet_directory: Path, tmp_path: Path, filename: str
) -> None:
    """Allowlist values cannot become host filesystem paths."""
    with pytest.raises(ValueError):
        DockerSandbox(parquet_directory)._snapshot_data(tmp_path / "snapshot", [filename])


def test_symlink_input_is_rejected(parquet_directory: Path, tmp_path: Path) -> None:
    """A Parquet-shaped symlink cannot expose a file outside the data directory."""
    outside = tmp_path / "private.parquet"
    pd.DataFrame({"secret": ["fixture-only"]}).to_parquet(outside, engine="pyarrow", index=False)
    (parquet_directory / "linked.parquet").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        DockerSandbox(parquet_directory)._snapshot_data(tmp_path / "snapshot", ["linked.parquet"])


def test_missing_docker_fails_closed(
    parquet_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No subprocess or host Python fallback is attempted without Docker."""
    monkeypatch.setattr(sandbox.shutil, "which", lambda _: None)
    result = DockerSandbox(parquet_directory).execute("print(1)", ["fixture_prices.parquet"])
    assert not result.success
    assert result.error is not None and "Docker" in result.error


def test_oversized_code_fails_before_launch(
    parquet_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Large model outputs cannot launch a process or consume unbounded input."""
    monkeypatch.setattr(sandbox.shutil, "which", lambda _: pytest.fail("should not inspect Docker"))
    result = DockerSandbox(parquet_directory).execute("x" * 65_537, ["fixture_prices.parquet"])
    assert not result.success
    assert result.error is not None and "InputError" in result.error


def test_cleanup_after_failed_attempt(
    parquet_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The generated container name is removed even on a structured failure."""
    removed: list[str] = []
    monkeypatch.setattr(sandbox.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(
        DockerSandbox,
        "_run_container",
        lambda *args: ExecutionResult(False, "", "timeout"),
    )
    monkeypatch.setattr(DockerSandbox, "_remove_container", staticmethod(removed.append))
    result = DockerSandbox(parquet_directory).execute("print(1)", ["fixture_prices.parquet"])
    assert not result.success
    assert len(removed) == 1 and removed[0].startswith("quant-rag-")


@pytest.mark.parametrize("backend", [DockerSandbox, SubprocessSandbox])
@pytest.mark.parametrize(
    "code",
    [
        "import os as pd\npd.system('false')",
        "from subprocess import run as mean\nmean(['false'])",
        "import pandas as prices\nprices.read_pickle('untrusted.pkl')",
        "df = pd.read_parquet(DATA_DIR / 'fixture_prices.parquet')\n"
        "writer = df.to_pickle\nwriter('forbidden.pkl')",
        "pd.DataFrame({'value': [1]}).to_csv('forbidden.csv')",
        "np.save('forbidden.npy', np.array([1]))",
        "getattr(pd, '_' + '_dict__')",
        "pd.DataFrame({'x': [1]}).agg('to_pickle', 'forbidden.pkl')",
        "callback = eval\ncallback('1 + 1')",
        "pd.read_parquet(DATA_DIR / '../private.parquet')",
        "pd.read_parquet('https://example.invalid/data.parquet')",
        "if invalid syntax",
        "print('\ud800')",
    ],
)
def test_static_rejections_never_touch_execution_infrastructure(
    parquet_directory: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: type[DockerSandbox] | type[SubprocessSandbox],
    code: str,
) -> None:
    """Both public execution modes enforce the policy before data copies or child launch."""
    monkeypatch.chdir(tmp_path)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("AST rejection must happen before infrastructure or filesystem access")

    monkeypatch.setattr(sandbox.shutil, "which", forbidden)
    monkeypatch.setattr(sandbox.subprocess, "Popen", forbidden)
    monkeypatch.setattr(backend, "_snapshot_data", forbidden)
    result = backend(parquet_directory).execute(code, ["fixture_prices.parquet"])
    assert not result.success
    assert result.output == ""
    assert "StaticAnalysisError" in (result.error or "")
    assert not list(tmp_path.glob("forbidden.*"))


@pytest.mark.parametrize("image", ["--privileged", "image;touch x", "", "bad image"])
def test_invalid_image_reference_is_rejected(parquet_directory: Path, image: str) -> None:
    """Image names cannot be interpreted as Docker options or shell commands."""
    with pytest.raises(ValueError, match="image"):
        DockerSandbox(parquet_directory, image=image)


def test_snapshot_rejects_same_length_mutation(parquet_directory: Path, tmp_path: Path) -> None:
    """The mounted bytes must match the schema retrieval's exact data hash."""
    source = parquet_directory / "fixture_prices.parquet"
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    original_size = source.stat().st_size
    changed = bytearray(source.read_bytes())
    changed[4] ^= 1  # A same-size mutation must fail the hash gate before decoding.
    source.write_bytes(changed)
    assert source.stat().st_size == original_size
    with pytest.raises(ValueError, match="DataIntegrityError"):
        DockerSandbox(parquet_directory)._snapshot_data(
            tmp_path / "snapshot", [source.name], {source.name: expected}
        )


def test_snapshot_rejects_missing_expected_hash(parquet_directory: Path, tmp_path: Path) -> None:
    """Supplying a hash map requires a checksum for every exposed file."""
    with pytest.raises(ValueError, match="expected SHA256"):
        DockerSandbox(parquet_directory)._snapshot_data(
            tmp_path / "snapshot", ["fixture_prices.parquet"], {}
        )


DOCKER_ENABLED = os.environ.get("QUANT_RAG_RUN_DOCKER_TESTS") == "1"
docker_test = pytest.mark.skipif(
    not DOCKER_ENABLED,
    reason="set QUANT_RAG_RUN_DOCKER_TESTS=1 after building the sandbox image",
)


@pytest.mark.docker
@docker_test
def test_real_repl_and_keyerror(parquet_directory: Path) -> None:
    """Real LangChain REPL calculations and errors survive the worker protocol."""
    runner = DockerSandbox(parquet_directory)
    success = runner.execute(
        "df = pd.read_parquet(DATA_DIR / 'fixture_prices.parquet')\n"
        "assert str(df['Date'].dtype) == 'datetime64[ns]'\n"
        "assert str(df['Close'].dtype) == 'float64'\n"
        "assert str(df['Volume'].dtype) == 'int64'\n"
        "print(json.dumps({'value': float(df['Close'].mean())}))",
        ["fixture_prices.parquet"],
    )
    assert success.success, success.error
    assert json.loads(success.output)["value"] == 1.0
    failure = runner.execute(
        "pd.read_parquet(DATA_DIR / 'fixture_prices.parquet')['missing']",
        ["fixture_prices.parquet"],
    )
    assert not failure.success
    assert failure.error is not None and "KeyError" in failure.error
    syntax = runner.execute("if broken syntax", ["fixture_prices.parquet"])
    assert not syntax.success
    assert syntax.error is not None and "SyntaxError" in syntax.error


@pytest.mark.docker
@docker_test
def test_real_container_security_boundaries(parquet_directory: Path, tmp_path: Path) -> None:
    """A trusted probe independently checks the Docker flags' actual OS boundaries.

    Generated programs cannot import these modules or attempt writes. Override
    only the entrypoint for this fixed test probe; retain the real backend's
    network, user, read-only mount, capabilities, and resource flags unchanged.
    """
    code = """
import json
import os
import socket
from pathlib import Path
assert os.geteuid() == 65532
assert not os.environ.get('GOOGLE_API_KEY')
assert not os.environ.get('HTTPS_PROXY')
assert sorted(p.name for p in Path('/data').iterdir()) == ['fixture_prices.parquet']
for target in ['/data/fixture_prices.parquet', '/opt/quant-rag/probe.txt']:
    try:
        Path(target).write_text('changed')
    except OSError:
        pass
    else:
        raise AssertionError('read-only boundary failed')
try:
    socket.create_connection(('1.1.1.1', 53), timeout=1)
except OSError:
    pass
else:
    raise AssertionError('network boundary failed')
print(json.dumps({'success': True, 'output': json.dumps({'value': 1}), 'error': None}))
"""
    runner = DockerSandbox(parquet_directory)
    snapshot = tmp_path / "boundary-probe"
    runner._snapshot_data(snapshot, ["fixture_prices.parquet"])
    container_name = f"quant-rag-probe-{uuid4().hex}"
    command = runner._command(snapshot, container_name)
    command[-1:-1] = ["--entrypoint", "/opt/quant-rag/.venv/bin/python"]
    command.extend(["-I", "-c", code])
    try:
        result = runner._run_process(command, b"")
    finally:
        runner._remove_container(container_name)
    assert result.success, result.error
    assert json.loads(result.output)["value"] == 1
    assert pd.read_parquet(parquet_directory / "fixture_prices.parquet")["Close"].iloc[0] == 1.0


@pytest.mark.docker
@docker_test
def test_real_timeout_and_cleanup(parquet_directory: Path) -> None:
    """An infinite loop is killed, and the container is removed before return."""
    result = DockerSandbox(parquet_directory, timeout_seconds=3).execute(
        "while True: pass", ["fixture_prices.parquet"]
    )
    assert not result.success
    assert result.error is not None and "TimeoutError" in result.error
    remaining = subprocess.run(
        ["docker", "ps", "--filter", "name=quant-rag-", "--format", "{{.Names}}"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert not remaining.stdout.strip()


@pytest.mark.docker
@docker_test
def test_real_output_limit(parquet_directory: Path) -> None:
    """Large normal Python output fails within the worker budget."""
    result = DockerSandbox(parquet_directory).execute(
        "print('x' * 40000)", ["fixture_prices.parquet"]
    )
    assert not result.success
    assert result.error is not None and "OutputLimitError" in result.error


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO test")
def test_fifo_input_is_rejected_without_blocking(parquet_directory: Path, tmp_path: Path) -> None:
    """Opening a FIFO must not hang before the container timeout starts."""
    fifo = parquet_directory / "stream.parquet"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="regular files"):
        DockerSandbox(parquet_directory)._snapshot_data(tmp_path / "snapshot", [fifo.name])


def test_snapshot_directory_traversable_with_private_umask(
    parquet_directory: Path, tmp_path: Path
) -> None:
    """The container can traverse its mount even when host umask is 0077."""
    destination = tmp_path / "snapshot"
    previous_umask = os.umask(0o077)
    try:
        DockerSandbox(parquet_directory)._snapshot_data(destination, ["fixture_prices.parquet"])
    finally:
        os.umask(previous_umask)
    assert destination.stat().st_mode & 0o777 == 0o755
    assert (destination / "fixture_prices.parquet").stat().st_mode & 0o777 == 0o444


def test_legacy_csv_input_is_rejected(parquet_directory: Path, tmp_path: Path) -> None:
    """The migration does not leave a legacy CSV allowlist fallback."""
    legacy = parquet_directory / "legacy_prices.csv"
    legacy.write_text("Date,Close\n2000-01-01,1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="plain Parquet filename"):
        DockerSandbox(parquet_directory)._snapshot_data(tmp_path / "snapshot", [legacy.name])
