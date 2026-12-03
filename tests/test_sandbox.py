"""Isolation contracts and optional real-container tests, with synthetic CSV fixtures."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from itertools import pairwise
from pathlib import Path

import pytest

import sandbox
from sandbox import DockerSandbox, ExecutionResult


@pytest.fixture
def csv_directory(tmp_path: Path) -> Path:
    """Create a tiny explicitly synthetic fixture for boundary tests only."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "fixture_prices.csv").write_text("Date,Close\n2000-01-01,1.0\n", encoding="utf-8")
    (data / ".env").write_text("GOOGLE_API_KEY=fixture-only-never-mount\n", encoding="utf-8")
    return data


def test_isolation_flags_and_proxy_clearing(csv_directory: Path, tmp_path: Path) -> None:
    """The actual invocation includes every required container boundary."""
    runner = DockerSandbox(csv_directory)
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
    assert command[-1] == "quant-rag-sandbox:local"


def test_only_allowlisted_snapshots_are_mounted(csv_directory: Path, tmp_path: Path) -> None:
    """Neither neighboring credentials nor unused CSV files enter the container."""
    (csv_directory / "unused.csv").write_text("value\n99\n", encoding="utf-8")
    destination = tmp_path / "snapshot"
    DockerSandbox(csv_directory)._snapshot_data(destination, ["fixture_prices.csv"])
    assert [path.name for path in destination.iterdir()] == ["fixture_prices.csv"]
    assert (destination / "fixture_prices.csv").stat().st_mode & 0o222 == 0


@pytest.mark.parametrize("filename", ["../secret.csv", "/tmp/secret.csv", ".env", "a\\b.csv"])
def test_input_path_escape_is_rejected(csv_directory: Path, tmp_path: Path, filename: str) -> None:
    """Allowlist values cannot become host filesystem paths."""
    with pytest.raises(ValueError):
        DockerSandbox(csv_directory)._snapshot_data(tmp_path / "snapshot", [filename])


def test_symlink_input_is_rejected(csv_directory: Path, tmp_path: Path) -> None:
    """A CSV-shaped symlink cannot expose a file outside the data directory."""
    outside = tmp_path / "private.csv"
    outside.write_text("secret\n", encoding="utf-8")
    (csv_directory / "linked.csv").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        DockerSandbox(csv_directory)._snapshot_data(tmp_path / "snapshot", ["linked.csv"])


def test_missing_docker_fails_closed(csv_directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No subprocess or host Python fallback is attempted without Docker."""
    monkeypatch.setattr(sandbox.shutil, "which", lambda _: None)
    result = DockerSandbox(csv_directory).execute("print(1)", ["fixture_prices.csv"])
    assert not result.success
    assert result.error is not None and "Docker" in result.error


def test_oversized_code_fails_before_launch(
    csv_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Large model outputs cannot launch a process or consume unbounded input."""
    monkeypatch.setattr(sandbox.shutil, "which", lambda _: pytest.fail("should not inspect Docker"))
    result = DockerSandbox(csv_directory).execute("x" * 65_537, ["fixture_prices.csv"])
    assert not result.success
    assert result.error is not None and "InputError" in result.error


def test_cleanup_after_failed_attempt(csv_directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The generated container name is removed even on a structured failure."""
    removed: list[str] = []
    monkeypatch.setattr(sandbox.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(
        DockerSandbox,
        "_run_container",
        lambda *args: ExecutionResult(False, "", "timeout"),
    )
    monkeypatch.setattr(DockerSandbox, "_remove_container", staticmethod(removed.append))
    result = DockerSandbox(csv_directory).execute("print(1)", ["fixture_prices.csv"])
    assert not result.success
    assert len(removed) == 1 and removed[0].startswith("quant-rag-")


@pytest.mark.parametrize("image", ["--privileged", "image;touch x", "", "bad image"])
def test_invalid_image_reference_is_rejected(csv_directory: Path, image: str) -> None:
    """Image names cannot be interpreted as Docker options or shell commands."""
    with pytest.raises(ValueError, match="image"):
        DockerSandbox(csv_directory, image=image)


def test_snapshot_rejects_same_length_mutation(csv_directory: Path, tmp_path: Path) -> None:
    """The mounted bytes must match the schema retrieval's exact data hash."""
    source = csv_directory / "fixture_prices.csv"
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    original_size = source.stat().st_size
    source.write_text(source.read_text(encoding="utf-8").replace("1.0", "9.0"), encoding="utf-8")
    assert source.stat().st_size == original_size
    with pytest.raises(ValueError, match="DataIntegrityError"):
        DockerSandbox(csv_directory)._snapshot_data(
            tmp_path / "snapshot", [source.name], {source.name: expected}
        )


def test_snapshot_rejects_missing_expected_hash(csv_directory: Path, tmp_path: Path) -> None:
    """Supplying a hash map requires a checksum for every exposed file."""
    with pytest.raises(ValueError, match="expected SHA256"):
        DockerSandbox(csv_directory)._snapshot_data(
            tmp_path / "snapshot", ["fixture_prices.csv"], {}
        )


DOCKER_ENABLED = os.environ.get("QUANT_RAG_RUN_DOCKER_TESTS") == "1"
docker_test = pytest.mark.skipif(
    not DOCKER_ENABLED,
    reason="set QUANT_RAG_RUN_DOCKER_TESTS=1 after building the sandbox image",
)


@pytest.mark.docker
@docker_test
def test_real_repl_and_keyerror(csv_directory: Path) -> None:
    """Real LangChain REPL calculations and errors survive the worker protocol."""
    runner = DockerSandbox(csv_directory)
    success = runner.execute(
        "df = pd.read_csv(Path('/data/fixture_prices.csv'))\n"
        "print(json.dumps({'value': float(df['Close'].mean())}))",
        ["fixture_prices.csv"],
    )
    assert success.success, success.error
    assert json.loads(success.output)["value"] == 1.0
    failure = runner.execute(
        "pd.read_csv('/data/fixture_prices.csv')['missing']", ["fixture_prices.csv"]
    )
    assert not failure.success
    assert failure.error is not None and "KeyError" in failure.error
    syntax = runner.execute("if broken syntax", ["fixture_prices.csv"])
    assert not syntax.success
    assert syntax.error is not None and "SyntaxError" in syntax.error


@pytest.mark.docker
@docker_test
def test_real_container_security_boundaries(csv_directory: Path) -> None:
    """Check non-root execution, read-only mounts, absent secrets, and no egress."""
    code = """
import os
import socket
assert os.geteuid() == 65532
assert not os.environ.get('GOOGLE_API_KEY')
assert not os.environ.get('HTTPS_PROXY')
assert sorted(p.name for p in Path('/data').iterdir()) == ['fixture_prices.csv']
for target in ['/data/fixture_prices.csv', '/opt/quant-rag/probe.txt']:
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
print(json.dumps({'value': 1}))
"""
    result = DockerSandbox(csv_directory).execute(code, ["fixture_prices.csv"])
    assert result.success, result.error
    assert json.loads(result.output)["value"] == 1
    assert "1.0" in (csv_directory / "fixture_prices.csv").read_text(encoding="utf-8")


@pytest.mark.docker
@docker_test
def test_real_timeout_and_cleanup(csv_directory: Path) -> None:
    """An infinite loop is killed, and the container is removed before return."""
    result = DockerSandbox(csv_directory, timeout_seconds=3).execute(
        "while True: pass", ["fixture_prices.csv"]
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
def test_real_output_limit(csv_directory: Path) -> None:
    """Large normal Python output fails within the worker budget."""
    result = DockerSandbox(csv_directory).execute("print('x' * 40000)", ["fixture_prices.csv"])
    assert not result.success
    assert result.error is not None and "OutputLimitError" in result.error


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO test")
def test_fifo_input_is_rejected_without_blocking(csv_directory: Path, tmp_path: Path) -> None:
    """Opening a FIFO must not hang before the container timeout starts."""
    fifo = csv_directory / "stream.csv"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="regular files"):
        DockerSandbox(csv_directory)._snapshot_data(tmp_path / "snapshot", [fifo.name])


def test_snapshot_directory_traversable_with_private_umask(
    csv_directory: Path, tmp_path: Path
) -> None:
    """The container can traverse its mount even when host umask is 0077."""
    destination = tmp_path / "snapshot"
    previous_umask = os.umask(0o077)
    try:
        DockerSandbox(csv_directory)._snapshot_data(destination, ["fixture_prices.csv"])
    finally:
        os.umask(previous_umask)
    assert destination.stat().st_mode & 0o777 == 0o755
    assert (destination / "fixture_prices.csv").stat().st_mode & 0o777 == 0o444
