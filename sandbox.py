"""Execute analysis in Docker or an explicitly selected local Python subprocess.

Docker supplies the security boundary. The local subprocess backend is intended
only for trusted local testing: it does not isolate the host filesystem, network,
or memory. Docker failures never trigger an automatic local execution fallback.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import signal
import stat

# Controlled executor transport; generated programs never become shell commands.
import subprocess  # nosec B404
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol
from uuid import uuid4

from code_policy import StaticAnalysisError, validate_code

LOGGER = logging.getLogger(__name__)
MAX_CODE_BYTES = 65_536
MAX_OUTPUT_BYTES = 131_072
MAX_DATA_BYTES = 67_108_864
# This path belongs to a private container tmpfs, never to a shared host file.
CONTAINER_TMP = "/tmp"  # nosec B108
PROXY_NAMES = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "FTP_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "ftp_proxy",
    "no_proxy",
)


@dataclass(frozen=True)
class ExecutionResult:
    """A bounded sandbox outcome; successful output is still untrusted data."""

    success: bool
    output: str
    error: str | None = None


class ExecutionBackend(Protocol):
    """Interchangeable execution contract consumed by the quantitative agent."""

    def execute(
        self,
        code: str,
        allowed_files: Sequence[str],
        expected_sha256: Mapping[str, str] | None = None,
    ) -> ExecutionResult:
        """Execute one program against the explicitly supplied input snapshots."""
        ...


class _ExecutionBase:
    """Share integrity-checked inputs and bounded process transport across backends."""

    def __init__(self, data_dir: Path, timeout_seconds: int = 30) -> None:
        """Resolve source data and validate the wall-clock limit."""
        if isinstance(timeout_seconds, bool) or not 1 <= timeout_seconds <= 300:
            raise ValueError("Sandbox timeout must be between 1 and 300 seconds")
        self.data_dir = Path(data_dir).resolve()
        self.timeout_seconds = timeout_seconds

    @staticmethod
    def _preflight(code: str, allowed_files: Sequence[str]) -> ExecutionResult | None:
        """Reject disallowed programs before snapshots, Docker lookup, or process startup."""
        try:
            if (
                not isinstance(code, str)
                or not code.strip()
                or len(code.encode("utf-8")) > MAX_CODE_BYTES
            ):
                return ExecutionResult(
                    False, "", "InputError: code must contain 1 to 65536 UTF-8 bytes"
                )
            validate_code(code, allowed_files)
        except UnicodeError:
            return ExecutionResult(
                False, "", "StaticAnalysisError: Source must be valid UTF-8 Python text."
            )
        except StaticAnalysisError as error:
            LOGGER.error("Generated program rejected by static analysis")
            return ExecutionResult(False, "", f"StaticAnalysisError: {error}")
        return None

    def _snapshot_data(
        self,
        destination: Path,
        allowed_files: Sequence[str],
        expected_sha256: Mapping[str, str] | None = None,
    ) -> None:
        """Copy a small, explicit Parquet allowlist into an isolated read-only mount."""
        if not allowed_files or len(allowed_files) > 32:
            raise ValueError("Sandbox requires between 1 and 32 Parquet inputs")
        destination.mkdir(mode=0o755)
        # A restrictive host umask must not hide this mount from container UID
        # 65532. Its temporary parent remains private (0700) on the host.
        destination.chmod(0o755)
        total = 0
        for filename in dict.fromkeys(allowed_files):
            relative = Path(filename)
            if (
                relative.name != filename
                or "\\" in filename
                or relative.suffix.lower() != ".parquet"
                or filename.startswith(".")
            ):
                raise ValueError("Sandbox input must be a plain Parquet filename")
            source = self.data_dir / relative
            if source.is_symlink() or source.resolve().parent != self.data_dir:
                raise ValueError("Sandbox refuses symlink or external input files")
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            with os.fdopen(os.open(source, flags), "rb") as reader:
                info = os.fstat(reader.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("Sandbox inputs must be regular files")
                total += info.st_size
                if total > MAX_DATA_BYTES:
                    raise ValueError("Sandbox Parquet inputs exceed the 64 MiB limit")
                # Read at most one byte beyond the advertised size: concurrent
                # writes must not bypass the aggregate size limit.
                content = reader.read(info.st_size + 1)
                if len(content) != info.st_size:
                    raise ValueError("Sandbox input changed while creating its snapshot")
            if expected_sha256 is not None:
                expected = expected_sha256.get(filename)
                if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
                    raise ValueError(f"Missing or invalid expected SHA256 for {filename}")
                if hashlib.sha256(content).hexdigest() != expected.lower():
                    raise ValueError(f"DataIntegrityError: {filename} changed after retrieval")
            target = destination / relative
            target.write_bytes(content)
            target.chmod(0o444)

    def _run_process(
        self,
        command: list[str],
        payload: bytes,
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        manage_process_group: bool = False,
    ) -> ExecutionResult:
        """Capture bounded output and terminate this invocation after its deadline."""
        collected = bytearray()
        diagnostics = bytearray()
        capture_lock = threading.Lock()
        overflow = threading.Event()
        process: subprocess.Popen[bytes] | None = None
        process_group_cleaned = False
        reader_threads: list[threading.Thread] = []
        with tempfile.TemporaryFile() as input_stream:
            input_stream.write(payload)
            input_stream.seek(0)
            try:
                # Only backend-owned argv is used; generated code arrives on stdin.
                process = subprocess.Popen(  # nosec B603
                    command,
                    stdin=input_stream,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=cwd,
                    env=env,
                    start_new_session=manage_process_group and os.name == "posix",
                )
                if process.stdout is None or process.stderr is None:
                    return ExecutionResult(False, "", "SandboxError: worker pipes unavailable")

                def collect(stream: BinaryIO, destination: bytearray) -> None:
                    """Drain both pipes without allowing unbounded host memory use."""
                    while chunk := stream.read(4096):
                        with capture_lock:
                            remaining = MAX_OUTPUT_BYTES - len(collected) - len(diagnostics)
                            destination.extend(chunk[: max(remaining, 0)])
                            if len(chunk) > remaining:
                                overflow.set()
                                break

                for stream, destination in (
                    (process.stdout, collected),
                    (process.stderr, diagnostics),
                ):
                    reader = threading.Thread(
                        target=collect, args=(stream, destination), daemon=True
                    )
                    reader_threads.append(reader)
                    reader.start()
                deadline = time.monotonic() + self.timeout_seconds
                while process.poll() is None:
                    if overflow.is_set():
                        return ExecutionResult(
                            False,
                            "",
                            "OutputLimitError: sandbox output exceeded 128 KiB",
                        )
                    if time.monotonic() >= deadline:
                        return ExecutionResult(
                            False, "", "TimeoutError: sandbox wall-clock limit exceeded"
                        )
                    time.sleep(0.02)
                if manage_process_group and os.name == "posix":
                    # Close inherited pipes held by descendants after the worker exits.
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    # Re-signalling a group containing only killed descendants
                    # can return EPERM on macOS before those zombies are reaped.
                    process_group_cleaned = True
                for reader in reader_threads:
                    reader.join(timeout=2)
                if overflow.is_set() or any(reader.is_alive() for reader in reader_threads):
                    return ExecutionResult(
                        False, "", "OutputLimitError: sandbox output exceeded its limit"
                    )
                output = collected.decode("utf-8", errors="replace")
                if process.returncode != 0:
                    detail = diagnostics.decode("utf-8", errors="replace")[-4000:].strip()
                    detail = detail or output[-4000:].strip() or "worker exited without diagnostics"
                    return ExecutionResult(
                        False, "", f"SandboxError (exit {process.returncode}): {detail}"
                    )
                try:
                    response = json.loads(output)
                    if (
                        not isinstance(response, dict)
                        or not isinstance(response.get("success"), bool)
                        or not isinstance(response.get("output"), str)
                        or not (
                            response.get("error") is None or isinstance(response.get("error"), str)
                        )
                    ):
                        raise ValueError("unexpected worker response")
                    return ExecutionResult(
                        success=response["success"],
                        output=response["output"],
                        error=response.get("error"),
                    )
                except (ValueError, TypeError):
                    return ExecutionResult(
                        False, "", "SandboxProtocolError: invalid worker response"
                    )
            finally:
                if process is not None:
                    if manage_process_group and os.name == "posix" and not process_group_cleaned:
                        # Kill remaining descendants even if the worker exited first.
                        # This is cleanup, not protection from adversarial processes.
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=5)
                    for reader in reader_threads:
                        reader.join(timeout=1)
                    for pipe in (process.stdout, process.stderr):
                        if pipe is not None:
                            pipe.close()


class DockerSandbox(_ExecutionBase):
    """Run a fresh non-root container for each quantitative calculation.

    Install Docker Engine (Linux) or Docker Desktop (macOS), then build the
    provided Dockerfile.sandbox. Only explicitly allowed Parquet snapshots are
    exposed to the container; the project directory and .env are never mounted.
    """

    def __init__(
        self,
        data_dir: Path,
        image: str = "quant-rag-sandbox:local",
        timeout_seconds: int = 30,
    ) -> None:
        """Configure a trusted local image and a wall-clock deadline."""
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/:@-]*", image):
            raise ValueError("Invalid Docker image reference")
        super().__init__(data_dir, timeout_seconds)
        self.image = image

    def _command(self, snapshot: Path, container_name: str) -> list[str]:
        """Build explicit isolation options, without a shell or inherited secrets."""
        command = [
            "docker",
            "run",
            "--rm",
            "--pull",
            "never",
            "--interactive",
            "--name",
            container_name,
            "--network",
            "none",
            "--read-only",
            "--user",
            "65532:65532",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--memory",
            "512m",
            "--memory-swap",
            "512m",
            "--cpus",
            "1",
            "--pids-limit",
            "64",
            "--ulimit",
            "nofile=64:64",
            "--ulimit",
            "fsize=16777216:16777216",
            "--log-driver",
            "none",
            "--tmpfs",
            f"{CONTAINER_TMP}:rw,noexec,nosuid,nodev,size=32m,mode=1777",
            "--mount",
            f"type=bind,source={snapshot},target=/data,readonly",
            "--workdir",
            CONTAINER_TMP,
        ]
        # Docker client proxy configuration can inject proxy credentials even
        # without --env flags. Empty explicit values override that behavior.
        for name in (*PROXY_NAMES, "GOOGLE_API_KEY", "GEMINI_API_KEY"):
            command.extend(["--env", f"{name}="])
        command.extend(
            [
                "--env",
                "OPENBLAS_NUM_THREADS=1",
                "--env",
                "OMP_NUM_THREADS=1",
                "--env",
                "ARROW_IO_THREADS=1",
                self.image,
            ]
        )
        return command

    @staticmethod
    def _remove_container(container_name: str) -> None:
        """Kill and remove only this invocation's container after any outcome."""
        try:
            executable = shutil.which("docker")
            if executable is None:
                LOGGER.error("Docker unavailable during sandbox cleanup")
                return
            # Resolved executable and an internally generated container name, never a shell.
            subprocess.run(  # nosec B603
                [executable, "rm", "--force", container_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            LOGGER.error("Could not confirm removal of sandbox %s", container_name)

    def _run_container(self, command: list[str], payload: bytes) -> ExecutionResult:
        """Run the Docker CLI through the shared bounded process transport."""
        return self._run_process(command, payload)

    def execute(
        self,
        code: str,
        allowed_files: Sequence[str],
        expected_sha256: Mapping[str, str] | None = None,
    ) -> ExecutionResult:
        """Execute code against Parquet snapshots, returning failures for agent repair.

        Docker absence, invalid inputs, resource limits, and Python errors all
        return ``success=False``. No fallback to host execution is permitted.
        Agent calls supply ``expected_sha256`` from the retrieved manifest so
        the bytes executed against must match their retrieved provenance.
        """
        failure = self._preflight(code, allowed_files)
        if failure is not None:
            return failure
        if shutil.which("docker") is None:
            return ExecutionResult(False, "", "SandboxUnavailable: Docker executable is required")
        container_name = f"quant-rag-{uuid4().hex}"
        started = False
        try:
            with tempfile.TemporaryDirectory(prefix="quant-rag-") as temporary:
                snapshot = Path(temporary) / "data"
                self._snapshot_data(
                    snapshot,
                    allowed_files,
                    dict(expected_sha256) if expected_sha256 is not None else None,
                )
                payload = json.dumps({"code": code}, ensure_ascii=False).encode("utf-8")
                started = True
                LOGGER.info(
                    "Starting isolated calculation with %d Parquet inputs",
                    len(allowed_files),
                )
                result = self._run_container(self._command(snapshot, container_name), payload)
                if result.success:
                    LOGGER.info("Sandbox calculation completed")
                else:
                    LOGGER.error("Sandbox calculation failed")
                return result
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            LOGGER.error("Sandbox execution failed (%s)", type(error).__name__)
            return ExecutionResult(False, "", f"SandboxError: {type(error).__name__}: {error}")
        finally:
            if started:
                self._remove_container(container_name)


class SubprocessSandbox(_ExecutionBase):
    """A lightweight REPL worker for explicitly selected trusted local testing.

    A fresh Python child receives only verified Parquet snapshots and a minimal
    environment. Wall time, output, and native thread counts are bounded. This
    is not a security sandbox: the child keeps the user's filesystem/network
    permissions and has no Docker-style memory limit. No Docker calls are made.
    """

    @staticmethod
    def _environment(workdir: Path) -> dict[str, str]:
        """Keep required OS settings while omitting credentials and tracing state."""
        inherited = ("SYSTEMROOT", "WINDIR", "LANG", "LC_ALL", "TZ")
        environment = {name: os.environ[name] for name in inherited if name in os.environ}
        environment.update(
            {
                "PATH": os.defpath,
                "TMPDIR": str(workdir),
                "TMP": str(workdir),
                "TEMP": str(workdir),
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "VECLIB_MAXIMUM_THREADS": "1",
                "ARROW_IO_THREADS": "1",
            }
        )
        return environment

    def execute(
        self,
        code: str,
        allowed_files: Sequence[str],
        expected_sha256: Mapping[str, str] | None = None,
    ) -> ExecutionResult:
        """Run one local Python REPL process; never inspect or invoke Docker."""
        failure = self._preflight(code, allowed_files)
        if failure is not None:
            return failure
        worker = Path(__file__).resolve().with_name("sandbox_worker.py")
        try:
            with tempfile.TemporaryDirectory(prefix="quant-rag-local-") as temporary:
                workdir = Path(temporary)
                snapshot = workdir / "data"
                self._snapshot_data(snapshot, allowed_files, expected_sha256)
                payload = json.dumps(
                    {"code": code, "data_dir": str(snapshot)}, ensure_ascii=False
                ).encode("utf-8")
                LOGGER.info(
                    "Starting local subprocess calculation with %d Parquet inputs; "
                    "host filesystem and network remain accessible",
                    len(allowed_files),
                )
                result = self._run_process(
                    [sys.executable, "-I", "-B", str(worker)],
                    payload,
                    cwd=workdir,
                    env=self._environment(workdir),
                    manage_process_group=True,
                )
                if result.success:
                    LOGGER.info("Local subprocess calculation completed")
                else:
                    LOGGER.error("Local subprocess calculation failed")
                return result
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            LOGGER.error("Local subprocess execution failed (%s)", type(error).__name__)
            return ExecutionResult(False, "", f"SubprocessError: {type(error).__name__}: {error}")
