"""CLI/configuration boundaries without market data or live LLM requests."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from test_retriever import make_manifest

import config
import main
from config import Settings
from reviewer import ReviewerAgent
from uploads import UploadStore

CONFIG_VARIABLES = (
    "GOOGLE_API_KEY",
    "USE_DOCKER_SANDBOX",
    "USE_AI_REVIEWER",
    "GEMINI_MODEL",
    "GEMINI_REVIEWER_MODEL",
    "QUANT_RAG_SANDBOX_IMAGE",
    "QUANT_RAG_MAX_ATTEMPTS",
    "QUANT_RAG_TIMEOUT_SECONDS",
    "QUANT_RAG_CACHE_TTL_SECONDS",
    "QUANT_RAG_CACHE_PATH",
    "QUANT_RAG_DATA_DIR",
    "QUANT_RAG_INDEX_DIR",
    "LOG_LEVEL",
)


@pytest.fixture(autouse=True)
def isolated_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not read a developer's credentials or runtime choices during unit tests."""
    for variable in CONFIG_VARIABLES:
        # Record absent keys too: dotenv inserts directly into os.environ.
        monkeypatch.setenv(variable, "")
        monkeypatch.delenv(variable)


def test_dotenv_loads_only_project_file_without_storing_secret(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    secret = "unit-test-sentinel-not-a-real-key"
    (tmp_path / ".env").write_text(
        f"GOOGLE_API_KEY={secret}\nGEMINI_MODEL=test-model\nQUANT_RAG_MAX_ATTEMPTS=4\n",
        encoding="utf-8",
    )
    with caplog.at_level(logging.DEBUG):
        settings = Settings.load(tmp_path)
    assert os.environ["GOOGLE_API_KEY"] == secret
    assert settings.data_dir == tmp_path / "data"
    assert settings.index_dir == tmp_path / "vector_store"
    assert settings.model == "test-model"
    assert settings.max_attempts == 4
    assert settings.cache_path == tmp_path / ".cache" / "yfinance.sqlite"
    assert settings.cache_ttl_seconds == 3600
    assert secret not in repr(settings)
    assert secret not in caplog.text


def test_exported_values_override_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env").write_text(
        "GOOGLE_API_KEY=file-sentinel\nGEMINI_MODEL=file-model\n", encoding="utf-8"
    )
    monkeypatch.setenv("GOOGLE_API_KEY", "exported-sentinel")
    monkeypatch.setenv("GEMINI_MODEL", "exported-model")
    settings = Settings.load(tmp_path)
    assert settings.model == "exported-model"
    assert os.environ["GOOGLE_API_KEY"] == "exported-sentinel"


def test_exported_cache_ttl_overrides_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text("QUANT_RAG_CACHE_TTL_SECONDS=1800\n", encoding="utf-8")
    monkeypatch.setenv("QUANT_RAG_CACHE_TTL_SECONDS", "600")
    settings = Settings.load(tmp_path)
    assert settings.cache_ttl_seconds == 600
    assert settings.cache_path == tmp_path / ".cache" / "yfinance.sqlite"
    assert not settings.cache_path.exists()


def test_relative_cache_path_is_resolved_from_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUANT_RAG_CACHE_PATH", "custom-cache/market.sqlite")
    settings = Settings.load(tmp_path)
    assert settings.cache_path == tmp_path / "custom-cache" / "market.sqlite"


def test_absolute_cache_path_is_preserved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_path = tmp_path / "shared-cache" / "market.sqlite"
    monkeypatch.setenv("QUANT_RAG_CACHE_PATH", str(cache_path))
    settings = Settings.load(tmp_path / "project")
    assert settings.cache_path == cache_path


def test_storage_paths_support_external_mounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """API/container data mounts need not live beside the installed application."""
    monkeypatch.setenv("QUANT_RAG_DATA_DIR", str(tmp_path / "mounted data"))
    monkeypatch.setenv("QUANT_RAG_INDEX_DIR", "artifacts/index")
    settings = Settings.load(tmp_path / "project")
    assert settings.data_dir == tmp_path / "mounted data"
    assert settings.index_dir == tmp_path / "project/artifacts/index"
    assert not settings.data_dir.exists()
    assert not settings.index_dir.exists()


@pytest.mark.parametrize("variable", ["QUANT_RAG_DATA_DIR", "QUANT_RAG_INDEX_DIR"])
def test_empty_storage_path_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    """An empty mount setting must not silently address the application directory."""
    monkeypatch.setenv(variable, " ")
    with pytest.raises(ValueError, match=variable):
        Settings.load(tmp_path)


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("QUANT_RAG_MAX_ATTEMPTS", "0"),
        ("QUANT_RAG_MAX_ATTEMPTS", "11"),
        ("QUANT_RAG_MAX_ATTEMPTS", "not-an-integer"),
        ("QUANT_RAG_TIMEOUT_SECONDS", "0"),
        ("QUANT_RAG_TIMEOUT_SECONDS", "301"),
        ("QUANT_RAG_CACHE_TTL_SECONDS", "0"),
        ("QUANT_RAG_CACHE_TTL_SECONDS", "-1"),
        ("QUANT_RAG_CACHE_TTL_SECONDS", "86401"),
        ("QUANT_RAG_CACHE_TTL_SECONDS", "not-an-integer"),
        ("LOG_LEVEL", "not-a-level"),
    ],
)
def test_invalid_runtime_settings_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: str, value: str
) -> None:
    monkeypatch.setenv(variable, value)
    with pytest.raises(ValueError):
        Settings.load(tmp_path)


@pytest.mark.parametrize("key", ["", "dummy", "your-key-here", "replace-me"])
def test_missing_or_placeholder_key_never_constructs_gemini(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    settings = Settings.load(tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", key)

    def forbidden_model(**kwargs: Any) -> None:
        pytest.fail("Gemini must not be constructed without a real local key")

    monkeypatch.setattr(config, "ChatGoogleGenerativeAI", forbidden_model)
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        config.create_llm(settings)


def test_gemini_configuration_does_not_make_a_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = Settings.load(tmp_path)
    sentinel = "unit-test-constructor-only-secret"
    monkeypatch.setenv("GOOGLE_API_KEY", sentinel)
    captured: dict[str, Any] = {}
    model = object()

    def fake_constructor(**kwargs: Any) -> object:
        captured.update(kwargs)
        return model

    monkeypatch.setattr(config, "ChatGoogleGenerativeAI", fake_constructor)
    assert config.create_llm(settings) is model
    assert captured == {
        "model": settings.model,
        "api_key": sentinel,
        "temperature": 0,
        "timeout": 60,
        "max_retries": 2,
    }
    assert sentinel not in caplog.text


@pytest.mark.parametrize("reviewer_model", [None, "reviewer-test-model"])
def test_reviewer_uses_distinct_client_and_optional_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reviewer_model: str | None
) -> None:
    """Writer and reviewer never share their client, even with the same model name."""
    settings = replace(Settings.load(tmp_path), reviewer_model=reviewer_model)
    monkeypatch.setenv("GOOGLE_API_KEY", "synthetic-constructor-test-key")
    calls: list[dict[str, Any]] = []

    def constructor(**kwargs: Any) -> object:
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(config, "ChatGoogleGenerativeAI", constructor)
    writer = config.create_llm(settings)
    reviewer = config.create_reviewer_llm(settings)
    assert writer is not reviewer
    assert [call["model"] for call in calls] == [
        settings.model,
        reviewer_model or settings.model,
    ]
    assert settings.model == "gemini-3.5-flash-lite"


def test_reviewer_model_loads_without_separate_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The optional reviewer model follows normal dotenv precedence."""
    (tmp_path / ".env").write_text("GEMINI_REVIEWER_MODEL=file-reviewer\n", encoding="utf-8")
    monkeypatch.setenv("GEMINI_REVIEWER_MODEL", "exported-reviewer")
    assert Settings.load(tmp_path).reviewer_model == "exported-reviewer"
    monkeypatch.setenv("GEMINI_REVIEWER_MODEL", " ")
    assert Settings.load(tmp_path).reviewer_model is None
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        config.create_reviewer_llm(Settings.load(tmp_path))


def test_cli_help_exits_successfully(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main.main(["--help"])
    assert stopped.value.code == 0
    assert "ingest" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["index", "demo"])
def test_missing_data_has_nonzero_exit_and_no_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    settings = Settings.load(tmp_path)
    monkeypatch.setattr(main.Settings, "load", lambda: settings)
    assert main.main([command]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert "Command failed" in output.err
    assert not settings.data_dir.exists()


def test_cli_hides_provider_exception_details(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = Settings.load(tmp_path)
    monkeypatch.setattr(main.Settings, "load", lambda: settings)
    secret = "sensitive-provider-url-token"

    def broken_constructor(settings: Settings) -> None:
        raise RuntimeError(f"Provider URL contained {secret}")

    monkeypatch.setattr(main, "create_llm", broken_constructor)
    assert main.main(["ask", "What is AAPL's average?"]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert secret not in output.err
    assert secret not in caplog.text


def test_docker_is_enabled_by_default(tmp_path: Path) -> None:
    """Local process execution requires an explicit configuration change."""
    assert config.USE_DOCKER_SANDBOX is True
    assert Settings.load(tmp_path).use_docker_sandbox is True


@pytest.mark.parametrize("value", ["False", "false", "0", "no", "OFF", " false "])
def test_dotenv_can_explicitly_select_subprocess(tmp_path: Path, value: str) -> None:
    """Accepted false values select the lightweight backend rather than truthy text."""
    (tmp_path / ".env").write_text(f'USE_DOCKER_SANDBOX="{value}"\n', encoding="utf-8")
    assert Settings.load(tmp_path).use_docker_sandbox is False


@pytest.mark.parametrize("value", ["True", "true", "1", "YES", "on"])
def test_exported_docker_flag_overrides_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """An exported safe default takes precedence over a local false setting."""
    (tmp_path / ".env").write_text("USE_DOCKER_SANDBOX=False\n", encoding="utf-8")
    monkeypatch.setenv("USE_DOCKER_SANDBOX", value)
    assert Settings.load(tmp_path).use_docker_sandbox is True


@pytest.mark.parametrize("value", ["", "maybe", "2", "none"])
def test_invalid_docker_flag_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """Ambiguous configuration cannot silently disable isolation."""
    monkeypatch.setenv("USE_DOCKER_SANDBOX", value)
    with pytest.raises(ValueError, match="USE_DOCKER_SANDBOX"):
        Settings.load(tmp_path)


def test_reviewer_is_off_unless_explicitly_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert Settings.load(tmp_path).use_reviewer is False
    monkeypatch.setenv("USE_AI_REVIEWER", "true")
    assert Settings.load(tmp_path).use_reviewer is True
    monkeypatch.setenv("USE_AI_REVIEWER", "maybe")
    with pytest.raises(ValueError, match="USE_AI_REVIEWER"):
        Settings.load(tmp_path)


def test_module_flag_is_the_default_for_settings_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Editing the named config flag works without requiring an environment variable."""
    monkeypatch.setattr(config, "USE_DOCKER_SANDBOX", False)
    assert Settings.load(tmp_path).use_docker_sandbox is False


@pytest.mark.parametrize("use_docker", [True, False])
def test_backend_factory_uses_only_selected_constructor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_docker: bool
) -> None:
    """False bypasses Docker construction completely; true never falls back."""
    settings = replace(Settings.load(tmp_path), use_docker_sandbox=use_docker)
    backend = object()
    calls: list[tuple[Path, int]] = []

    def docker_constructor(data_dir: Path, image: str, timeout_seconds: int) -> object:
        assert use_docker, "Subprocess mode must not touch the Docker backend"
        assert image == settings.sandbox_image
        calls.append((data_dir, timeout_seconds))
        return backend

    def subprocess_constructor(data_dir: Path, timeout_seconds: int) -> object:
        assert not use_docker, "Docker mode must not instantiate a host execution backend"
        calls.append((data_dir, timeout_seconds))
        return backend

    monkeypatch.setattr(main, "DockerSandbox", docker_constructor)
    monkeypatch.setattr(main, "SubprocessSandbox", subprocess_constructor)
    assert main.create_sandbox(settings) is backend
    assert calls == [(settings.data_dir, settings.timeout_seconds)]


@pytest.mark.parametrize("use_reviewer", [False, True])
@pytest.mark.parametrize("command", ["ask", "demo"])
def test_cli_analysis_paths_use_selected_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    use_reviewer: bool,
) -> None:
    """Questions and the scripted demo honor the backend and reviewer settings."""
    settings = replace(Settings.load(tmp_path), use_docker_sandbox=False, use_reviewer=use_reviewer)
    backend, model, retriever, reviewer_model = object(), object(), object(), object()
    selections: list[Settings] = []
    expected = 15.5
    if command == "demo":
        # Synthetic typed data is only used to exercise CLI routing and its fixed reference check.
        settings.data_dir.mkdir()
        pd.DataFrame(
            {"Date": pd.date_range("2000-01-01", periods=30), "Adj Close": range(1, 31)}
        ).to_parquet(settings.data_dir / "AAPL_prices.parquet", index=False)

    def select_backend(selected: Settings) -> object:
        assert selected.use_docker_sandbox is False
        selections.append(selected)
        return backend

    class RecordingAgent:
        def __init__(
            self,
            selected_model: object,
            selected_retriever: object,
            selected_backend: object,
            max_attempts: int,
            *,
            reviewer: ReviewerAgent | None,
        ) -> None:
            assert selected_retriever is retriever
            assert selected_backend is backend
            assert max_attempts == settings.max_attempts
            assert isinstance(reviewer, ReviewerAgent) is use_reviewer
            if command == "ask" and reviewer is not None:
                assert reviewer.llm is reviewer_model

        def answer(self, query: str) -> SimpleNamespace:
            return SimpleNamespace(value=expected, attempts=1, to_dict=lambda: {"value": expected})

    def forbidden_docker(*args: Any, **kwargs: Any) -> None:
        pytest.fail("CLI must use the configured backend factory")

    monkeypatch.setattr(main.Settings, "load", lambda: settings)
    monkeypatch.setattr(main, "create_llm", lambda _: model)
    monkeypatch.setattr(main, "create_reviewer_llm", lambda _: reviewer_model)
    monkeypatch.setattr(main.SchemaRetriever, "load", lambda *_: retriever)
    monkeypatch.setattr(main, "create_sandbox", select_backend)
    monkeypatch.setattr(main, "DockerSandbox", forbidden_docker)
    monkeypatch.setattr(main, "QuantAgent", RecordingAgent)
    arguments = ["ask", "What is AAPL's average?"] if command == "ask" else ["demo"]
    assert main.main(arguments) == 0
    assert json.loads(capsys.readouterr().out)["value"] == expected
    assert selections == [settings]


def test_docker_initialization_failure_does_not_fall_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Docker failures cannot implicitly enable local code execution."""
    settings = Settings.load(tmp_path)

    def failing_docker(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Docker initialization failed")

    def forbidden_subprocess(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Local process execution requires explicit configuration")

    monkeypatch.setattr(main, "DockerSandbox", failing_docker)
    monkeypatch.setattr(main, "SubprocessSandbox", forbidden_subprocess)
    with pytest.raises(RuntimeError, match="Docker initialization failed"):
        main.create_sandbox(settings)


def test_index_republishes_managed_data_for_an_uploaded_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """After an upload, rerunning ``index`` must reach the version the API serves."""
    settings = replace(Settings.load(tmp_path), workspace_dir=tmp_path / "workspace")
    monkeypatch.setattr(main.Settings, "load", lambda: settings)
    make_manifest(settings.data_dir)
    assert main.main(["index"]) == 0
    assert json.loads(capsys.readouterr().out)["upload_workspace_refreshed"] is False

    store = UploadStore(settings, tmp_path / "workspace")
    store.add_upload("revenue.csv", b"Revenue\n1\n2\n")
    before = store.snapshot_settings()
    manifest = json.loads((settings.data_dir / "manifest.json").read_text())
    manifest["fetched_at"] = "2030-01-01T00:00:00+00:00"
    (settings.data_dir / "manifest.json").write_text(json.dumps(manifest))
    assert main.main(["index"]) == 0
    assert json.loads(capsys.readouterr().out)["upload_workspace_refreshed"] is True
    assert store.snapshot_settings() != before
