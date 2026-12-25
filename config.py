"""Validated dotenv settings; execution workers do not inherit configured API keys."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

PROJECT_ROOT = Path(__file__).resolve().parent
# Secure default; .env/exported USE_DOCKER_SANDBOX can opt into local testing.
USE_DOCKER_SANDBOX = True


def _boolean_setting(value: str, name: str) -> bool:
    """Parse explicit booleans so that a typo never silently changes a setting."""
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false")


def _path_setting(root: Path, name: str, default: str) -> Path:
    """Resolve mounted storage or local paths without depending on the shell cwd."""
    value = os.getenv(name, default).strip()
    if not value:
        raise ValueError(f"{name} must be a nonempty path")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


@dataclass(frozen=True)
class Settings:
    """Non-secret runtime settings resolved relative to the project directory."""

    data_dir: Path
    index_dir: Path
    model: str
    sandbox_image: str
    max_attempts: int
    timeout_seconds: int
    cache_path: Path | None = None
    cache_ttl_seconds: int = 3600
    use_docker_sandbox: bool = USE_DOCKER_SANDBOX
    use_reviewer: bool = False
    reviewer_model: str | None = None
    workspace_dir: Path | None = None

    @classmethod
    def load(cls, root: Path = PROJECT_ROOT) -> Settings:
        """Load the project's .env without overriding exported variables."""
        root = root.expanduser().resolve()
        load_dotenv(root / ".env", override=False)
        level = os.getenv("LOG_LEVEL", "INFO").upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("LOG_LEVEL must be a standard logging level")
        logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        for logger in ("httpx", "httpcore", "google", "urllib3"):
            logging.getLogger(logger).setLevel(logging.WARNING)
        attempts = int(os.getenv("QUANT_RAG_MAX_ATTEMPTS", "3"))
        timeout = int(os.getenv("QUANT_RAG_TIMEOUT_SECONDS", "30"))
        cache_ttl = int(os.getenv("QUANT_RAG_CACHE_TTL_SECONDS", "3600"))
        if not 1 <= attempts <= 10 or not 1 <= timeout <= 300:
            raise ValueError("Attempts must be 1..10; timeout must be 1..300 seconds")
        if not 1 <= cache_ttl <= 86400:
            raise ValueError("QUANT_RAG_CACHE_TTL_SECONDS must be 1..86400 seconds")
        cache_path = Path(os.getenv("QUANT_RAG_CACHE_PATH", ".cache/yfinance.sqlite")).expanduser()
        if not cache_path.is_absolute():
            cache_path = root / cache_path
        return cls(
            data_dir=_path_setting(root, "QUANT_RAG_DATA_DIR", "data"),
            index_dir=_path_setting(root, "QUANT_RAG_INDEX_DIR", "vector_store"),
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            sandbox_image=os.getenv("QUANT_RAG_SANDBOX_IMAGE", "quant-rag-sandbox:local"),
            max_attempts=attempts,
            timeout_seconds=timeout,
            cache_path=cache_path.resolve(),
            cache_ttl_seconds=cache_ttl,
            use_docker_sandbox=_boolean_setting(
                os.getenv("USE_DOCKER_SANDBOX", str(USE_DOCKER_SANDBOX)),
                "USE_DOCKER_SANDBOX",
            ),
            use_reviewer=_boolean_setting(os.getenv("USE_AI_REVIEWER", "False"), "USE_AI_REVIEWER"),
            reviewer_model=os.getenv("GEMINI_REVIEWER_MODEL", "").strip() or None,
            workspace_dir=_path_setting(root, "QUANT_RAG_WORKSPACE_DIR", ".workspace"),
        )


def create_llm(settings: Settings) -> ChatGoogleGenerativeAI:
    """Construct Gemini only for live queries; never log the local API key."""
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not key or key.lower() in {"dummy", "your-key-here", "replace-me"}:
        raise ValueError("Set GOOGLE_API_KEY in local .env for ask; demo needs no key")
    return ChatGoogleGenerativeAI(
        model=settings.model,
        api_key=key,
        temperature=0,
        timeout=60,
        max_retries=2,
    )


def create_reviewer_llm(settings: Settings) -> ChatGoogleGenerativeAI:
    """Construct a distinct client for the optional reviewer, with the same API credential.

    The reviewer has its own role and conversation even when both agents use the
    same model name. Its optional model override never changes the writer client.
    """
    return create_llm(replace(settings, model=settings.reviewer_model or settings.model))
