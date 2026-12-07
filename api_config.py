"""Validated HTTP-service settings, independent of financial agent settings."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

from config import PROJECT_ROOT, _boolean_setting


@dataclass(frozen=True)
class APISettings:
    """Explicit authentication, admission limits, and trusted-local execution policy."""

    token: str = field(default="", repr=False)
    cors_origins: tuple[str, ...] = ()
    max_concurrent_queries: int = 1
    max_body_bytes: int = 32_768
    query_timeout_seconds: float = 240
    allow_subprocess: bool = False
    uploads_enabled: bool = True
    workspace_dir: Path = field(default_factory=lambda: PROJECT_ROOT / ".workspace")

    def __post_init__(self) -> None:
        """Reject insecure or ambiguous configuration before serving analysis."""
        if not isinstance(self.token, str) or (
            self.token and (len(self.token) < 32 or self.token != self.token.strip())
        ):
            raise ValueError(
                "API_TOKEN must contain at least 32 characters without outer whitespace"
            )
        if (
            type(self.max_concurrent_queries) is not int
            or not 1 <= self.max_concurrent_queries <= 32
        ):
            raise ValueError("API_MAX_CONCURRENT_QUERIES must be 1..32")
        if type(self.max_body_bytes) is not int or not 1_024 <= self.max_body_bytes <= 1_048_576:
            raise ValueError("API_MAX_BODY_BYTES must be 1024..1048576")
        if (
            isinstance(self.query_timeout_seconds, bool)
            or not math.isfinite(self.query_timeout_seconds)
            or not 0 < self.query_timeout_seconds <= 600
        ):
            raise ValueError("API_QUERY_TIMEOUT_SECONDS must be greater than 0 and at most 600")
        if type(self.allow_subprocess) is not bool:
            raise ValueError("API_ALLOW_SUBPROCESS must be true or false")
        if type(self.uploads_enabled) is not bool:
            raise ValueError("API_UPLOADS_ENABLED must be true or false")
        if not isinstance(self.workspace_dir, Path) or not self.workspace_dir.is_absolute():
            raise ValueError("QUANT_RAG_WORKSPACE_DIR must resolve to an absolute path")
        for origin in self.cors_origins:
            parsed = urlsplit(origin)
            # Accessing port also rejects malformed or out-of-range port numbers.
            _ = parsed.port
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username
                or parsed.password
                or parsed.path
                or parsed.query
                or parsed.fragment
                or "*" in origin
            ):
                raise ValueError("API_CORS_ORIGINS must contain exact HTTP(S) origins")

    @classmethod
    def load(cls, root: Path = PROJECT_ROOT) -> APISettings:
        """Load the local dotenv without overriding deployment environment variables."""
        load_dotenv(root / ".env", override=False)
        workspace_value = os.getenv("QUANT_RAG_WORKSPACE_DIR", ".workspace").strip()
        if not workspace_value:
            raise ValueError("QUANT_RAG_WORKSPACE_DIR must be a nonempty path")
        workspace_dir = Path(workspace_value).expanduser()
        if not workspace_dir.is_absolute():
            workspace_dir = root / workspace_dir
        return cls(
            token=os.getenv("API_TOKEN", ""),
            cors_origins=tuple(
                item.strip().rstrip("/")
                for item in os.getenv("API_CORS_ORIGINS", "").split(",")
                if item.strip()
            ),
            max_concurrent_queries=int(os.getenv("API_MAX_CONCURRENT_QUERIES", "1")),
            max_body_bytes=int(os.getenv("API_MAX_BODY_BYTES", "32768")),
            query_timeout_seconds=float(os.getenv("API_QUERY_TIMEOUT_SECONDS", "240")),
            allow_subprocess=_boolean_setting(
                os.getenv("API_ALLOW_SUBPROCESS", "false"), "API_ALLOW_SUBPROCESS"
            ),
            uploads_enabled=_boolean_setting(
                os.getenv("API_UPLOADS_ENABLED", "true"), "API_UPLOADS_ENABLED"
            ),
            workspace_dir=workspace_dir.resolve(),
        )
