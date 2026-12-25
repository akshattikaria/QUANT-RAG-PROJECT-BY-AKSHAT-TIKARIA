"""Authenticated asynchronous HTTP boundary for the synchronous Quant-RAG agent.

Blocking retrieval, model calls and REPL execution run in bounded worker threads.
Cancelled or expired HTTP requests retain their capacity until the real work
finishes; admitting new work never creates an unbounded background queue.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import secrets
import shutil

# Fixed Docker readiness probe; no user script or shell command is accepted.
import subprocess  # nosec B404
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Any, Literal, Protocol, Self
from uuid import uuid4

import anyio
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agent import AgentError, AnalysisDeclined, AnalysisResult, QuantAgent
from api_config import APISettings
from config import Settings, create_llm, create_reviewer_llm
from main import create_sandbox
from retriever import RetrievalError, SchemaRetriever
from reviewer import ReviewerAgent, ReviewRecord
from uploads import MAX_UPLOAD_BYTES, UploadBusy, UploadError, UploadLimitError, UploadStore

LOGGER = logging.getLogger(__name__)
BEARER_AUTH = HTTPBearer(auto_error=False)
type NumericValue = int | float | list[NumericValue] | dict[str, NumericValue]


class QueryRequest(BaseModel):
    """A bounded natural-language quantitative question, never executable code."""

    model_config = ConfigDict(extra="forbid", strict=True)
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]


class ReviewFindingResponse(BaseModel):
    """One bounded quantitative issue identified by the independent reviewer."""

    model_config = ConfigDict(extra="forbid", strict=True)
    category: Literal["lookahead_bias", "rolling_window", "data_leakage", "other"]
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)]


class ReviewResponse(BaseModel):
    """A review decision tied to one exact generated program, before execution."""

    model_config = ConfigDict(extra="forbid", strict=True)
    attempt: Annotated[int, Field(ge=1, le=10)]
    code_sha256: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
    decision: Literal["approved", "revision_required", "error"]
    critique: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]
    findings: Annotated[list[ReviewFindingResponse], Field(max_length=8)]

    @model_validator(mode="after")
    def consistent_decision(self) -> Self:
        """Never describe unresolved findings as an approved calculation."""
        if (self.decision == "revision_required") != bool(self.findings):
            raise ValueError("Review findings must agree with the review decision")
        return self


def _review_payload(records: tuple[ReviewRecord, ...]) -> list[dict[str, Any]]:
    """Validate and allowlist audit data before exposing an agent result or failure."""
    if len(records) > 10:
        raise ValueError("Review audit exceeds the attempt limit")
    reviews: list[dict[str, Any]] = []
    previous_attempt = 0
    for record in records:
        payload = asdict(record)
        payload["findings"] = list(payload["findings"])
        validated = ReviewResponse.model_validate(payload)
        if validated.attempt <= previous_attempt:
            raise ValueError("Review audit attempts must be strictly increasing")
        previous_attempt = validated.attempt
        reviews.append(validated.model_dump())
    return reviews


class QueryResponse(BaseModel):
    """Executed numerical result, complete program, and verified source provenance."""

    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    request_id: str
    query: str
    answer: str
    value: NumericValue
    unit: str
    as_of: str
    attempts: Annotated[int, Field(ge=1, le=10)]
    code: str
    sources: list[dict[str, Any]]
    reviews: Annotated[list[ReviewResponse], Field(max_length=10)]

    @model_validator(mode="after")
    def reviewed_program(self) -> Self:
        """Bind any review history to approval of the final, exact source code.

        The reviewer is optional, so an empty list means that no review ran.
        """
        if not self.reviews:
            return self
        attempts = [review.attempt for review in self.reviews]
        final = self.reviews[-1]
        if (
            attempts != sorted(set(attempts))
            or final.attempt != self.attempts
            or final.decision != "approved"
            or any(review.decision == "error" for review in self.reviews)
            or final.code_sha256 != hashlib.sha256(self.code.encode("utf-8")).hexdigest()
        ):
            raise ValueError("A reviewed result requires approval of its final program")
        return self


class ErrorDetail(BaseModel):
    """Sanitized error information shared with the authenticated client."""

    code: str
    message: str
    request_id: str


class AnalysisErrorResponse(BaseModel):
    """Failed analyses may retain reviews even when no numerical answer was produced."""

    error: ErrorDetail
    reviews: Annotated[list[ReviewResponse], Field(max_length=10)] | None = None


class Dataset(BaseModel):
    """Safe public metadata for an actual verified Parquet artifact."""

    ticker: str
    kind: Literal["prices", "financials", "custom"]
    filename: str
    rows: int
    date_start: str | None = None
    date_end: str | None = None
    fetched_at: str
    display_name: str | None = None
    upload_id: str | None = None


class DatasetResponse(BaseModel):
    """Verified available datasets; readiness concerns data and index availability."""

    datasets: list[Dataset]
    ready: bool


class ColumnReading(BaseModel):
    """How one uploaded column was read, with at most one short sample cell."""

    name: str
    type: Literal["number", "percent", "date", "yes/no", "text"]
    note: str | None = None


class UploadResponse(BaseModel):
    """Published dataset metadata; raw rows and storage paths are never returned."""

    dataset: Dataset
    columns: list[ColumnReading]
    warnings: list[str]
    ready: Literal[True]


class Readiness(BaseModel):
    """Actionable configuration status without secret or filesystem disclosure."""

    status: Literal["ready", "not_ready"]
    detail: str


class ServiceUnavailable(RuntimeError):
    """A sanitized operator-actionable service precondition is not satisfied."""


class QueryService(Protocol):
    """Injectable blocking service boundary for HTTP-independent testing."""

    def answer(self, query: str) -> AnalysisResult:
        """Run the agent and return its executed result."""
        ...

    def datasets(self) -> list[Dataset]:
        """List checksum-verified dataset metadata."""
        ...

    def readiness(self) -> Readiness:
        """Check local prerequisites without querying a remote language model."""
        ...

    def upload(self, filename: str, content: bytes) -> dict[str, Any]:
        """Convert and atomically publish an authenticated custom-data upload."""
        ...


class AgentService:
    """Construct isolated per-request agents over operator-managed financial data."""

    def __init__(self, api_settings: APISettings) -> None:
        """Store service policy; runtime artifacts are checked for each request."""
        self.api_settings = api_settings

    def _base_settings(self) -> Settings:
        try:
            return Settings.load()
        except (OSError, ValueError) as exc:
            raise ServiceUnavailable(
                "Agent configuration is invalid; contact the operator."
            ) from exc

    def _settings(self) -> Settings:
        """Pin one immutable dataset/index version for this entire operation."""
        try:
            return UploadStore(
                self._base_settings(), self.api_settings.workspace_dir
            ).snapshot_settings()
        except (OSError, UploadError) as exc:
            raise ServiceUnavailable(
                "The uploaded-data workspace is unavailable; contact the operator."
            ) from exc

    def upload(self, filename: str, content: bytes) -> dict[str, Any]:
        """Publish custom data without requiring a model key or existing Yahoo files."""
        if not self.api_settings.uploads_enabled:
            raise ServiceUnavailable("File uploads are disabled for this workspace.")
        try:
            return UploadStore(self._base_settings(), self.api_settings.workspace_dir).add_upload(
                filename, content
            )
        except OSError as exc:
            raise ServiceUnavailable(
                "Upload storage is unavailable. The operator must configure a writable workspace."
            ) from exc

    def _retriever(self, settings: Settings) -> SchemaRetriever:
        try:
            return SchemaRetriever.load(settings.data_dir, settings.index_dir)
        except (OSError, ValueError, RuntimeError) as exc:
            raise ServiceUnavailable(
                "Financial data or schema index is unavailable. "
                "The operator must ingest and index data."
            ) from exc

    def _check_execution(self, settings: Settings) -> None:
        if not settings.use_docker_sandbox:
            if not self.api_settings.allow_subprocess:
                raise ServiceUnavailable(
                    "Local subprocess execution requires explicit API_ALLOW_SUBPROCESS=true "
                    "for trusted, single-tenant use."
                )
            return
        executable = shutil.which("docker")
        if executable is None:
            raise ServiceUnavailable("The configured Docker sandbox is unavailable.")
        try:
            # The executable is resolved and the image comes from operator configuration.
            subprocess.run(  # nosec B603
                [executable, "image", "inspect", settings.sandbox_image],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ServiceUnavailable("The Docker sandbox image or daemon is unavailable.") from exc

    @staticmethod
    def _check_model() -> None:
        key = os.getenv("GOOGLE_API_KEY", "").strip()
        if not key or key.lower() in {"dummy", "your-key-here", "replace-me"}:
            raise ServiceUnavailable(
                "Gemini is not configured. The operator must set GOOGLE_API_KEY."
            )

    def readiness(self) -> Readiness:
        """Check model configuration, source integrity and execution availability."""
        try:
            settings = self._settings()
            self._check_model()
            self._check_execution(settings)
            self._retriever(settings)
        except ServiceUnavailable as exc:
            return Readiness(status="not_ready", detail=str(exc))
        return Readiness(
            status="ready", detail="Model configuration, data and execution are ready."
        )

    def datasets(self) -> list[Dataset]:
        """Derive the catalog from verified retrieval context, never untrusted raw JSON."""
        retriever = self._retriever(self._settings())
        documents = retriever.retrieve("available financial schemas", k=128)
        return sorted(
            [
                Dataset(
                    ticker=doc.metadata["ticker"],
                    kind=doc.metadata["kind"],
                    filename=doc.metadata["file"],
                    rows=doc.metadata["rows"],
                    date_start=doc.metadata.get("date_start"),
                    date_end=doc.metadata.get("date_end"),
                    fetched_at=doc.metadata["fetched_at"],
                    display_name=doc.metadata.get("display_name"),
                    upload_id=doc.metadata.get("upload_id"),
                )
                for doc in documents
            ],
            key=lambda dataset: (dataset.ticker, dataset.kind),
        )

    def answer(self, query: str) -> AnalysisResult:
        """Execute through the same agent and explicitly selected backend as the CLI."""
        settings = self._settings()
        self._check_model()
        self._check_execution(settings)
        retriever = self._retriever(settings)
        return QuantAgent(
            create_llm(settings),
            retriever,
            create_sandbox(settings),
            settings.max_attempts,
            reviewer=ReviewerAgent(create_reviewer_llm(settings))
            if settings.use_reviewer
            else None,
        ).answer(query)


class APIError(Exception):
    """An intentionally public error with a stable machine-readable code."""

    def __init__(
        self, status: int, code: str, message: str, *, reviews: list[dict[str, Any]] | None = None
    ) -> None:
        """Capture a public message; only a reviewed decline carries program text."""
        self.status = status
        self.code = code
        self.message = message
        self.reviews = reviews


def _error_response(
    status: int,
    code: str,
    message: str,
    request_id: str,
    *,
    reviews: list[dict[str, Any]] | None = None,
) -> JSONResponse:
    """Produce one error envelope for middleware and route failures."""
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else {}
    if status == 429:
        headers["Retry-After"] = "5"
    content: dict[str, Any] = {
        "error": {"code": code, "message": message, "request_id": request_id}
    }
    if reviews is not None:
        content["reviews"] = reviews
    return JSONResponse(
        status_code=status,
        content=content,
        headers=headers,
    )


class RequestBoundary:
    """Bound streamed request bodies before JSON parsing and correlate safe logs."""

    def __init__(self, app: ASGIApp, max_body_bytes: int, token: str) -> None:
        """Configure a fixed per-request byte limit."""
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.token = token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Validate actual bytes, regardless of Content-Length supplied by the client."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        started = time.monotonic()
        response_started = False

        async def response_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                message.setdefault("headers", []).extend(
                    [
                        (b"x-request-id", request_id.encode()),
                        (b"cache-control", b"no-store"),
                        (b"x-content-type-options", b"nosniff"),
                    ]
                )
                LOGGER.info(
                    "HTTP request completed request_id=%s method=%s status=%s duration_ms=%d",
                    request_id,
                    scope["method"],
                    message["status"],
                    round((time.monotonic() - started) * 1000),
                )
            await send(message)

        async def call_application(bounded_receive: Receive) -> None:
            """Keep internal failures inside this boundary so security headers survive."""
            try:
                await self.app(scope, bounded_receive, response_send)
            except Exception as exc:
                if response_started:
                    raise
                LOGGER.error(
                    "HTTP request failed request_id=%s error_type=%s",
                    request_id,
                    type(exc).__name__,
                )
                response = _error_response(
                    500,
                    "internal_error",
                    "Analysis service encountered an unexpected error.",
                    request_id,
                )
                await response(scope, bounded_receive, response_send)

        if scope["method"] in {"POST", "PUT", "PATCH"}:
            upload_request = scope["path"].rstrip("/") == "/v1/uploads"
            body_limit = MAX_UPLOAD_BYTES + 65_536 if upload_request else self.max_body_bytes
            # Reject unauthorized uploads before buffering or parsing any file bytes.
            if upload_request:
                authorization = next(
                    (value for name, value in scope["headers"] if name.lower() == b"authorization"),
                    b"",
                )
                scheme, _, credential = authorization.partition(b" ")
                if not self.token:
                    response = _error_response(
                        503,
                        "service_unavailable",
                        "Service authentication is not configured.",
                        request_id,
                    )
                    await response(scope, receive, response_send)
                    return
                if scheme.lower() != b"bearer" or not secrets.compare_digest(
                    credential, self.token.encode()
                ):
                    response = _error_response(
                        401, "unauthorized", "A valid bearer token is required.", request_id
                    )
                    await response(scope, receive, response_send)
                    return
            body = bytearray()
            for name, value in scope["headers"]:
                if name.lower() == b"content-length":
                    try:
                        length = int(value)
                        if length < 0:
                            raise ValueError("negative length")
                    except ValueError:
                        response = _error_response(
                            400, "invalid_request", "Invalid request length.", request_id
                        )
                        await response(scope, receive, response_send)
                        return
                    if length > body_limit:
                        response = _error_response(
                            413,
                            "body_too_large",
                            "Request body exceeds the service limit.",
                            request_id,
                        )
                        await response(scope, receive, response_send)
                        return
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                body.extend(message.get("body", b""))
                if len(body) > body_limit:
                    response = _error_response(
                        413, "body_too_large", "Request body exceeds the service limit.", request_id
                    )
                    await response(scope, receive, response_send)
                    return
                if not message.get("more_body", False):
                    break
            delivered = False

            async def bounded_receive() -> Message:
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return await receive()

            await call_application(bounded_receive)
        else:
            await call_application(receive)


def create_app(
    *, service: QueryService | None = None, api_settings: APISettings | None = None
) -> FastAPI:
    """Build a service with injectable blocking logic and bounded admission control."""
    configuration_error = False
    if api_settings is None:
        try:
            api_settings = APISettings.load()
        except (OSError, ValueError):
            LOGGER.error("HTTP service configuration is invalid")
            api_settings = APISettings()
            configuration_error = True
    settings = api_settings
    query_service = service or AgentService(settings)
    pending: set[asyncio.Task[Any]] = set()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """Drain admitted work during the server's configured graceful shutdown period."""
        yield
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    application = FastAPI(
        title="Quant-RAG API",
        version="0.3.0",
        description="Authenticated quantitative analysis over verified financial Parquet data.",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        # The HTTP boundary emits allowlisted operational logs. Native telemetry
        # can include exception text and request input, which must stay private.
        telemetry={
            "tracing": False,
            "metrics": False,
            "logs": False,
            "operation_spans": False,
            "auto_configure": False,
        },
    )
    application.add_middleware(
        RequestBoundary,
        max_body_bytes=settings.max_body_bytes,
        token="" if configuration_error else settings.token,
    )
    if settings.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type"],
            expose_headers=["X-Request-ID", "Retry-After"],
            allow_credentials=False,
        )

    async def require_auth(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(BEARER_AUTH)],
    ) -> None:
        if configuration_error or not settings.token:
            raise APIError(503, "service_unavailable", "Service authentication is not configured.")
        if credentials is None or not secrets.compare_digest(
            credentials.credentials.encode(), settings.token.encode()
        ):
            raise APIError(401, "unauthorized", "A valid bearer token is required.")

    @application.exception_handler(APIError)
    async def api_error(request: Request, exc: APIError) -> JSONResponse:
        return _error_response(
            exc.status, exc.code, exc.message, request.state.request_id, reviews=exc.reviews
        )

    @application.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error_response(
            422,
            "invalid_query",
            "Provide only a query containing 1 to 8000 characters.",
            request.state.request_id,
        )

    @application.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error_response(
            exc.status_code, "http_error", "Request could not be handled.", request.state.request_id
        )

    @application.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        LOGGER.error(
            "HTTP request failed request_id=%s error_type=%s",
            request.state.request_id,
            type(exc).__name__,
        )
        return _error_response(
            500,
            "internal_error",
            "Analysis service encountered an unexpected error.",
            request.state.request_id,
        )

    @application.get("/healthz")
    async def health() -> dict[str, str]:
        """Report process liveness without requiring data, credentials or paid API calls."""
        return {"status": "ok"}

    @application.get("/openapi.json", dependencies=[Depends(require_auth)], include_in_schema=False)
    async def openapi_schema() -> JSONResponse:
        """Expose the machine-readable API contract only to authenticated clients."""
        return JSONResponse(application.openapi())

    @application.get("/readyz", response_model=Readiness, dependencies=[Depends(require_auth)])
    async def ready() -> Readiness | JSONResponse:
        """Check configuration, data and sandbox readiness off the event loop."""
        status = await anyio.to_thread.run_sync(query_service.readiness)
        if status.status != "ready":
            return JSONResponse(status_code=503, content=status.model_dump())
        return status

    @application.get(
        "/v1/datasets", response_model=DatasetResponse, dependencies=[Depends(require_auth)]
    )
    async def datasets() -> DatasetResponse:
        """List datasets from checksum-verified schema context."""
        try:
            result = await anyio.to_thread.run_sync(query_service.datasets)
        except (ServiceUnavailable, RetrievalError):
            raise APIError(
                503,
                "data_unavailable",
                "Verified financial data is unavailable. The operator must ingest and index data.",
            ) from None
        return DatasetResponse(datasets=result, ready=True)

    async def run_operation[T](operation: Callable[[], T], name: str) -> T:
        """Share bounded capacity across analysis and parse/index publication work."""
        if len(pending) >= settings.max_concurrent_queries:
            raise APIError(429, "capacity_exceeded", "Workspace capacity is busy. Retry shortly.")

        async def work() -> T:
            return await anyio.to_thread.run_sync(operation)

        task = asyncio.create_task(work())
        pending.add(task)

        def complete(completed: asyncio.Task[T]) -> None:
            pending.discard(completed)
            if not completed.cancelled():
                completed.exception()  # Retrieve failures even after an HTTP timeout/disconnect.

        task.add_done_callback(complete)
        try:
            return await asyncio.wait_for(
                asyncio.shield(task), timeout=settings.query_timeout_seconds
            )
        except TimeoutError:
            raise APIError(
                504,
                f"{name}_timeout",
                "The operation exceeded the HTTP deadline. "
                "Capacity remains reserved until cleanup finishes.",
            ) from None

    @application.post(
        "/v1/queries",
        response_model=QueryResponse,
        dependencies=[Depends(require_auth)],
        responses={422: {"model": AnalysisErrorResponse}},
    )
    async def query(payload: QueryRequest, request: Request) -> QueryResponse:
        """Run generation, sandbox execution and repair without blocking the event loop."""
        try:
            result = await run_operation(lambda: query_service.answer(payload.query), "analysis")
        except ServiceUnavailable as exc:
            raise APIError(503, "service_unavailable", str(exc)) from None
        except AnalysisDeclined as exc:
            # Bounded, reviewed program output with the same trust as an answer's text.
            raise APIError(
                422, "analysis_declined", exc.reason, reviews=_review_payload(exc.reviews)
            ) from None
        except AgentError as exc:
            raise APIError(
                422,
                "analysis_failed",
                "No verified numerical result was produced. "
                "Check the question and available dataset coverage.",
                reviews=_review_payload(exc.reviews),
            ) from None
        response = result.to_dict()
        response["sources"] = list(result.sources)
        response["reviews"] = _review_payload(result.reviews)
        return QueryResponse(request_id=request.state.request_id, **response)

    @application.post(
        "/v1/uploads",
        response_model=UploadResponse,
        status_code=201,
        dependencies=[Depends(require_auth)],
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "required": ["file"],
                            "additionalProperties": False,
                            "properties": {"file": {"type": "string", "format": "binary"}},
                        }
                    }
                },
            }
        },
    )
    async def upload(request: Request) -> UploadResponse:
        """Accept one bounded CSV/Excel file and publish a verified Parquet/index snapshot."""
        if not settings.uploads_enabled:
            raise APIError(503, "uploads_disabled", "File uploads are disabled for this workspace.")
        if len(pending) >= settings.max_concurrent_queries:
            raise APIError(429, "capacity_exceeded", "Workspace capacity is busy. Retry shortly.")
        content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
        if content_type != "multipart/form-data":
            raise APIError(
                415, "invalid_upload", "Upload one CSV or Excel file as multipart form data."
            )
        try:
            async with request.form(
                max_files=1, max_fields=0, max_part_size=MAX_UPLOAD_BYTES
            ) as form:
                entries = list(form.multi_items())
                if (
                    len(entries) != 1
                    or entries[0][0] != "file"
                    or not isinstance(entries[0][1], UploadFile)
                    or not entries[0][1].filename
                ):
                    raise APIError(
                        422, "invalid_upload", "Provide exactly one file in the file field."
                    )
                file = entries[0][1]
                filename = file.filename
                if filename is None:
                    raise APIError(422, "invalid_upload", "A filename is required.")
                content = await file.read(MAX_UPLOAD_BYTES + 1)
                if len(content) > MAX_UPLOAD_BYTES:
                    raise APIError(413, "upload_too_large", "Files must be no larger than 4 MiB.")
        except (StarletteHTTPException, ValueError):
            raise APIError(
                422, "invalid_upload", "Provide exactly one valid multipart file upload."
            ) from None
        try:
            result = await run_operation(lambda: query_service.upload(filename, content), "upload")
        except UploadBusy as exc:
            raise APIError(409, "upload_conflict", str(exc)) from None
        except UploadLimitError as exc:
            raise APIError(413, "upload_limit", str(exc)) from None
        except UploadError as exc:
            raise APIError(422, "invalid_upload", str(exc)) from None
        except ServiceUnavailable as exc:
            raise APIError(503, "storage_unavailable", str(exc)) from None
        return UploadResponse(**result)

    return application


app = create_app()
