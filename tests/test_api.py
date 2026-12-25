"""HTTP contracts tested without credentials, Yahoo access, or paid model calls."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import api
from agent import AgentError, AnalysisDeclined, AnalysisResult
from api import AgentService, Dataset, Readiness, ServiceUnavailable, create_app
from api_config import APISettings
from config import Settings
from retriever import SchemaRetriever
from reviewer import ReviewFinding, ReviewRecord
from uploads import MAX_UPLOAD_BYTES, UploadBusy, UploadError, UploadLimitError

TOKEN = "synthetic-api-token-for-http-tests-only"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def approved_review(code: str, attempt: int = 1) -> ReviewRecord:
    """Bind a scripted approval to the exact synthetic program used by a test."""
    return ReviewRecord(
        attempt=attempt,
        code_sha256=hashlib.sha256(code.encode("utf-8")).hexdigest(),
        decision="approved",
        critique="The synthetic calculation uses the requested observations and window.",
        findings=(),
    )


def reviewer_response(*, approved: bool = True) -> str:
    """Model protocol fixtures test orchestration, not a model's financial expertise."""
    return json.dumps(
        {
            "approved": approved,
            "critique": "The requested mean uses all rows."
            if approved
            else "A one-observation rolling window is not the requested all-row mean.",
            "findings": []
            if approved
            else [
                {
                    "category": "rolling_window",
                    "message": "Use the mean of all available Revenue rows, not rolling(1).",
                }
            ],
        }
    )


def fixture_result(query: str) -> AnalysisResult:
    """Return a protocol fixture, never a market-data demonstration."""
    return AnalysisResult(
        query=query,
        answer="Synthetic protocol fixture mean",
        value={"sample": [1.0, 2.5]},
        unit="USD",
        as_of="2000-01-03",
        attempts=2,
        code="print('synthetic protocol fixture')",
        sources=({"file": "TEST_prices.parquet", "ticker": "TEST", "kind": "prices"},),
        reviews=(approved_review("print('synthetic protocol fixture')", 2),),
    )


@dataclass
class FixtureService:
    """Inject predictable blocking behavior behind the real HTTP boundary."""

    error: Exception | None = None
    data_error: Exception | None = None
    ready: bool = True
    calls: list[str] = field(default_factory=list)
    upload_calls: list[tuple[str, bytes]] = field(default_factory=list)
    block: bool = False
    entered: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)

    def answer(self, query: str) -> AnalysisResult:
        self.calls.append(query)
        self.entered.set()
        try:
            if self.block and not self.release.wait(timeout=5):
                raise RuntimeError("Test did not release its worker")
            if self.error:
                raise self.error
            return fixture_result(query)
        finally:
            self.finished.set()

    def datasets(self) -> list[Dataset]:
        if self.data_error:
            raise self.data_error
        return [
            Dataset(
                ticker="TEST",
                kind="prices",
                filename="TEST_prices.parquet",
                rows=3,
                date_start="2000-01-01",
                date_end="2000-01-03",
                fetched_at="2000-01-04T00:00:00Z",
            )
        ]

    def readiness(self) -> Readiness:
        return Readiness(
            status="ready" if self.ready else "not_ready",
            detail="Ready." if self.ready else "Operator must configure data.",
        )

    def upload(self, filename: str, content: bytes) -> dict[str, Any]:
        self.upload_calls.append((filename, content))
        self.entered.set()
        try:
            if self.block and not self.release.wait(timeout=5):
                raise RuntimeError("Test did not release its upload worker")
            if self.error:
                raise self.error
            return {
                "dataset": {
                    "ticker": "U123456789ABCDE",
                    "kind": "custom",
                    "filename": "upload_protocol_fixture.parquet",
                    "rows": 3,
                    "date_start": "2000-01-01",
                    "date_end": "2000-01-03",
                    "fetched_at": "2000-01-04T00:00:00Z",
                    "display_name": filename,
                    "upload_id": "protocol-fixture",
                },
                "columns": [{"name": "Revenue", "type": "number", "note": None}],
                "warnings": [],
                "ready": True,
            }
        finally:
            self.finished.set()


@pytest.fixture
def anyio_backend() -> str:
    """FastAPI admission control intentionally uses one asyncio event loop."""
    return "asyncio"


def client_for(service: FixtureService | None = None, **settings: Any) -> TestClient:
    """Construct an isolated ASGI client with explicit synthetic authentication."""
    return TestClient(
        create_app(
            service=service or FixtureService(), api_settings=APISettings(token=TOKEN, **settings)
        )
    )


def test_health_survives_missing_authentication_configuration() -> None:
    app = create_app(service=FixtureService(), api_settings=APISettings())
    with TestClient(app) as client:
        response = client.get("/healthz")
        assert response.json() == {"status": "ok"}
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-content-type-options"] == "nosniff"
        assert len(response.headers["x-request-id"]) == 32
        assert client.post("/v1/queries", json={"query": "TEST average"}).status_code == 503


@pytest.mark.parametrize("path", ["/readyz", "/v1/datasets", "/openapi.json"])
def test_private_routes_require_authentication(path: str) -> None:
    with client_for() as client:
        response = client.get(path)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json()["error"]["code"] == "unauthorized"
    assert response.json()["error"]["request_id"] == response.headers["x-request-id"]


@pytest.mark.parametrize("authorization", ["", "Basic abc", "Bearer invalid", "Bearer"])
def test_query_authentication_never_reaches_the_agent(authorization: str) -> None:
    service = FixtureService()
    with client_for(service) as client:
        response = client.post(
            "/v1/queries",
            json={"query": "TEST average"},
            headers={"Authorization": authorization},
        )
    assert response.status_code == 401
    assert not service.calls


def test_query_returns_executed_program_numeric_result_and_provenance() -> None:
    service = FixtureService()
    with client_for(service) as client:
        response = client.post(
            "/v1/queries",
            json={"query": "  TEST average  "},
            headers={**AUTH, "X-Request-ID": "untrusted-caller-id"},
        )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["query"] == "TEST average"
    assert payload["value"] == {"sample": [1.0, 2.5]}
    assert payload["code"] == fixture_result("").code
    assert payload["sources"][0]["file"] == "TEST_prices.parquet"
    assert payload["attempts"] == 2
    assert payload["reviews"][0]["decision"] == "approved"
    assert (
        payload["reviews"][0]["code_sha256"]
        == hashlib.sha256(payload["code"].encode("utf-8")).hexdigest()
    )
    assert payload["request_id"] == response.headers["x-request-id"]
    assert payload["request_id"] != "untrusted-caller-id"
    assert service.calls == ["TEST average"]


def test_failed_analysis_retains_critique_without_exposing_private_diagnostics(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rejected = ReviewRecord(
        attempt=1,
        code_sha256="a" * 64,
        decision="revision_required",
        critique="The signal uses future prices before they would be available.",
        findings=(
            ReviewFinding(
                category="lookahead_bias",
                message="Replace the negative shift with observations available at signal time.",
            ),
        ),
    )
    failure = AgentError("synthetic-private-review-diagnostic", reviews=(rejected,))
    with caplog.at_level(logging.INFO), client_for(FixtureService(error=failure)) as client:
        response = client.post("/v1/queries", json={"query": "TEST signal"}, headers=AUTH)
    assert response.status_code == 422
    payload = response.json()
    assert payload["error"]["code"] == "analysis_failed"
    assert payload["reviews"][0]["critique"] == rejected.critique
    assert payload["reviews"][0]["findings"][0]["category"] == "lookahead_bias"
    assert "synthetic-private-review-diagnostic" not in response.text + caplog.text
    assert rejected.critique not in caplog.text
    assert "value" not in payload


@pytest.mark.parametrize(
    "change",
    [
        {"reviews": None},
        {"attempts": 3},
        {"code": "print('a different, unreviewed program')"},
        {"reviews": [{"attempt": 2, "code_sha256": "a" * 64}]},
    ],
)
def test_success_contract_rejects_missing_or_unbound_review(change: dict[str, Any]) -> None:
    payload = fixture_result("TEST").to_dict()
    payload["sources"] = list(payload["sources"])
    payload["reviews"] = api._review_payload(fixture_result("TEST").reviews)
    payload.update(change)
    with pytest.raises(ValueError):
        api.QueryResponse.model_validate({"request_id": "synthetic", **payload})


def test_success_without_the_optional_reviewer_has_an_empty_review_list() -> None:
    payload = fixture_result("TEST").to_dict()
    payload.update(sources=list(payload["sources"]), reviews=[])
    response = api.QueryResponse.model_validate({"request_id": "synthetic", **payload})
    assert response.reviews == []


def test_review_contract_rejects_false_approval_and_out_of_order_audit() -> None:
    review = asdict(approved_review("print(1)"))
    review["findings"] = [{"category": "data_leakage", "message": "A future value is used."}]
    with pytest.raises(ValueError, match="findings"):
        api.ReviewResponse.model_validate(review)
    with pytest.raises(ValueError, match="increasing"):
        api._review_payload((approved_review("print(1)", 2), approved_review("print(2)", 1)))


def test_success_cannot_follow_a_failed_review() -> None:
    """Review errors terminate the workflow; later approval cannot erase the failure."""
    result = fixture_result("TEST")
    payload = result.to_dict()
    payload["sources"] = list(result.sources)
    payload["reviews"] = [
        {
            "attempt": 1,
            "code_sha256": "a" * 64,
            "decision": "error",
            "critique": "Review unavailable; this program was not executed.",
            "findings": [],
        },
        *api._review_payload(result.reviews),
    ]
    with pytest.raises(ValueError, match="approval"):
        api.QueryResponse.model_validate({"request_id": "synthetic", **payload})


def test_private_openapi_describes_review_audit_on_success_and_failure() -> None:
    with client_for() as client:
        schema = client.get("/openapi.json", headers=AUTH).json()
    assert "reviews" in schema["components"]["schemas"]["QueryResponse"]["required"]
    assert "reviews" in schema["components"]["schemas"]["AnalysisErrorResponse"]["properties"]
    assert "422" in schema["paths"]["/v1/queries"]["post"]["responses"]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": ""},
        {"query": " \n "},
        {"query": 42},
        {"query": "x" * 8001},
        {"query": "TEST", "code": "print('must not execute')"},
        ["TEST"],
    ],
)
def test_invalid_input_is_rejected_without_reflecting_it(body: Any) -> None:
    service = FixtureService()
    with client_for(service) as client:
        response = client.post("/v1/queries", json=body, headers=AUTH)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_query"
    assert "must not execute" not in response.text
    assert not service.calls


def test_invalid_json_and_oversized_body_are_bounded() -> None:
    service = FixtureService()
    with client_for(service, max_body_bytes=1024) as client:
        malformed = client.post(
            "/v1/queries",
            content=b'{"query":secret',
            headers={**AUTH, "Content-Type": "application/json"},
        )
        oversized = client.post("/v1/queries", content=b"x" * 1025, headers=AUTH)
        invalid_length = client.post(
            "/v1/queries", content=b"{}", headers={**AUTH, "Content-Length": "-1"}
        )
    assert malformed.status_code == 422
    assert "secret" not in malformed.text
    assert oversized.status_code == 413
    assert oversized.json()["error"]["code"] == "body_too_large"
    assert invalid_length.status_code == 400
    assert not service.calls


@pytest.mark.anyio
async def test_chunked_body_is_bounded_without_content_length() -> None:
    async def chunks() -> AsyncIterator[bytes]:
        yield b"x" * 700
        yield b"y" * 700

    service = FixtureService()
    app = create_app(service=service, api_settings=APISettings(token=TOKEN, max_body_bytes=1024))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        response = await client.post("/v1/queries", content=chunks(), headers=AUTH)
    assert response.status_code == 413
    assert not service.calls


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (AgentError("synthetic-private-secret"), 422, "analysis_failed"),
        (RuntimeError("synthetic-private-secret"), 500, "internal_error"),
        (ServiceUnavailable("Operator must configure data."), 503, "service_unavailable"),
    ],
)
def test_agent_failures_are_sanitized(
    error: Exception, status: int, code: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO), client_for(FixtureService(error=error)) as client:
        response = client.post("/v1/queries", json={"query": "private-user-question"}, headers=AUTH)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-request-id"] == response.json()["error"]["request_id"]
    assert "synthetic-private-secret" not in response.text + caplog.text
    assert "private-user-question" not in caplog.text
    assert TOKEN not in caplog.text


def test_dataset_catalog_readiness_and_schema_are_authenticated() -> None:
    service = FixtureService()
    with client_for(service) as client:
        catalog = client.get("/v1/datasets", headers=AUTH)
        ready = client.get("/readyz", headers=AUTH)
        schema = client.get("/openapi.json", headers=AUTH)
        service.ready = False
        not_ready = client.get("/readyz", headers=AUTH)
        service.data_error = ServiceUnavailable("private implementation details")
        unavailable = client.get("/v1/datasets", headers=AUTH)
    assert catalog.status_code == 200
    assert catalog.json()["ready"] is True
    assert catalog.json()["datasets"][0]["filename"] == "TEST_prices.parquet"
    assert ready.json()["status"] == "ready"
    assert not_ready.status_code == 503
    assert not_ready.json()["status"] == "not_ready"
    assert unavailable.status_code == 503
    assert "private implementation details" not in unavailable.text
    assert schema.status_code == 200
    operation = schema.json()["paths"]["/v1/queries"]["post"]
    assert operation["security"] == [{"HTTPBearer": []}]


def test_cors_only_allows_explicit_origins() -> None:
    with client_for(cors_origins=("https://research.example",)) as client:
        allowed = client.options(
            "/v1/queries",
            headers={
                "Origin": "https://research.example",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        denied = client.options(
            "/v1/queries",
            headers={
                "Origin": "https://attacker.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        unauthorized = client.get("/readyz", headers={"Origin": "https://research.example"})
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "https://research.example"
    assert denied.status_code == 400
    assert "access-control-allow-origin" not in denied.headers
    assert unauthorized.status_code == 401
    assert unauthorized.headers["access-control-allow-origin"] == "https://research.example"


async def wait_for_event(event: threading.Event) -> None:
    """Await a worker signal without blocking the application event loop."""
    async with asyncio.timeout(3):
        while not event.is_set():
            await asyncio.sleep(0.005)


@pytest.mark.anyio
async def test_slow_query_leaves_health_responsive_and_rejects_queued_work() -> None:
    service = FixtureService(block=True)
    app = create_app(service=service, api_settings=APISettings(token=TOKEN))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as client:
            query = asyncio.create_task(
                client.post("/v1/queries", json={"query": "TEST"}, headers=AUTH)
            )
            try:
                await wait_for_event(service.entered)
                health = await asyncio.wait_for(client.get("/healthz"), timeout=0.5)
                busy = await client.post("/v1/queries", json={"query": "second"}, headers=AUTH)
                assert health.status_code == 200
                assert busy.status_code == 429
                assert busy.headers["retry-after"] == "5"
                assert service.calls == ["TEST"]
            finally:
                service.release.set()
            assert (await query).status_code == 200
            again = await client.post("/v1/queries", json={"query": "after"}, headers=AUTH)
            assert again.status_code == 200


@pytest.mark.anyio
@pytest.mark.parametrize("cancel_request", [False, True])
async def test_timeout_or_cancellation_retains_capacity_until_worker_finishes(
    cancel_request: bool,
) -> None:
    service = FixtureService(block=True)
    app = create_app(
        service=service, api_settings=APISettings(token=TOKEN, query_timeout_seconds=0.05)
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as client:
            query = asyncio.create_task(
                client.post("/v1/queries", json={"query": "TEST"}, headers=AUTH)
            )
            try:
                await wait_for_event(service.entered)
                if cancel_request:
                    query.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await query
                else:
                    response = await query
                    assert response.status_code == 504
                    assert response.json()["error"]["code"] == "analysis_timeout"
                busy = await client.post("/v1/queries", json={"query": "second"}, headers=AUTH)
                assert busy.status_code == 429
                assert service.calls == ["TEST"]
            finally:
                service.release.set()
            await wait_for_event(service.finished)
            # A worker completes before its event-loop callback releases admission.
            for _ in range(100):
                response = await client.post("/v1/queries", json={"query": "after"}, headers=AUTH)
                if response.status_code != 429:
                    break
                await asyncio.sleep(0.005)
            assert response.status_code == 200


@pytest.mark.parametrize(
    "settings",
    [
        {"token": "short"},
        {"token": " " + TOKEN},
        {"max_concurrent_queries": 0},
        {"max_concurrent_queries": True},
        {"max_body_bytes": 12},
        {"query_timeout_seconds": float("nan")},
        {"query_timeout_seconds": float("inf")},
        {"query_timeout_seconds": 0},
        {"cors_origins": ("*",)},
        {"cors_origins": ("https://example.test/path",)},
        {"cors_origins": ("https://example.test:99999",)},
    ],
)
def test_invalid_api_settings_fail_closed(settings: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        APISettings(**settings)


def test_api_settings_dotenv_and_exported_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (
        "API_TOKEN",
        "API_CORS_ORIGINS",
        "API_MAX_CONCURRENT_QUERIES",
        "API_MAX_BODY_BYTES",
        "API_QUERY_TIMEOUT_SECONDS",
        "API_ALLOW_SUBPROCESS",
        "API_UPLOADS_ENABLED",
        "QUANT_RAG_WORKSPACE_DIR",
    ):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    (tmp_path / ".env").write_text(
        f"API_TOKEN={TOKEN}\nAPI_ALLOW_SUBPROCESS=true\nAPI_MAX_CONCURRENT_QUERIES=2\n"
        "API_UPLOADS_ENABLED=false\nQUANT_RAG_WORKSPACE_DIR=private/uploads\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("API_MAX_CONCURRENT_QUERIES", "3")
    settings = APISettings.load(tmp_path)
    assert settings.token == TOKEN
    assert TOKEN not in repr(settings)
    assert settings.max_concurrent_queries == 3
    assert settings.allow_subprocess is True
    assert settings.uploads_enabled is False
    assert settings.workspace_dir == tmp_path / "private/uploads"


def test_service_requires_explicit_subprocess_permission(tmp_path: Path) -> None:
    settings = Settings(
        tmp_path, tmp_path / "index", "test", "image", 2, 20, use_docker_sandbox=False
    )
    with pytest.raises(ServiceUnavailable, match="API_ALLOW_SUBPROCESS"):
        AgentService(APISettings(token=TOKEN))._check_execution(settings)
    AgentService(APISettings(token=TOKEN, allow_subprocess=True))._check_execution(settings)


@pytest.mark.parametrize("use_reviewer", [False, True])
def test_real_http_agent_repairs_script_and_executes_typed_parquet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_reviewer: bool
) -> None:
    """Exercise HTTP -> retrieval -> scripted LLM -> actual REPL, with synthetic rows."""
    data, index = tmp_path / "data", tmp_path / "index"
    data.mkdir()
    schema = pa.schema(
        [
            pa.field("Date", pa.timestamp("ns"), nullable=False),
            pa.field("Close", pa.float64(), nullable=False),
        ]
    )
    table = pa.Table.from_pydict(
        {
            "Date": [datetime(2000, 1, day) for day in (1, 2, 3)],
            "Close": [1.0, 3.0, 5.0],
        },
        schema=schema,
    )
    filename = "TEST_prices.parquet"
    pq.write_table(table, data / filename)
    entry = {
        "ticker": "TEST",
        "kind": "prices",
        "file": filename,
        "format": "parquet",
        "sha256": hashlib.sha256((data / filename).read_bytes()).hexdigest(),
        "rows": 3,
        "columns": [{"name": f.name, "dtype": str(f.type), "nullable": f.nullable} for f in schema],
        "date_start": "2000-01-01",
        "date_end": "2000-01-03",
        "currency": "USD",
        "description": "Synthetic HTTP integration fixture, never market data",
    }
    (data / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "fetched_at": "2000-01-04T00:00:00Z",
                "datasets": [entry],
            }
        )
    )
    SchemaRetriever.build(data, index)
    settings = Settings(
        data,
        index,
        "scripted-model",
        "unused",
        2,
        20,
        use_docker_sandbox=False,
        use_reviewer=use_reviewer,
    )
    monkeypatch.setattr(api.Settings, "load", lambda: settings)
    monkeypatch.setenv("GOOGLE_API_KEY", "synthetic-not-a-real-model-key")
    monkeypatch.setenv("API_TOKEN", TOKEN)
    script = """frame = pd.read_parquet(DATA_DIR / 'TEST_prices.parquet')
print(json.dumps({'answer': 'Synthetic fixture mean', 'value': float(frame['Close'].mean()),
                  'unit': 'USD', 'as_of': '2000-01-03'}, allow_nan=False))
"""
    monkeypatch.setattr(
        api,
        "create_llm",
        lambda _: FakeListChatModel(
            responses=[
                script.replace("frame['Close']", "frame['missing']"),
                script,
            ]
        ),
    )
    monkeypatch.setattr(
        api,
        "create_reviewer_llm",
        lambda _: (
            FakeListChatModel(responses=[reviewer_response()])
            if use_reviewer
            else pytest.fail("The reviewer is off, so its model must not be created")
        ),
    )
    monkeypatch.setattr(api.shutil, "which", lambda _: pytest.fail("Docker must not be inspected"))
    app = create_app(
        api_settings=APISettings(
            token=TOKEN, allow_subprocess=True, workspace_dir=tmp_path / "workspace"
        )
    )
    with TestClient(app) as client:
        ready = client.get("/readyz", headers=AUTH)
        catalog = client.get("/v1/datasets", headers=AUTH)
        result = client.post(
            "/v1/queries", json={"query": "Calculate TEST mean close"}, headers=AUTH
        )
    assert ready.status_code == 200, ready.text
    assert catalog.json()["datasets"][0]["rows"] == 3
    assert result.status_code == 200, result.text
    assert result.json()["value"] == 3.0
    assert result.json()["attempts"] == 2
    assert result.json()["code"] == script.strip()
    assert result.json()["sources"][0]["sha256"] == entry["sha256"]
    decisions = [review["decision"] for review in result.json()["reviews"]]
    assert decisions == (["approved", "approved"] if use_reviewer else [])


@pytest.mark.anyio
@pytest.mark.parametrize("path", ["/v1/uploads", "/v1/uploads/"])
async def test_upload_authentication_precedes_receiving_file_bytes(path: str) -> None:
    """An unauthenticated client cannot make the service spool a large upload."""
    received = False

    async def body() -> AsyncIterator[bytes]:
        nonlocal received
        received = True
        yield b"untrusted file bytes"

    service = FixtureService()
    app = create_app(service=service, api_settings=APISettings(token=TOKEN))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        response = await client.post(path, content=body())
    assert response.status_code == 401
    assert not received
    assert not service.upload_calls


def test_multipart_upload_returns_published_metadata_and_private_openapi() -> None:
    service = FixtureService()
    content = b"Date,Revenue\n2000-01-01,3\n"
    with client_for(service) as client:
        response = client.post(
            "/v1/uploads", files={"file": ("accounts.csv", content, "text/csv")}, headers=AUTH
        )
        schema = client.get("/openapi.json", headers=AUTH).json()
    assert response.status_code == 201, response.text
    assert response.json()["dataset"]["kind"] == "custom"
    assert response.json()["dataset"]["display_name"] == "accounts.csv"
    assert response.json()["ready"] is True
    assert response.headers["cache-control"] == "no-store"
    assert service.upload_calls == [("accounts.csv", content)]
    operation = schema["paths"]["/v1/uploads"]["post"]
    assert operation["security"] == [{"HTTPBearer": []}]
    assert "multipart/form-data" in operation["requestBody"]["content"]


@pytest.mark.parametrize(
    "files",
    [
        {"other": ("a.csv", b"Value\n1\n")},
        [("file", ("a.csv", b"Value\n1\n")), ("file", ("b.csv", b"Value\n2\n"))],
        [("file", ("a.csv", b"Value\n1\n")), ("ignored", (None, "extra field"))],
    ],
)
def test_multipart_upload_requires_exactly_one_named_file(files: Any) -> None:
    service = FixtureService()
    with client_for(service) as client:
        response = client.post("/v1/uploads", files=files, headers=AUTH)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_upload"
    assert not service.upload_calls


def test_disabled_uploads_and_non_multipart_requests_fail_without_publication() -> None:
    service = FixtureService()
    with client_for(service, uploads_enabled=False) as client:
        disabled = client.post("/v1/uploads", files={"file": ("a.csv", b"A\n1")}, headers=AUTH)
    with client_for(service) as client:
        invalid = client.post("/v1/uploads", json={"file": "a.csv"}, headers=AUTH)
        malformed = client.post(
            "/v1/uploads",
            content=b"not a multipart document",
            headers={**AUTH, "Content-Type": "multipart/form-data"},
        )
    assert disabled.status_code == 503
    assert disabled.json()["error"]["code"] == "uploads_disabled"
    assert invalid.status_code == 415
    assert malformed.status_code == 422
    assert not service.upload_calls


def test_file_limit_is_four_mib_with_a_separate_multipart_envelope_budget() -> None:
    assert MAX_UPLOAD_BYTES == 4 * 1024 * 1024
    service = FixtureService()
    with client_for(service) as client:
        too_large = client.post(
            "/v1/uploads",
            files={"file": ("a.csv", b"x" * (MAX_UPLOAD_BYTES + 1))},
            headers=AUTH,
        )
        huge_envelope = client.post(
            "/v1/uploads",
            content=b"",
            headers={**AUTH, "Content-Length": str(MAX_UPLOAD_BYTES + 65_537)},
        )
    assert too_large.status_code == 413
    assert too_large.json()["error"]["code"] == "upload_too_large"
    assert "4 MiB" in too_large.text
    assert huge_envelope.status_code == 413
    assert not service.upload_calls


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (UploadError("Include at least one numeric column."), 422, "invalid_upload"),
        (UploadLimitError("The workspace storage limit is reached."), 413, "upload_limit"),
        (UploadBusy("Another upload is publishing. Retry shortly."), 409, "upload_conflict"),
        (ServiceUnavailable("Upload storage is unavailable."), 503, "storage_unavailable"),
        (RuntimeError("synthetic-private-upload-secret"), 500, "internal_error"),
    ],
)
def test_upload_failures_have_actionable_bounded_errors(
    error: Exception, status: int, code: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO), client_for(FixtureService(error=error)) as client:
        response = client.post(
            "/v1/uploads", files={"file": ("private_accounts.csv", b"Amount\n1\n")}, headers=AUTH
        )
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert "synthetic-private-upload-secret" not in response.text + caplog.text
    assert "private_accounts.csv" not in caplog.text
    assert TOKEN not in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize("cancel_request", [False, True])
async def test_upload_timeout_or_cancellation_holds_shared_analysis_capacity(
    cancel_request: bool,
) -> None:
    service = FixtureService(block=True)
    app = create_app(
        service=service, api_settings=APISettings(token=TOKEN, query_timeout_seconds=0.05)
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as client:
            upload = asyncio.create_task(
                client.post("/v1/uploads", files={"file": ("a.csv", b"A\n1")}, headers=AUTH)
            )
            try:
                await wait_for_event(service.entered)
                if cancel_request:
                    upload.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await upload
                else:
                    response = await upload
                    assert response.status_code == 504
                    assert response.json()["error"]["code"] == "upload_timeout"
                busy_query = await client.post("/v1/queries", json={"query": "TEST"}, headers=AUTH)
                busy_upload = await client.post(
                    "/v1/uploads", files={"file": ("b.csv", b"B\n2")}, headers=AUTH
                )
                assert busy_query.status_code == busy_upload.status_code == 429
                assert not service.calls
                assert len(service.upload_calls) == 1
                assert (await client.get("/healthz")).status_code == 200
            finally:
                service.release.set()
            await wait_for_event(service.finished)
            for _ in range(100):
                available = await client.get("/v1/datasets", headers=AUTH)
                after = await client.post("/v1/queries", json={"query": "after"}, headers=AUTH)
                if after.status_code != 429:
                    break
                await asyncio.sleep(0.005)
            assert available.status_code == after.status_code == 200


def test_real_custom_upload_builds_index_and_is_reviewed_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upload -> typed Parquet -> FAISS -> actual REPL, using only synthetic CSV rows."""
    settings = Settings(
        tmp_path / "absent-data",
        tmp_path / "absent-index",
        "scripted",
        "unused",
        2,
        20,
        use_docker_sandbox=False,
        use_reviewer=True,
    )
    monkeypatch.setattr(api.Settings, "load", lambda: settings)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    app = create_app(
        api_settings=APISettings(
            token=TOKEN, allow_subprocess=True, workspace_dir=tmp_path / "workspace"
        )
    )
    with TestClient(app) as client:
        uploaded = client.post(
            "/v1/uploads",
            files={
                "file": (
                    "accounts.csv",
                    b"Date,Revenue\n2000-01-01,1\n2000-01-02,3\n2000-01-03,5\n",
                )
            },
            headers=AUTH,
        )
        assert uploaded.status_code == 201, uploaded.text
        dataset = uploaded.json()["dataset"]
        assert dataset["kind"] == "custom"
        assert dataset["display_name"] == "accounts.csv"
        assert dataset["rows"] == 3
        catalog = client.get("/v1/datasets", headers=AUTH)
        assert catalog.status_code == 200, catalog.text
        assert [item["filename"] for item in catalog.json()["datasets"]] == [dataset["filename"]]
        assert client.get("/readyz", headers=AUTH).status_code == 503  # No model credentials yet.
        monkeypatch.setenv("GOOGLE_API_KEY", "synthetic-not-a-real-model-key")
        script = (
            f"frame = pd.read_parquet(DATA_DIR / {dataset['filename']!r})\n"
            "print(json.dumps({'answer': 'Synthetic uploaded revenue mean', "
            "'value': float(frame['Revenue'].mean()), 'unit': 'USD', "
            "'as_of': frame['Date'].max().strftime('%Y-%m-%d')}, allow_nan=False))"
        )
        monkeypatch.setattr(
            api,
            "create_llm",
            lambda _: FakeListChatModel(
                responses=[
                    script.replace("['Revenue'].mean()", "['Revenue'].rolling(1).mean().iloc[-1]"),
                    script,
                ]
            ),
        )
        monkeypatch.setattr(
            api,
            "create_reviewer_llm",
            lambda _: FakeListChatModel(
                responses=[reviewer_response(approved=False), reviewer_response()]
            ),
        )
        result = client.post(
            "/v1/queries", json={"query": "Mean REVENUE in accounts.csv"}, headers=AUTH
        )
        failed = client.post(
            "/v1/uploads", files={"file": ("invalid.csv", b"Name\ntext only\n")}, headers=AUTH
        )
        remaining = client.get("/v1/datasets", headers=AUTH)
    assert result.status_code == 200, result.text
    assert result.json()["value"] == 3.0
    assert result.json()["attempts"] == 2
    assert [review["decision"] for review in result.json()["reviews"]] == [
        "revision_required",
        "approved",
    ]
    assert result.json()["reviews"][0]["findings"][0]["category"] == "rolling_window"
    assert result.json()["sources"][0]["kind"] == "custom"
    assert result.json()["sources"][0]["display_name"] == "accounts.csv"
    assert failed.status_code == 422
    assert remaining.json() == catalog.json()  # A failed upload cannot replace published data.


def test_declined_question_returns_its_reason_and_reviews() -> None:
    reason = "The data has daily prices only, so a 10:30 AM price is unavailable."
    failure = AnalysisDeclined(reason, reviews=(approved_review("print('decline')"),))
    with client_for(FixtureService(error=failure)) as client:
        response = client.post("/v1/queries", json={"query": "TEST at 10:30"}, headers=AUTH)
    payload = response.json()
    assert response.status_code == 422
    assert payload["error"]["code"] == "analysis_declined"
    assert payload["error"]["message"] == reason
    assert payload["reviews"][0]["decision"] == "approved"
    assert "value" not in payload
