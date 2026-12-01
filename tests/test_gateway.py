import asyncio
import json
import logging
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime
from textwrap import dedent
from typing import Annotated, Never
from uuid import UUID

import pytest
from fastapi import Body, FastAPI, HTTPException
from fastapi import Response as FastAPIResponse
from fastapi.testclient import TestClient
from httpx2 import AsyncBaseTransport, Response
from starlette.background import BackgroundTask
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from tensorstand import request_logging
from tensorstand.main import create_app
from tensorstand.request_logging import JsonFormatter, RequestLoggingMiddleware


def assert_error(response: Response, status: int, code: str) -> None:
    assert response.status_code == status
    assert response.headers["content-type"] == "application/json"
    body = response.json()
    assert set(body) == {"error"}
    assert body["error"]["request_id"] == response.headers["x-request-id"]
    assert set(body["error"]) == {"code", "message", "request_id", "type"}
    assert body["error"]["code"] == code
    assert body["error"]["message"]
    error_type = {401: "authentication_error", 500: "internal_error"}
    assert body["error"]["type"] == error_type.get(status, "invalid_request_error")


def test_healthz_is_live_before_startup() -> None:
    with closing(TestClient(create_app())) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readyz_tracks_resources_through_lifespan(configured_env: None) -> None:
    app = create_app()

    with closing(TestClient(app)) as probe:
        response = probe.get("/readyz")
        assert response.status_code == 503
        assert response.json() == {"status": "not_ready"}
        with TestClient(app) as started:
            response = started.get("/readyz")
            assert response.status_code == 200
            assert response.json() == {"status": "ready"}
        response = probe.get("/readyz")
        assert response.status_code == 503
        assert response.json() == {"status": "not_ready"}
        assert probe.get("/healthz").status_code == 200


@pytest.mark.parametrize("value", ["", "private-config-canary"])
def test_missing_or_invalid_required_configuration_fails_startup(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("TENSORSTAND_LOG_LEVEL", value)

    with pytest.raises(RuntimeError, match=r"Set TENSORSTAND_LOG_LEVEL.*INFO") as error:
        with TestClient(create_app()):
            pytest.fail("Invalid configuration let the app start")
    assert "private-config-canary" not in str(error.value)


@pytest.mark.parametrize("close_fails", [False, True])
def test_failed_transport_startup_is_sanitized_and_closes_partial_resources(
    configured_env: None, caplog: pytest.LogCaptureFixture, close_fails: bool
) -> None:
    class FailingTransport(AsyncBaseTransport):
        close_calls = 0

        async def __aenter__(self) -> Never:
            raise RuntimeError("private-transport-startup-canary")

        async def aclose(self) -> None:
            self.close_calls += 1
            if close_fails:
                raise RuntimeError("private-transport-close-canary")

    transport = FailingTransport()
    app = create_app(provider_transport=transport)
    with (
        caplog.at_level(logging.INFO, logger="tensorstand"),
        pytest.raises(RuntimeError) as error,
        TestClient(app),
    ):
        pytest.fail("Transport initialization failure allowed startup")

    assert (transport.close_calls, str(error.value)) == (
        1,
        "Could not initialize the upstream HTTP client.",
    )
    assert not any(getattr(record, "event", None) == "service.started" for record in caplog.records)
    assert "private-transport-" not in caplog.text
    with closing(TestClient(app)) as probe:
        response = probe.get("/readyz")
    assert response.status_code == 503
    assert response.json() == {"status": "not_ready"}


def test_launcher_reports_invalid_configuration_without_echoing_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TENSORSTAND_LOG_LEVEL", "private-config-canary")
    result = subprocess.run(
        [sys.executable, "-m", "tensorstand"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )

    assert result.returncode == 1
    assert "private-config-canary" not in result.stdout + result.stderr
    entry = json.loads(result.stderr)
    assert entry["event"] == "startup_failed"
    assert entry["level"] == "ERROR"
    assert "Set TENSORSTAND_LOG_LEVEL" in entry["reason"]
    assert "INFO" in entry["reason"]


@pytest.fixture
def request_app(configured_env: None) -> FastAPI:
    app = create_app()

    @app.post("/example/{case}")
    async def example(case: str, count: Annotated[int, Body(embed=True)]) -> dict[str, str]:
        if case == "failure":
            raise RuntimeError("private-exception-canary")
        if case == "challenge":
            raise HTTPException(
                status_code=401,
                detail="private-http-detail-canary",
                headers={
                    "WWW-Authenticate": "Bearer",
                    "Authorization": "Bearer private-http-header-canary",
                    "Set-Cookie": "api_key=private-cookie-header-canary",
                    "X-Upstream-Error": "private-upstream-header-canary",
                },
            )
        return {"content": f"private-completion-canary-{count}"}

    return app


@pytest.mark.parametrize(
    ("method", "path", "status", "code"),
    [("GET", "/missing", 404, "not_found"), ("POST", "/healthz", 405, "method_not_allowed")],
)
def test_routing_errors_use_a_consistent_envelope(
    request_app: FastAPI, method: str, path: str, status: int, code: str
) -> None:
    with TestClient(request_app) as client:
        response = client.request(method, path)

    assert_error(response, status, code)
    if status == 405:
        assert "GET" in response.headers["allow"]


def test_http_errors_preserve_protocol_headers_and_hide_exception_details(
    request_app: FastAPI,
) -> None:
    with TestClient(request_app) as client:
        response = client.post("/example/challenge", json={"count": 1})

    assert_error(response, 401, "unauthorized")
    assert response.headers["www-authenticate"] == "Bearer"
    assert "private-" not in response.text + repr(response.headers)


def test_validation_errors_do_not_echo_input(request_app: FastAPI) -> None:
    with TestClient(request_app) as client:
        response = client.post("/example/invalid", json={"count": "private-validation-canary"})

    assert_error(response, 422, "INVALID_REQUEST")
    assert "private-validation-canary" not in response.text


def test_original_request_context_survives_authentication_validation_and_exceptions(
    request_app: FastAPI, caplog: pytest.LogCaptureFixture
) -> None:
    scopes: list[Scope] = []
    original_ids: list[str] = []

    class ObserveContext:
        def __init__(self, app: ASGIApp) -> None:
            self.app = app

        async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
            if scope["type"] == "http":
                scopes.append(scope)
                state = scope["state"]
                original_ids.append(state["request_context"].request_id)
                assert state["request_id"] == original_ids[-1]
            await self.app(scope, receive, send)

    request_app.user_middleware.append(Middleware(ObserveContext))
    headers = {"X-Tensorstand-Request-ID": "caller-supplied-id", "X-Request-ID": "another-id"}
    with (
        caplog.at_level(logging.INFO, logger="tensorstand.requests"),
        TestClient(request_app) as client,
    ):
        responses = [
            client.post("/v1/chat/completions", headers=headers, content=b"{"),
            client.post("/example/invalid", headers=headers, json={"count": "invalid"}),
            client.post("/example/failure", headers=headers, json={"count": 1}),
        ]

    assert [response.status_code for response in responses] == [401, 422, 500]
    assert len(set(original_ids)) == 3
    for response, request_id in zip(responses, original_ids, strict=True):
        assert UUID(request_id.removeprefix("req_")).version == 4
        assert response.headers["x-tensorstand-request-id"] == request_id
        assert response.headers["x-request-id"] == request_id
        assert response.json()["error"]["request_id"] == request_id
    assert all(not {"request_context", "request_id"} & scope["state"].keys() for scope in scopes)
    entries = [json.loads(JsonFormatter().format(record)) for record in caplog.records]
    assert [entry["request_id"] for entry in entries] == original_ids
    assert [entry["event"] for entry in entries] == ["request.failed"] * 3
    assert [entry["phase"] for entry in entries] == [
        "authentication",
        "request_validation",
        "internal",
    ]
    assert [entry["error_code"] for entry in entries] == [
        "INVALID_API_KEY",
        "INVALID_REQUEST",
        "INTERNAL_ERROR",
    ]
    assert all(entry["duration_ms"] >= 0 for entry in entries)


def test_request_ids_correlate_responses_with_logs_that_exclude_sensitive_data(
    request_app: FastAPI, caplog: pytest.LogCaptureFixture
) -> None:
    client_request_id = "4d663f2091be4316a089af530b66abe21"
    headers = {
        "Authorization": "Bearer private-authorization-canary",
        "X-Request-ID": client_request_id,
    }
    with (
        caplog.at_level(logging.INFO, logger="tensorstand.requests"),
        TestClient(request_app, raise_server_exceptions=False) as client,
    ):
        success = client.post(
            "/example/private-path-canary",
            headers=headers,
            params={"token": "private-query-canary"},
            json={"count": 1, "prompt": "private-prompt-canary"},
        )
        failure = client.post("/example/failure", headers=headers, json={"count": 1})

    assert success.status_code == 200
    assert success.json() == {"content": "private-completion-canary-1"}
    assert_error(failure, 500, "INTERNAL_ERROR")
    assert "private-exception-canary" not in failure.text
    request_ids = [success.headers["x-request-id"], failure.headers["x-request-id"]]
    assert len(set(request_ids + [client_request_id])) == 3
    assert all(request_id.startswith("req_") for request_id in request_ids)
    assert all(UUID(request_id.removeprefix("req_")).version == 4 for request_id in request_ids)

    records = [
        record.__dict__ for record in caplog.records if record.name == "tensorstand.requests"
    ]
    assert [record["request_id"] for record in records] == request_ids
    assert [record["status_code"] for record in records] == [200, 500]
    assert [record["event"] for record in records] == ["request.completed", "request.failed"]
    assert all(record["route"] == "/example/{case}" for record in records)
    assert all(record["duration_ms"] >= 0 for record in records)
    assert "private-" not in caplog.text + repr(records)
    assert client_request_id not in repr(records)


def test_terminal_json_schema_and_routing_are_content_free(
    request_app: FastAPI, caplog: pytest.LogCaptureFixture
) -> None:
    with (
        caplog.at_level(logging.INFO, logger="tensorstand.requests"),
        closing(TestClient(request_app)) as client,
    ):
        responses = [
            client.get("/healthz"),
            client.get("/readyz"),
            client.request("PRIVATE-METHOD-CANARY", "/private-path", params={"token": "secret"}),
            client.post("/healthz"),
        ]

    entries = [json.loads(JsonFormatter().format(record)) for record in caplog.records]
    assert [entry["request_id"] for entry in entries] == [
        response.headers["x-tensorstand-request-id"] for response in responses
    ]
    assert [entry["method"] for entry in entries] == ["GET", "GET", "OTHER", "POST"]
    assert [entry["route"] for entry in entries] == ["/healthz", "/readyz", None, "/healthz"]
    assert [entry["status_code"] for entry in entries] == [200, 503, 404, 405]
    assert [entry["event"] for entry in entries] == ["request.completed"] + ["request.failed"] * 3
    assert [entry["level"] for entry in entries] == ["INFO", "ERROR", "WARNING", "WARNING"]
    assert [entry.get("error_code") for entry in entries] == [
        None,
        "service_unavailable",
        "not_found",
        "method_not_allowed",
    ]
    for entry in entries:
        assert datetime.fromisoformat(entry["timestamp"]).tzinfo == UTC
        assert isinstance(entry["duration_ms"], float) and entry["duration_ms"] >= 0
        assert (
            not {"provider", "model_alias", "upstream_status_code", "prompt_tokens"} & entry.keys()
        )
    assert "PRIVATE-METHOD-CANARY" not in repr(entries)
    assert "private-path" not in repr(entries)
    assert "token=secret" not in repr(entries)


def test_startup_and_terminal_events_are_emitted_at_the_highest_configured_log_level(
    configured_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TENSORSTAND_LOG_LEVEL", "CRITICAL")
    script = dedent("""\
        from logging.config import dictConfig

        from fastapi.testclient import TestClient

        from tensorstand.config import Settings
        from tensorstand.main import create_app
        from tensorstand.request_logging import logging_config

        settings = Settings.from_environment()
        dictConfig(logging_config(settings.log_level))
        with TestClient(create_app(settings)) as client:
            client.get('/healthz')
            client.get('/missing')
        """)
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=10, check=True
    )

    assert [json.loads(line)["event"] for line in result.stderr.splitlines()] == [
        "service.started",
        "request.completed",
        "request.failed",
    ]


@pytest.mark.parametrize("application_error", [False, True])
def test_latency_ends_after_final_body_send_before_background_work(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, application_error: bool
) -> None:
    now = 10.0
    monkeypatch.setattr(request_logging, "perf_counter", lambda: now)

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        nonlocal now
        await receive()
        now += 0.025  # Simulate application processing before response serialization.
        if application_error:
            raise RuntimeError("private-application-failure-canary")
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"test"})
        now += 3  # Work performed after handing off the response.

    async def receive() -> Message:
        nonlocal now
        now += 0.015  # Request body intake contributes to application duration.
        return {"type": "http.request", "body": b"input"}

    async def send(message: Message) -> None:
        nonlocal now
        if message["type"] == "http.response.body":
            now += 0.010  # Include the final send itself.

    with caplog.at_level(logging.INFO, logger="tensorstand.requests"):
        asyncio.run(
            RequestLoggingMiddleware(app)({"type": "http", "method": "POST"}, receive, send)
        )

    (record,) = caplog.records
    entry = json.loads(JsonFormatter().format(record))
    assert entry["event"] == ("request.failed" if application_error else "request.completed")
    assert entry["duration_ms"] == 50.0


@pytest.mark.parametrize(
    ("interruption", "status", "code"),
    [
        ("cancel", None, "REQUEST_CANCELLED"),
        ("receive", None, "CLIENT_DISCONNECTED"),
        ("send", 200, "CLIENT_DISCONNECTED"),
    ],
)
def test_interrupted_requests_log_once_and_release_context(
    caplog: pytest.LogCaptureFixture, interruption: str, status: int | None, code: str
) -> None:
    scope: Scope = {"type": "http", "method": "POST"}
    ids: list[str] = []

    async def run() -> None:
        entered = asyncio.Event()

        async def app(scope: Scope, receive: Receive, send: Send) -> None:
            ids.append(scope["state"]["request_id"])
            if interruption == "cancel":
                entered.set()
                await asyncio.Event().wait()
            if interruption == "receive":
                await Request(scope, receive).body()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"test"})

        async def receive() -> Message:
            return {"type": "http.disconnect"}

        async def send(message: Message) -> None:
            if message["type"] == "http.response.body":
                raise BrokenPipeError("private-disconnect-canary")

        middleware = RequestLoggingMiddleware(app)
        if interruption != "cancel":
            await middleware(scope, receive, send)
            return
        task = asyncio.create_task(middleware(scope, receive, send))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with caplog.at_level(logging.INFO, logger="tensorstand.requests"):
        asyncio.run(run())

    (record,) = caplog.records
    entry = json.loads(JsonFormatter().format(record))
    assert [entry["request_id"]] == ids
    assert entry["event"] == "request.failed"
    assert entry["status_code"] == status
    assert entry["error_code"] == code
    assert entry["duration_ms"] >= 0
    assert scope["state"] == {}
    assert "private-disconnect-canary" not in caplog.text + repr(entry)


def test_unexpected_middleware_failure_uses_a_safe_error_response(configured_env: None) -> None:
    class FailingMiddleware:
        def __init__(self, app: ASGIApp) -> None:
            self.app = app

        async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
            if scope["type"] == "http":
                raise RuntimeError("private-middleware-test-canary")
            await self.app(scope, receive, send)

    app = create_app()
    app.user_middleware.append(Middleware(FailingMiddleware))
    with TestClient(app) as client:
        response = client.get("/healthz")

    assert_error(response, 500, "INTERNAL_ERROR")
    assert response.headers["x-tensorstand-request-id"] == response.headers["x-request-id"]
    assert "private-middleware-test-canary" not in response.text


def test_failure_after_response_start_does_not_propagate_the_original_exception(
    configured_env: None, caplog: pytest.LogCaptureFixture
) -> None:
    app = create_app()

    def fail() -> None:
        raise RuntimeError("private-after-response-test-canary")

    @app.get("/example-after-response")
    async def respond() -> FastAPIResponse:
        return FastAPIResponse(background=BackgroundTask(fail))

    with TestClient(app) as client:
        with pytest.raises(RuntimeError, match=r"^Response failed after it started\.$") as error:
            client.get("/example-after-response")

    assert error.value.__context__ is None
    assert error.value.__cause__ is None
    (record,) = [record for record in caplog.records if record.name == "tensorstand.requests"]
    entry = json.loads(JsonFormatter().format(record))
    assert (entry["event"], entry["status_code"], entry["error_code"], entry["phase"]) == (
        "request.failed",
        200,
        "INTERNAL_ERROR",
        "internal",
    )
