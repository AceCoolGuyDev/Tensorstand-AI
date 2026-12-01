import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import closing
from contextvars import ContextVar
from datetime import UTC, datetime
from hashlib import sha256
from typing import cast
from unittest.mock import AsyncMock, patch
from uuid import UUID

import httpcore2
import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tensorstand import request_logging
from tensorstand.main import create_app
from tensorstand.providers.openai import OpenAIProvider
from tensorstand.request_logging import JsonFormatter
from tests.fake_openai import (
    ANSWER,
    UPSTREAM_MODEL,
    USAGE,
    FakeOpenAI,
    completion,
    payload_fingerprint,
)

CHAT_PATH = "/v1/chat/completions"
MODEL_ALIAS = "openai/default"
GATEWAY_KEY = sha256(b"eng002-gateway-key-test-canary").hexdigest()
AUTH = {"Authorization": f"Bearer {GATEWAY_KEY}"}
RAW_AUTH = {**AUTH, "Content-Type": "application/json"}
PROMPT = "private-gateway-prompt-test-canary"
REQUEST = {"model": MODEL_ALIAS, "messages": [{"role": "user", "content": PROMPT}]}
MAX_BODY = 256 * 1024
ERROR_MESSAGES = {
    "INVALID_API_KEY": "Invalid or missing API key.",
    "INVALID_REQUEST": "Request validation failed.",
    "UNSUPPORTED_FEATURE": "This chat feature is not supported.",
    "MODEL_NOT_CONFIGURED": "The requested model is not configured.",
    "UPSTREAM_REJECTED_REQUEST": "The configured AI provider rejected the request.",
    "UPSTREAM_AUTHENTICATION_FAILED": "The configured AI provider rejected the gateway credential.",
    "UPSTREAM_RATE_LIMITED": "The configured AI provider rate-limited the request.",
    "UPSTREAM_UNAVAILABLE": "The configured AI provider is unavailable.",
    "UPSTREAM_CONNECTION_FAILED": "The connection to the configured AI provider failed.",
    "UPSTREAM_TIMEOUT": "The configured AI provider did not respond before the timeout.",
    "UPSTREAM_INVALID_RESPONSE": "The configured AI provider returned an invalid response.",
    "UPSTREAM_UNSUPPORTED_RESPONSE": (
        "The configured AI provider returned a response outside the supported chat subset."
    ),
    "INTERNAL_ERROR": "Internal server error.",
}


@pytest.fixture
def upstream(provider_key: str) -> FakeOpenAI:
    return FakeOpenAI(provider_key=provider_key, gateway_keys=(GATEWAY_KEY,))


@pytest.fixture
def app(configured_env: None, monkeypatch: pytest.MonkeyPatch, upstream: FakeOpenAI) -> FastAPI:
    monkeypatch.setenv("TENSORSTAND_GATEWAY_KEY_SHA256", sha256(GATEWAY_KEY.encode()).hexdigest())
    return create_app(provider_transport=upstream)


@pytest.fixture(autouse=True)
def capture_chat_events(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="tensorstand.requests")


def response_request_id(response: httpx2.Response) -> str:
    request_id = response.headers["x-tensorstand-request-id"]
    assert request_id == response.headers["x-request-id"]
    assert request_id.startswith("req_")
    identifier = UUID(request_id.removeprefix("req_"))
    assert request_id == f"req_{identifier.hex}" and identifier.version == 4
    return request_id


def assert_chat_error(response: httpx2.Response, status: int, code: str, error_type: str) -> str:
    assert response.status_code == status
    assert response.headers["content-type"] == "application/json"
    request_id = response_request_id(response)
    assert response.json() == {
        "error": {
            "type": error_type,
            "code": code,
            "message": ERROR_MESSAGES[code],
            "request_id": request_id,
        }
    }
    return request_id


def terminal_event(
    caplog: pytest.LogCaptureFixture, response: httpx2.Response
) -> dict[str, object]:
    request_id = response_request_id(response)
    (record,) = [
        record
        for record in caplog.records
        if record.name == "tensorstand.requests"
        and getattr(record, "request_id", None) == request_id
    ]
    entry: dict[str, object] = json.loads(JsonFormatter().format(record))
    failed = response.status_code >= 400
    assert entry["logger"] == "tensorstand.requests"
    assert entry["event"] == ("request.failed" if failed else "request.completed")
    assert entry["level"] == (
        "ERROR" if response.status_code >= 500 else "WARNING" if failed else "INFO"
    )
    assert entry["request_id"] == request_id
    assert entry["status_code"] == response.status_code
    assert entry["method"] == "POST" and entry["route"] == CHAT_PATH
    assert entry.get("error_code") == (response.json()["error"]["code"] if failed else None)
    assert datetime.fromisoformat(cast(str, entry["timestamp"])).tzinfo == UTC
    duration = entry["duration_ms"]
    assert isinstance(duration, float) and duration >= 0
    return entry


def assert_provider_failure(
    response: httpx2.Response,
    upstream: FakeOpenAI,
    caplog: pytest.LogCaptureFixture,
    code: str,
) -> None:
    assert_chat_error(response, 502, code, "upstream_error")
    assert len(upstream.attempts) == 1
    entry = terminal_event(caplog, response)
    assert (entry["provider"], entry["upstream_status_code"], entry["phase"]) == (
        "openai",
        200,
        "upstream_response",
    )
    assert USAGE.keys().isdisjoint(entry)


def test_chat_endpoint_requires_authentication(app: FastAPI, upstream: FakeOpenAI) -> None:
    # Authentication failure must win over malformed body validation.
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, content=b"{")
    assert_chat_error(response, 401, "INVALID_API_KEY", "authentication_error")
    assert response.headers["www-authenticate"] == "Bearer"
    assert not upstream.attempts


def test_valid_chat_uses_configured_model_and_only_the_provider_credential(
    app: FastAPI,
    upstream: FakeOpenAI,
    provider_key: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    alias = "team/local"
    monkeypatch.setenv("TENSORSTAND_MODEL_ALIAS", alias)
    upstream.reply = lambda _: httpx2.Response(200, json=completion(index=3))
    payload = {**REQUEST, "model": alias}
    with TestClient(app) as client:
        response = client.post(
            CHAT_PATH,
            headers={
                **AUTH,
                "Cookie": "session=private-client-cookie",
                "X-Request-ID": "spoof",
                "X-Tensorstand-Request-ID": "also-spoofed",
            },
            json=payload,
        )

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {**completion(index=3), "model": alias}
    assert provider_key not in response.text + repr(response.headers)
    (attempt,) = upstream.attempts
    assert attempt.payload_sha256 == payload_fingerprint({**REQUEST, "model": UPSTREAM_MODEL})
    assert attempt.timeouts == {"connect": 5, "read": 60, "write": 10, "pool": 5}
    entry = terminal_event(caplog, response)
    assert (entry["provider"], entry["model_alias"], entry["upstream_model"]) == (
        "openai",
        alias,
        UPSTREAM_MODEL,
    )
    assert entry["upstream_status_code"] == 200
    assert {name: entry[name] for name in USAGE} == USAGE
    assert all(canary not in caplog.text + repr(entry) for canary in (GATEWAY_KEY, PROMPT, ANSWER))


def test_inference_passes_the_original_request_id_to_the_adapter(app: FastAPI) -> None:
    with (
        patch.object(
            OpenAIProvider, "complete", autospec=True, side_effect=OpenAIProvider.complete
        ) as complete,
        TestClient(app) as client,
    ):
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)

    assert response.status_code == 200
    complete.assert_called_once()
    assert (
        complete.call_args.kwargs["context"].request_id
        == response.headers["x-tensorstand-request-id"]
    )


@pytest.mark.parametrize(
    ("fields", "status", "code", "phase"),
    [
        ({"model": "private-unconfigured-alias"}, 400, "MODEL_NOT_CONFIGURED", "model_resolution"),
        ({"messages": []}, 422, "INVALID_REQUEST", "request_validation"),
        ({"stream_options": {}}, 422, "UNSUPPORTED_FEATURE", "request_validation"),
    ],
)
def test_chat_rejection_identifies_the_phase_before_dispatch(
    app: FastAPI,
    upstream: FakeOpenAI,
    caplog: pytest.LogCaptureFixture,
    fields: dict[str, object],
    status: int,
    code: str,
    phase: str,
) -> None:
    with caplog.at_level(logging.INFO, logger="tensorstand.requests"), TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json={**REQUEST, **fields})

    request_id = assert_chat_error(response, status, code, "invalid_request_error")
    assert not upstream.attempts
    (entry,) = [json.loads(JsonFormatter().format(record)) for record in caplog.records]
    assert (entry["request_id"], entry["event"], entry["error_code"], entry["phase"]) == (
        request_id,
        "request.failed",
        code,
        phase,
    )
    assert {"model_alias", "provider", "upstream_status_code"}.isdisjoint(entry)
    assert "private-unconfigured-alias" not in caplog.text + repr(entry)


def test_explicit_optional_fields_and_all_supported_roles_are_forwarded(
    app: FastAPI, upstream: FakeOpenAI
) -> None:
    messages = [
        {"role": role, "content": f" {role} text "}
        for role in ("system", "developer", "user", "assistant")
    ]
    payload = {
        "model": MODEL_ALIAS,
        "messages": messages,
        "stream": False,
        "temperature": 2,
        "max_completion_tokens": 8192,
        "n": 1,
    }
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=payload)

    assert response.status_code == 200
    (attempt,) = upstream.attempts
    assert attempt.payload_sha256 == payload_fingerprint({**payload, "model": UPSTREAM_MODEL})


@pytest.mark.parametrize("model", ["other", "https://other.example/v1"])
def test_unknown_alias_does_not_dispatch(app: FastAPI, upstream: FakeOpenAI, model: str) -> None:
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json={**REQUEST, "model": model})
    assert_chat_error(response, 400, "MODEL_NOT_CONFIGURED", "invalid_request_error")
    assert model not in response.text
    assert upstream.attempts == []


def test_protected_endpoint_rejects_the_openai_key_before_validating_body(
    app: FastAPI, upstream: FakeOpenAI, provider_key: str
) -> None:
    with TestClient(app) as client:
        for headers in [{}, {"Authorization": f"Bearer {provider_key}"}]:
            response = client.post(CHAT_PATH, headers=headers, content=b"{" * (MAX_BODY + 1))
            assert_chat_error(response, 401, "INVALID_API_KEY", "authentication_error")
            assert provider_key not in response.text
    assert upstream.attempts == []


@pytest.mark.parametrize(
    "payload",
    [
        {"messages": REQUEST["messages"]},
        {"model": MODEL_ALIAS},
        {**REQUEST, "model": 42},
        {**REQUEST, "model": ""},
        {**REQUEST, "messages": []},
        {**REQUEST, "messages": [{"role": "User", "content": PROMPT}]},
        {**REQUEST, "messages": [{"content": PROMPT}]},
        {**REQUEST, "messages": [{"role": "user"}]},
        {**REQUEST, "messages": [{"role": "user", "content": None}]},
        {**REQUEST, "messages": [{"role": "user", "content": 7}]},
        {**REQUEST, "messages": [{"role": "user", "content": {}}]},
        {**REQUEST, "messages": [{"role": "user", "content": ""}]},
        {**REQUEST, "stream": 0},
        {**REQUEST, "stream": "false"},
        {**REQUEST, "stream": None},
        {**REQUEST, "temperature": -0.1},
        {**REQUEST, "temperature": 2.1},
        {**REQUEST, "temperature": "0.4"},
        {**REQUEST, "temperature": True},
        {**REQUEST, "temperature": None},
        {**REQUEST, "max_completion_tokens": 0},
        {**REQUEST, "max_completion_tokens": 8193},
        {**REQUEST, "max_completion_tokens": 2.0},
        {**REQUEST, "max_completion_tokens": "2"},
        {**REQUEST, "max_completion_tokens": True},
        {**REQUEST, "max_completion_tokens": None},
        {**REQUEST, "n": True},
        {**REQUEST, "n": 1.0},
        [],
    ],
)
def test_malformed_requests_do_not_dispatch(
    app: FastAPI, upstream: FakeOpenAI, payload: object
) -> None:
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=payload)
    assert_chat_error(response, 422, "INVALID_REQUEST", "invalid_request_error")
    assert PROMPT not in response.text
    assert upstream.attempts == []


@pytest.mark.parametrize(
    "fields",
    [
        {"stream": True, "stream_options": {"include_obfuscation": True}},
        {"stream_options": {"include_usage": True}},
        {"tools": []},
        {"tool_choice": "none"},
        {"functions": []},
        {"function_call": "none"},
        {"response_format": {"type": "json_object"}},
        {"n": 2},
        {"n": 0},
        {"logprobs": False},
        {"extra": None},
        {"base_url": "https://other.example/v1"},
        {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
        {"messages": [{"role": "user", "content": [{"type": "text", "text": PROMPT}]}]},
        {"messages": [{"role": "tool", "content": PROMPT}]},
        {"messages": [{"role": "function", "content": PROMPT}]},
        {"messages": [{"role": "assistant", "content": PROMPT, "tool_calls": []}]},
        {"messages": [{"role": "user", "content": PROMPT, "name": "someone"}]},
    ],
)
def test_unsupported_features_do_not_dispatch(
    app: FastAPI, upstream: FakeOpenAI, fields: dict[str, object]
) -> None:
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json={**REQUEST, **fields})
    assert_chat_error(response, 422, "UNSUPPORTED_FEATURE", "invalid_request_error")
    assert upstream.attempts == []


@pytest.mark.parametrize(
    "headers",
    [
        list(AUTH.items()),
        [*AUTH.items(), ("Content-Type", "text/plain")],
        [*AUTH.items(), ("Content-Type", "application/vnd.openai+json")],
        [*RAW_AUTH.items(), ("Content-Type", "application/json")],
    ],
)
def test_json_media_type_is_required(
    app: FastAPI, upstream: FakeOpenAI, headers: list[tuple[str, str]]
) -> None:
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=headers, content=json.dumps(REQUEST))
    assert_chat_error(response, 422, "INVALID_REQUEST", "invalid_request_error")
    assert upstream.attempts == []


@pytest.mark.parametrize("lengths", [["-1"], ["invalid"], ["100", "100"]])
def test_invalid_declared_body_lengths_do_not_dispatch(
    app: FastAPI, upstream: FakeOpenAI, lengths: list[str]
) -> None:
    headers = [*RAW_AUTH.items(), *(("Content-Length", value) for value in lengths)]
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=headers, content=json.dumps(REQUEST))

    assert_chat_error(response, 422, "INVALID_REQUEST", "invalid_request_error")
    assert not upstream.attempts


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"{",
        b'{"model":"openai/default","model":"other"}',
        b'{"model":"openai/default","messages":[{"role":"user","content":"a","content":"b"}]}',
        b'{"model":"openai/default","messages":[{"role":"user","content":"\\ud800"}]}',
        b'{"model":"openai/default","messages":[{"role":"user","content":"\xff"}]}',
        b'{"model":"openai/default","messages":[{"role":"user","content":"x"}],"temperature":NaN}',
        b'{"model":"openai/default","messages":[{"role":"user","content":"x"}],"temperature":1e999}',
        b'{"nested":' + b"[" * 2000 + b"0" + b"]" * 2000 + b"}",
    ],
)
def test_invalid_json_and_duplicate_fields_are_rejected_before_dispatch(
    app: FastAPI, upstream: FakeOpenAI, body: bytes
) -> None:
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=RAW_AUTH, content=body)
    assert_chat_error(response, 422, "INVALID_REQUEST", "invalid_request_error")
    assert upstream.attempts == []


@pytest.mark.parametrize(
    ("lengths", "status"),
    [
        ([1] * 99, 200),
        ([1] * 100, 200),
        ([1] * 101, 422),
        ([31999], 200),
        ([32000], 200),
        ([32001], 422),
        ([32000] * 3 + [31999], 200),
        ([32000] * 4, 200),
        ([32000] * 4 + [1], 422),
    ],
)
def test_message_count_and_character_limits(
    app: FastAPI, upstream: FakeOpenAI, lengths: list[int], status: int
) -> None:
    payload = {**REQUEST, "messages": [{"role": "user", "content": "a" * n} for n in lengths]}
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=payload)
    assert response.status_code == status
    if status == 422:
        assert_chat_error(response, status, "INVALID_REQUEST", "invalid_request_error")
    assert len(upstream.attempts) == int(status == 200)


@pytest.mark.parametrize(("length", "status"), [(32_000, 200), (32_001, 422)])
def test_message_character_limit_counts_unicode_characters(
    app: FastAPI, upstream: FakeOpenAI, length: int, status: int
) -> None:
    payload = {**REQUEST, "messages": [{"role": "user", "content": "\u00e9" * length}]}
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=payload)

    assert response.status_code == status
    if status == 422:
        assert_chat_error(response, 422, "INVALID_REQUEST", "invalid_request_error")
    assert len(upstream.attempts) == int(status == 200)


@pytest.mark.parametrize(("delta", "status"), [(-1, 200), (0, 200), (1, 422)])
def test_raw_body_size_boundary(
    app: FastAPI, upstream: FakeOpenAI, delta: int, status: int
) -> None:
    value = json.dumps(REQUEST).encode().ljust(MAX_BODY + delta)
    with TestClient(app) as client:
        response = client.post(
            CHAT_PATH,
            headers={**AUTH, "Content-Type": "Application/JSON; charset=utf-8"},
            content=value,
        )
    assert response.status_code == status
    if status == 422:
        assert_chat_error(response, 422, "INVALID_REQUEST", "invalid_request_error")
    assert len(upstream.attempts) == int(status == 200)


@pytest.mark.parametrize("declared_size", [None, "1", str(MAX_BODY + 1)])
def test_bounded_body_reader_stops_without_waiting_for_more_chunks(
    app: FastAPI, upstream: FakeOpenAI, declared_size: str | None
) -> None:
    chunks_read = 0

    async def body() -> AsyncIterator[bytes]:
        nonlocal chunks_read
        chunks_read += 1
        yield b"{"
        chunks_read += 1
        yield b" " * MAX_BODY
        pytest.fail("Read past the body limit")

    async def request() -> httpx2.Response:
        headers = RAW_AUTH | ({"Content-Length": declared_size} if declared_size else {})
        async with (
            app.router.lifespan_context(app),
            httpx2.AsyncClient(transport=httpx2.ASGITransport(app)) as client,
        ):
            return await client.post(f"http://gateway{CHAT_PATH}", headers=headers, content=body())

    response = asyncio.run(request())
    assert_chat_error(response, 422, "INVALID_REQUEST", "invalid_request_error")
    assert chunks_read == (0 if declared_size == str(MAX_BODY + 1) else 2)
    assert upstream.attempts == []


def test_real_provider_resources_are_scoped_to_lifespan(app: FastAPI, upstream: FakeOpenAI) -> None:
    assert (upstream.opened, upstream.closed) == (0, 0)
    with TestClient(app) as client:
        assert client.get("/readyz").json() == {"status": "ready"}
        assert upstream.attempts == []
        assert client.post(CHAT_PATH, headers=AUTH, json=REQUEST).status_code == 200
        assert client.post(CHAT_PATH, headers=AUTH, json=REQUEST).status_code == 200
        assert (upstream.opened, upstream.closed) == (1, 0)
    assert (upstream.opened, upstream.closed) == (1, 1)
    assert len(upstream.attempts) == 2


def test_authenticated_request_cannot_dispatch_with_unavailable_adapter(
    app: FastAPI,
    upstream: FakeOpenAI,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with TestClient(app) as client, monkeypatch.context() as simulated:
        assert client.get("/readyz").status_code == 200
        simulated.setattr(app.state, "inference_service", None)
        readiness = client.get("/readyz")
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)

    assert readiness.status_code == 503
    assert readiness.json() == {"status": "not_ready"}
    response_request_id(readiness)
    assert_chat_error(response, 500, "INTERNAL_ERROR", "internal_error")
    assert terminal_event(caplog, response)["phase"] == "internal"
    assert not upstream.attempts


def test_inference_cannot_dispatch_before_startup(app: FastAPI, upstream: FakeOpenAI) -> None:
    with closing(TestClient(app)) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)

    assert_chat_error(response, 401, "INVALID_API_KEY", "authentication_error")
    assert not upstream.attempts
    assert upstream.opened == upstream.closed == 0


def test_concurrent_completions_keep_response_and_log_metadata_isolated(
    app: FastAPI,
    upstream: FakeOpenAI,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock: ContextVar[float] = ContextVar("test_clock")
    monkeypatch.setattr(request_logging, "perf_counter", clock.get)
    accepted = 12
    total = 14

    async def run() -> list[httpx2.Response]:
        barrier = asyncio.Barrier(accepted)
        completed_success = asyncio.Event()

        async def reply(request: httpx2.Request) -> httpx2.Response:
            number = int(json.loads(request.content)["messages"][0]["content"])
            await barrier.wait()
            clock.set(clock.get() + (25 + number) / 1000)
            if number == 10:
                await completed_success.wait()
                return httpx2.Response(429, content=b"private-concurrent-rate-limit-body")
            if number == 11:
                raise httpx2.ReadTimeout("private-concurrent-read-timeout")
            return httpx2.Response(
                200,
                json={
                    **completion(text=f"answer-{number}"),
                    "id": f"chatcmpl_fake_{number}",
                    "usage": {
                        "prompt_tokens": number,
                        "completion_tokens": 1,
                        "total_tokens": number + 1,
                    },
                },
            )

        upstream.reply = reply
        async with (
            app.router.lifespan_context(app),
            httpx2.AsyncClient(transport=httpx2.ASGITransport(app)) as client,
            asyncio.timeout(10),
        ):

            async def send(number: int) -> httpx2.Response:
                clock.set(float(number) * 5)
                headers = {**AUTH, "X-Tensorstand-Request-ID": f"spoofed-{number}"}
                if number == 12:
                    headers["Authorization"] = f"Bearer {sha256(b'wrong-key').hexdigest()}"
                payload: dict[str, object] = {
                    "model": MODEL_ALIAS,
                    "messages": [{"role": "user", "content": str(number)}],
                    "stream": number == 13,
                }
                if number == 13:
                    payload["stream_options"] = {"include_obfuscation": False}
                response = await client.post(
                    f"http://gateway{CHAT_PATH}",
                    headers=headers,
                    json=payload,
                )
                if number == 0:
                    completed_success.set()
                return response

            return await asyncio.gather(*(send(i) for i in range(total)))

    responses = asyncio.run(run())
    ids = [response_request_id(response) for response in responses]
    assert len(set(ids)) == total
    assert len(upstream.attempts) == accepted
    assert (
        len([record for record in caplog.records if record.name == "tensorstand.requests"]) == total
    )
    assert {attempt.payload_sha256 for attempt in upstream.attempts} == {
        payload_fingerprint(
            {
                "model": UPSTREAM_MODEL,
                "messages": [{"role": "user", "content": str(i)}],
                "stream": False,
            }
        )
        for i in range(accepted)
    }
    for i, response in enumerate(responses[:10]):
        assert response.status_code == 200
        assert response.json()["id"] == f"chatcmpl_fake_{i}"
        assert response.json()["choices"][0]["message"]["content"] == f"answer-{i}"
        assert response.json()["usage"]["prompt_tokens"] == i
        entry = terminal_event(caplog, response)
        assert entry["prompt_tokens"] == i and entry["duration_ms"] == 25 + i
        assert entry["upstream_status_code"] == 200 and entry["model_alias"] == MODEL_ALIAS

    failures = (
        (429, "UPSTREAM_RATE_LIMITED", "upstream_error", "upstream_response", 429, 35.0),
        (504, "UPSTREAM_TIMEOUT", "upstream_error", "upstream_read", None, 36.0),
        (401, "INVALID_API_KEY", "authentication_error", "authentication", None, 0.0),
        (422, "UNSUPPORTED_FEATURE", "invalid_request_error", "request_validation", None, 0.0),
    )
    for response, (status, code, error_type, phase, upstream_status, duration) in zip(
        responses[10:], failures, strict=True
    ):
        assert_chat_error(response, status, code, error_type)
        entry = terminal_event(caplog, response)
        assert (entry["phase"], entry.get("upstream_status_code"), entry["duration_ms"]) == (
            phase,
            upstream_status,
            duration,
        )
        assert USAGE.keys().isdisjoint(entry)
        assert "answer-" not in response.text
        assert entry.get("model_alias") == (MODEL_ALIAS if error_type == "upstream_error" else None)


@pytest.mark.parametrize(
    "headers",
    [
        AUTH,
        {**AUTH, "Accept": "text/event-stream"},
    ],
)
def test_explicit_query_or_sse_options_are_unsupported(
    app: FastAPI, upstream: FakeOpenAI, headers: dict[str, str]
) -> None:
    path = CHAT_PATH if "Accept" in headers else f"{CHAT_PATH}?stream=true"
    with TestClient(app) as client:
        response = client.post(path, headers=headers, json=REQUEST)
    assert_chat_error(response, 422, "UNSUPPORTED_FEATURE", "invalid_request_error")
    assert upstream.attempts == []


@pytest.mark.parametrize("finish_reason", ["stop", "content_filter"])
def test_provider_finish_reason_and_optional_metadata(
    app: FastAPI, upstream: FakeOpenAI, finish_reason: str
) -> None:
    raw = completion(finish_reason=finish_reason)
    (choice,) = cast(list[dict[str, object]], raw["choices"])
    message = cast(dict[str, object], choice["message"])
    message.update(refusal=None, annotations=[], tool_calls=[], function_call=None, audio=None)
    choice["logprobs"] = None
    raw.update(service_tier="default", system_fingerprint=None)
    usage = cast(dict[str, object], raw["usage"])
    usage.update(
        prompt_tokens_details={"cached_tokens": 1, "audio_tokens": 0},
        completion_tokens_details={"reasoning_tokens": 2},
    )
    upstream.reply = lambda _: httpx2.Response(200, json=raw)
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)
    assert response.status_code == 200
    assert response.json() == {**completion(finish_reason=finish_reason), "model": MODEL_ALIAS}
    assert len(upstream.attempts) == 1


@pytest.mark.parametrize("explicit_null", [True, False])
def test_absent_usage_is_omitted(
    app: FastAPI, upstream: FakeOpenAI, explicit_null: bool, caplog: pytest.LogCaptureFixture
) -> None:
    raw = completion()
    del raw["usage"]
    if explicit_null:
        raw["usage"] = None
    upstream.reply = lambda _: httpx2.Response(200, json=raw)
    with caplog.at_level(logging.INFO, logger="tensorstand.requests"), TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)
    assert response.status_code == 200
    assert "usage" not in response.json()
    assert len(upstream.attempts) == 1
    (record,) = [record for record in caplog.records if record.name == "tensorstand.requests"]
    entry = json.loads(JsonFormatter().format(record))
    assert {"prompt_tokens", "completion_tokens", "total_tokens"}.isdisjoint(entry)


@pytest.mark.parametrize("field", ["id", "object", "created", "model", "choices"])
def test_missing_required_upstream_fields_fail_safely(
    app: FastAPI, upstream: FakeOpenAI, caplog: pytest.LogCaptureFixture, field: str
) -> None:
    raw = completion()
    del raw[field]
    upstream.reply = lambda _: httpx2.Response(200, json=raw)
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)
    assert_provider_failure(response, upstream, caplog, "UPSTREAM_INVALID_RESPONSE")


@pytest.mark.parametrize(
    "fields",
    [
        {"id": ""},
        {"id": "  "},
        {"object": "text_completion"},
        {"created": "1795737600"},
        {"created": -1},
        {"created": True},
        {"created": 1795737600000},
        {"choices": []},
        {"choices": {}},
        {"choices": [{"index": 0, "finish_reason": "stop"}]},
        {"choices": [{"index": 0, "message": {"role": "assistant", "content": ANSWER}}]},
        {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant"}}]},
        {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": None},
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "user", "content": ANSWER},
                }
            ]
        },
        {
            "choices": [
                {
                    "index": True,
                    "finish_reason": None,
                    "message": {"role": "assistant", "content": ANSWER},
                }
            ]
        },
        {"usage": {"prompt_tokens": 4, "total_tokens": 4}},
        {"usage": []},
        {"usage": {"prompt_tokens": True, "completion_tokens": 6, "total_tokens": 7}},
        {"usage": {"prompt_tokens": 4, "completion_tokens": -1, "total_tokens": 3}},
        {"usage": {**USAGE, "total_tokens": 11}},
        {"usage": {**USAGE, "completion_tokens_details": {"reasoning_tokens": "bad"}}},
        {"error": {"message": "private-invalid-upstream-canary"}},
    ],
)
def test_malformed_upstream_successes_fail_safely(
    app: FastAPI, upstream: FakeOpenAI, caplog: pytest.LogCaptureFixture, fields: dict[str, object]
) -> None:
    upstream.reply = lambda _: httpx2.Response(200, json={**completion(), **fields})
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)
    assert_provider_failure(response, upstream, caplog, "UPSTREAM_INVALID_RESPONSE")
    assert ANSWER not in response.text


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"private-non-json-response",
        b"[]",
        b"null",
        b'{"id":"poison","id":"conflicting-id"}',
        b'{"created": NaN}',
        b'{"unexpected":true}',
        b'{"object":"text_completion","other":"private-contract-canary"}',
        b'{"deep":' + b"[" * 2000 + b"0" + b"]" * 2000 + b"}",
    ],
)
def test_malformed_upstream_payload_is_not_forwarded(
    app: FastAPI, upstream: FakeOpenAI, body: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    upstream.reply = lambda _: httpx2.Response(
        200, content=body, headers={"Content-Type": "application/json"}
    )
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)
    assert_provider_failure(response, upstream, caplog, "UPSTREAM_INVALID_RESPONSE")
    if body:
        assert body.decode() not in response.text


@pytest.mark.parametrize(
    "fields",
    [
        {"refusal": "private-refusal-canary"},
        {"refusal": "private-refusal-canary", "content": None},
        {"tool_calls": [{"id": "call_a"}]},
        {"tool_calls": [{"id": "call_only"}], "content": None},
        {"function_call": {"name": "fn"}},
        {"annotations": [{"type": "url_citation"}]},
        {"content": [{"type": "text", "text": ANSWER}]},
        {"audio": {"id": "audio_a", "data": "AAAA"}},
        {"reasoning_content": "private-provider-reasoning-canary"},
    ],
)
def test_meaningful_unsupported_message_data_is_never_discarded(
    app: FastAPI, upstream: FakeOpenAI, caplog: pytest.LogCaptureFixture, fields: dict[str, object]
) -> None:
    raw = completion()
    (choice,) = cast(list[dict[str, object]], raw["choices"])
    cast(dict[str, object], choice["message"]).update(fields)
    upstream.reply = lambda _: httpx2.Response(200, json=raw)
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)
    assert_provider_failure(response, upstream, caplog, "UPSTREAM_UNSUPPORTED_RESPONSE")
    assert ANSWER not in response.text


@pytest.mark.parametrize("finish_reason", ["tool_calls", "function_call", "unknown-reason"])
def test_unsupported_finish_reasons_fail_explicitly(
    app: FastAPI, upstream: FakeOpenAI, caplog: pytest.LogCaptureFixture, finish_reason: str
) -> None:
    upstream.reply = lambda _: httpx2.Response(200, json=completion(finish_reason=finish_reason))
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)
    assert_provider_failure(response, upstream, caplog, "UPSTREAM_UNSUPPORTED_RESPONSE")


def test_multiple_upstream_choices_are_unsupported(
    app: FastAPI, upstream: FakeOpenAI, caplog: pytest.LogCaptureFixture
) -> None:
    raw = completion()
    raw["choices"] = cast(list[object], raw["choices"]) * 2
    upstream.reply = lambda _: httpx2.Response(200, json=raw)
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)
    assert_provider_failure(response, upstream, caplog, "UPSTREAM_UNSUPPORTED_RESPONSE")


@pytest.mark.parametrize(
    "content_type", ["text/event-stream", "audio/wav", "image/png", "video/mp4"]
)
def test_non_json_upstream_modalities_are_unsupported(
    app: FastAPI, upstream: FakeOpenAI, caplog: pytest.LogCaptureFixture, content_type: str
) -> None:
    upstream.reply = lambda _: httpx2.Response(
        200, content=b"unsupported non-JSON body", headers={"Content-Type": content_type}
    )
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)
    assert_provider_failure(response, upstream, caplog, "UPSTREAM_UNSUPPORTED_RESPONSE")


def test_provider_credential_in_an_invalid_success_is_never_returned(
    app: FastAPI, upstream: FakeOpenAI, provider_key: str, caplog: pytest.LogCaptureFixture
) -> None:
    upstream.reply = lambda _: httpx2.Response(200, json=completion(text=f"Echo {provider_key}"))
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)
    assert_provider_failure(response, upstream, caplog, "UPSTREAM_INVALID_RESPONSE")
    assert provider_key not in response.text + repr(response.headers) + caplog.text


@pytest.mark.parametrize(
    ("upstream_status", "status", "code"),
    [
        (400, 400, "UPSTREAM_REJECTED_REQUEST"),
        (401, 502, "UPSTREAM_AUTHENTICATION_FAILED"),
        (403, 502, "UPSTREAM_AUTHENTICATION_FAILED"),
        (429, 429, "UPSTREAM_RATE_LIMITED"),
        (500, 502, "UPSTREAM_UNAVAILABLE"),
        (502, 502, "UPSTREAM_UNAVAILABLE"),
        (503, 502, "UPSTREAM_UNAVAILABLE"),
        (504, 502, "UPSTREAM_UNAVAILABLE"),
        (307, 502, "UPSTREAM_INVALID_RESPONSE"),
        (404, 502, "UPSTREAM_INVALID_RESPONSE"),
    ],
)
def test_provider_statuses_are_normalized_without_retries_or_leaks(
    app: FastAPI,
    upstream: FakeOpenAI,
    provider_key: str,
    caplog: pytest.LogCaptureFixture,
    upstream_status: int,
    status: int,
    code: str,
) -> None:
    upstream_canary = "private-untrusted-upstream-error-body"
    upstream.reply = lambda _: httpx2.Response(
        upstream_status,
        headers={
            "Location": "https://untrusted.example/v1/chat/completions",
            "Authorization": provider_key,
            "Set-Cookie": f"secret={provider_key}",
            "Retry-After": "17",
        },
        content=f"{upstream_canary} {provider_key} {PROMPT}",
    )
    with caplog.at_level(logging.DEBUG, logger="tensorstand"), TestClient(app) as client:
        response = client.post(
            CHAT_PATH,
            headers=AUTH,
            json={**REQUEST, "temperature": 0.4, "max_completion_tokens": 1},
        )
    assert_chat_error(response, status, code, "upstream_error")
    assert response.headers.get("retry-after") == ("17" if status == 429 else None)
    assert not {"location", "authorization", "set-cookie"} & response.headers.keys()
    (attempt,) = upstream.attempts
    assert attempt.payload_sha256 == payload_fingerprint(
        {**REQUEST, "model": UPSTREAM_MODEL, "temperature": 0.4, "max_completion_tokens": 1}
    )
    entry = terminal_event(caplog, response)
    assert entry["provider"] == "openai"
    assert entry["model_alias"] == MODEL_ALIAS
    assert entry["upstream_model"] == UPSTREAM_MODEL
    assert entry["upstream_status_code"] == upstream_status
    assert entry["phase"] == "upstream_response"
    observed = response.text + repr(response.headers) + caplog.text + repr(entry)
    for canary in (provider_key, GATEWAY_KEY, PROMPT, upstream_canary, "untrusted.example"):
        assert canary not in observed


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["0"], "0"),
        (["9999999999"], "9999999999"),
        (["Sun, 06 Nov 1994 08:49:37 GMT"], "Sun, 06 Nov 1994 08:49:37 GMT"),
        ([], None),
        ([""], None),
        (["1", "2"], None),
        (["1, 2"], None),
        (["-1"], None),
        (["1.5"], None),
        (["9" * 11], None),
        (["17\t"], None),
        (["17\r\nX-Untrusted: injected"], None),
        (["Sun, 99 Nov 1994 08:49:37 GMT"], None),
        (["Mon, 06 Nov 1994 08:49:37 GMT"], None),
    ],
)
def test_retry_after_is_only_forwarded_if_safe(
    app: FastAPI,
    upstream: FakeOpenAI,
    caplog: pytest.LogCaptureFixture,
    values: list[str],
    expected: str | None,
) -> None:
    upstream.reply = lambda _: httpx2.Response(
        429, headers=[("Retry-After", value) for value in values]
    )
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)
    assert_chat_error(response, 429, "UPSTREAM_RATE_LIMITED", "upstream_error")
    assert response.headers.get("retry-after") == expected
    assert len(upstream.attempts) == 1
    entry = terminal_event(caplog, response)
    assert (entry["upstream_status_code"], entry["phase"]) == (429, "upstream_response")


class ProviderReadTimeout(httpx2.ReadTimeout):
    pass


@pytest.mark.parametrize(
    ("exception", "status", "code", "phase"),
    [
        (httpx2.ConnectError, 502, "UPSTREAM_CONNECTION_FAILED", "upstream_connect"),
        (httpx2.ReadError, 502, "UPSTREAM_CONNECTION_FAILED", "upstream_read"),
        (httpx2.WriteError, 502, "UPSTREAM_CONNECTION_FAILED", "upstream_write"),
        (httpx2.RemoteProtocolError, 502, "UPSTREAM_CONNECTION_FAILED", None),
        (httpx2.DecodingError, 502, "UPSTREAM_INVALID_RESPONSE", "upstream_response"),
        (httpx2.ConnectTimeout, 504, "UPSTREAM_TIMEOUT", "upstream_connect"),
        (httpx2.ReadTimeout, 504, "UPSTREAM_TIMEOUT", "upstream_read"),
        (ProviderReadTimeout, 504, "UPSTREAM_TIMEOUT", "upstream_read"),
        (httpx2.WriteTimeout, 504, "UPSTREAM_TIMEOUT", "upstream_write"),
        (httpx2.PoolTimeout, 504, "UPSTREAM_TIMEOUT", "upstream_pool"),
        (TimeoutError, 504, "UPSTREAM_TIMEOUT", None),
        (RuntimeError, 500, "INTERNAL_ERROR", "internal"),
    ],
)
def test_transport_faults_have_one_attempt_and_safe_diagnostics(
    app: FastAPI,
    upstream: FakeOpenAI,
    provider_key: str,
    caplog: pytest.LogCaptureFixture,
    exception: type[Exception],
    status: int,
    code: str,
    phase: str | None,
) -> None:
    canary = "private-transport-exception-canary"

    def fail(_: httpx2.Request) -> httpx2.Response:
        raise exception(f"{canary} {provider_key}")

    upstream.reply = fail
    with caplog.at_level(logging.DEBUG, logger="tensorstand"), TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)
    error_type = "internal_error" if status == 500 else "upstream_error"
    assert_chat_error(response, status, code, error_type)
    assert len(upstream.attempts) == 1
    entry = terminal_event(caplog, response)
    assert entry.get("phase") == phase
    assert (entry["provider"], entry["model_alias"], entry["upstream_model"]) == (
        "openai",
        MODEL_ALIAS,
        UPSTREAM_MODEL,
    )
    assert "upstream_status_code" not in entry
    observed = response.text + repr(response.headers) + caplog.text + repr(entry)
    assert all(secret not in observed for secret in (canary, provider_key, GATEWAY_KEY, PROMPT))


@pytest.mark.parametrize(
    ("fault", "status", "code"),
    [
        (httpcore2.ConnectError, 502, "UPSTREAM_CONNECTION_FAILED"),
        (httpcore2.ConnectTimeout, 504, "UPSTREAM_TIMEOUT"),
    ],
)
def test_default_http_transport_does_not_retry_connection_failures(
    configured_env: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fault: type[Exception],
    status: int,
    code: str,
) -> None:
    monkeypatch.setenv("TENSORSTAND_GATEWAY_KEY_SHA256", sha256(GATEWAY_KEY.encode()).hexdigest())
    # Keep the production client, transport, and connection pool. Only the dial is faked.
    connect = AsyncMock(side_effect=fault("private-connection-backend-canary"))
    monkeypatch.setattr(httpcore2.AnyIOBackend, "connect_tcp", connect)
    with TestClient(create_app()) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)

    assert_chat_error(response, status, code, "upstream_error")
    assert terminal_event(caplog, response)["phase"] == "upstream_connect"
    connect.assert_awaited_once()
    assert connect.await_args is not None
    assert connect.await_args.args == ("api.openai.com", 443)
    assert connect.await_args.kwargs["timeout"] == 5


def test_total_deadline_cancels_a_stalled_response_body(
    app: FastAPI,
    upstream: FakeOpenAI,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    closed = False
    cancelled = False

    class StalledBody(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            nonlocal cancelled
            yield b"{"
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled = True
                raise

        async def aclose(self) -> None:
            nonlocal closed
            closed = True

    monkeypatch.setenv("TENSORSTAND_TOTAL_DEADLINE_S", "0.1")
    upstream.reply = lambda _: httpx2.Response(
        200, headers={"Content-Type": "application/json"}, stream=StalledBody()
    )

    async def request() -> httpx2.Response:
        async with (
            app.router.lifespan_context(app),
            httpx2.AsyncClient(transport=httpx2.ASGITransport(app)) as client,
            asyncio.timeout(5),
        ):
            return await client.post(f"http://gateway{CHAT_PATH}", headers=AUTH, json=REQUEST)

    with caplog.at_level(logging.DEBUG, logger="tensorstand"):
        response = asyncio.run(request())
    assert_chat_error(response, 504, "UPSTREAM_TIMEOUT", "upstream_error")
    assert cancelled and closed
    assert len(upstream.attempts) == 1
    entry = terminal_event(caplog, response)
    assert (entry["upstream_status_code"], entry["phase"]) == (200, "upstream_deadline")


@pytest.mark.parametrize("close_fails", [False, True])
def test_provider_error_body_is_closed_without_reading(
    app: FastAPI, upstream: FakeOpenAI, close_fails: bool
) -> None:
    closed = False

    class ErrorBody(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            pytest.fail("The gateway tried to read an upstream error body")
            yield b""

        async def aclose(self) -> None:
            nonlocal closed
            closed = True
            if close_fails:
                raise httpx2.CloseError("private-close-error-canary")

    upstream.reply = lambda _: httpx2.Response(429, stream=ErrorBody())
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)
    assert_chat_error(response, 429, "UPSTREAM_RATE_LIMITED", "upstream_error")
    assert closed and len(upstream.attempts) == 1


def test_oversized_success_body_is_closed_before_more_data_is_read(
    app: FastAPI, upstream: FakeOpenAI
) -> None:
    closed = False

    class OversizedBody(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b" " * (4 * 1024 * 1024 + 1)
            pytest.fail("The gateway read beyond the upstream response limit")

        async def aclose(self) -> None:
            nonlocal closed
            closed = True

    upstream.reply = lambda _: httpx2.Response(
        200, headers={"Content-Type": "application/json"}, stream=OversizedBody()
    )
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)
    assert_chat_error(response, 502, "UPSTREAM_INVALID_RESPONSE", "upstream_error")
    assert closed and len(upstream.attempts) == 1


def test_success_and_failure_logs_omit_sensitive_data(
    app: FastAPI, upstream: FakeOpenAI, caplog: pytest.LogCaptureFixture, provider_key: str
) -> None:
    with caplog.at_level(logging.DEBUG, logger="tensorstand"), TestClient(app) as client:
        success = client.post(CHAT_PATH, headers=AUTH, json=REQUEST)
        malformed = client.post(CHAT_PATH, headers=AUTH, json={**REQUEST, "temperature": PROMPT})
    assert success.status_code == 200
    assert_chat_error(malformed, 422, "INVALID_REQUEST", "invalid_request_error")
    assert len(upstream.attempts) == 1
    records = [record for record in caplog.records if record.name == "tensorstand.requests"]
    assert len(records) == 2
    diagnostics = caplog.text + repr([record.__dict__ for record in records])
    errors = malformed.text + repr(success.headers)
    for canary in (PROMPT, ANSWER, GATEWAY_KEY, provider_key):
        assert canary not in diagnostics + errors


def test_official_openai_sdk_parses_supported_chat_completion(
    app: FastAPI, upstream: FakeOpenAI
) -> None:
    from openai import AsyncOpenAI

    async def run() -> None:
        async with (
            app.router.lifespan_context(app),
            AsyncOpenAI(
                base_url="http://gateway/v1",
                api_key=GATEWAY_KEY,
                max_retries=0,
                http_client=httpx2.AsyncClient(transport=httpx2.ASGITransport(app)),
            ) as sdk,
        ):
            result = await sdk.chat.completions.create(
                model=MODEL_ALIAS,
                messages=[{"role": "user", "content": PROMPT}],
            )
        assert result.model == MODEL_ALIAS
        assert (result.id, result.object, result.created) == (
            "chatcmpl_fake",
            "chat.completion",
            1795737600,
        )
        assert len(result.choices) == 1 and result.choices[0].index == 0
        assert result.choices[0].message.role == "assistant"
        assert result.choices[0].message.content == ANSWER
        assert result.choices[0].finish_reason == "length"
        assert result.usage is not None and result.usage.total_tokens == 10

    asyncio.run(run())
    assert len(upstream.attempts) == 1


def test_readme_sync_sdk_example_against_lifespan(app: FastAPI, upstream: FakeOpenAI) -> None:
    from openai import OpenAI

    with (
        TestClient(app) as client,
        OpenAI(
            base_url="http://127.0.0.1:8000/v1",
            api_key=GATEWAY_KEY,
            max_retries=0,
            http_client=client,
        ) as sdk,
    ):
        result = sdk.chat.completions.create(
            model=MODEL_ALIAS,
            messages=[{"role": "user", "content": "Reply using only the word ready."}],
            max_completion_tokens=512,
        )

    assert result.model == MODEL_ALIAS
    assert result.choices[0].message.content == ANSWER
    (attempt,) = upstream.attempts
    assert attempt.payload_sha256 == payload_fingerprint(
        {
            "model": UPSTREAM_MODEL,
            "messages": [{"role": "user", "content": "Reply using only the word ready."}],
            "max_completion_tokens": 512,
        }
    )
