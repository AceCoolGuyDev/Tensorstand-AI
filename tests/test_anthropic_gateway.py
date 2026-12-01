import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from inspect import isawaitable
from time import time
from typing import Self
from unittest.mock import AsyncMock

import httpcore2
import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai import APIStatusError, AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletion as SDKCompletion
from openai.types.chat import ChatCompletionUserMessageParam

from tensorstand import request_logging
from tensorstand.main import create_app
from tensorstand.providers import transport
from tensorstand.request_logging import JsonFormatter
from tests.fake_anthropic import ANSWER as ANTHROPIC_ANSWER
from tests.fake_anthropic import ANTHROPIC_URL, MESSAGE_ID, message
from tests.fake_openai import ANSWER as OPENAI_ANSWER
from tests.fake_openai import UPSTREAM_MODEL, UPSTREAM_URL, StreamingBody, completion

CHAT_PATH = "/v1/chat/completions"
ANTHROPIC_ALIAS = "anthropic/default"
OPENAI_ALIAS = "openai/default"
PROMPT = "private-anthropic-prompt-test-canary"
PRIVATE_FAULT = "private-anthropic-upstream-fault-test-canary"
INPUT = {"model": ANTHROPIC_ALIAS, "messages": [{"role": "user", "content": PROMPT}]}


class FakeProviders(httpx2.MockTransport):
    def __init__(self, gateway_key: str, openai_key: str, anthropic_key: str, anthropic_model: str):
        self.attempts: list[httpx2.Request] = []
        self.opened = 0
        self.closed = 0
        self.reply: Callable[[httpx2.Request], httpx2.Response | Awaitable[httpx2.Response]] = (
            lambda request: httpx2.Response(
                200, json=message() if str(request.url) == ANTHROPIC_URL else completion()
            )
        )
        expected = {
            ANTHROPIC_URL: (anthropic_key, anthropic_model, "2026-10-21", openai_key),
            UPSTREAM_URL: (openai_key, UPSTREAM_MODEL, None, anthropic_key),
        }

        async def respond(request: httpx2.Request) -> httpx2.Response:
            self.attempts.append(request)
            assert self.opened == self.closed + 1
            assert request.method == "POST" and str(request.url) in expected
            key, model, api_version, other_key = expected[str(request.url)]
            assert json.loads(request.content)["model"] == model
            assert request.headers.get_list("authorization") == [f"Bearer {key}"]
            assert request.headers.get_list("content-type") == ["application/json"]
            assert request.headers.get("anthropic-version") == api_version
            assert {
                "cookie",
                "x-request-id",
                "x-tensorstand-request-id",
                "x-api-key",
                "anthropic-workspace-id",
                "anthropic-beta",
            }.isdisjoint(request.headers.keys())
            wire = repr(request.headers.raw) + request.content.decode()
            assert gateway_key not in wire and other_key not in wire
            response = self.reply(request)
            return await response if isawaitable(response) else response

        super().__init__(respond)

    async def __aenter__(self) -> Self:
        self.opened += 1
        return self

    async def aclose(self) -> None:
        self.closed += 1


@pytest.fixture
def gateway(
    anthropic_env: str, configured_gateway_key: str, provider_key: str, anthropic_key: str
) -> tuple[FastAPI, FakeProviders]:
    upstream = FakeProviders(configured_gateway_key, provider_key, anthropic_key, anthropic_env)
    return create_app(provider_transport=upstream), upstream


@pytest.fixture
def auth(configured_gateway_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {configured_gateway_key}"}


def assert_error(response: httpx2.Response, status_code: int, code: str) -> None:
    assert response.status_code == status_code
    request_id = response.headers["X-Tensorstand-Request-ID"]
    assert response.headers["X-Request-ID"] == request_id
    assert response.json()["error"]["request_id"] == request_id
    assert response.json()["error"]["code"] == code


def terminal_event(
    caplog: pytest.LogCaptureFixture, response: httpx2.Response
) -> dict[str, object]:
    (record,) = [
        record
        for record in caplog.records
        if record.name == "tensorstand.requests"
        and getattr(record, "request_id", None) == response.headers["X-Tensorstand-Request-ID"]
    ]
    entry: dict[str, object] = json.loads(JsonFormatter().format(record))
    assert entry["method"] == "POST"
    assert entry["route"] == CHAT_PATH
    assert entry["status_code"] == response.status_code
    assert isinstance(entry["duration_ms"], (int, float)) and entry["duration_ms"] >= 0
    return entry


def test_anthropic_posts_native_messages_and_reports_usage(
    gateway: tuple[FastAPI, FakeProviders],
    auth: dict[str, str],
    anthropic_env: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app, upstream = gateway
    monkeypatch.setenv("TENSORSTAND_ANTHROPIC_DEFAULT_MAX_TOKENS", "64")
    headers = auth | {
        "Cookie": "private-client-cookie",
        "X-Tensorstand-Request-ID": "spoofed-request-id",
        "Anthropic-Version": "spoofed-version",
        "Anthropic-Workspace-ID": "spoofed-workspace",
        "Anthropic-Beta": "spoofed-beta",
        "X-API-Key": "spoofed-provider-key",
    }
    upstream.reply = lambda _: httpx2.Response(
        200,
        json=message()
        | {
            "usage": {
                "input_tokens": 20,
                "output_tokens": 13,
                "cache_creation_input_tokens": 11,
                "cache_read_input_tokens": 5,
                "cache_creation": {"ephemeral_5m_input_tokens": 11, "ephemeral_1h_input_tokens": 0},
            }
        },
    )
    before = int(time())
    with caplog.at_level("INFO", logger="tensorstand.requests"), TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=headers, json=INPUT)
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == MESSAGE_ID and data["model"] == ANTHROPIC_ALIAS
    assert data["object"] == "chat.completion"
    assert type(data["created"]) is int and before <= data["created"] <= int(time())
    assert data["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": ANTHROPIC_ANSWER},
            "finish_reason": "stop",
        }
    ]
    assert data["usage"] == {"prompt_tokens": 36, "completion_tokens": 13, "total_tokens": 49}
    assert response.headers["X-Tensorstand-Request-ID"] != headers["X-Tensorstand-Request-ID"]
    assert (upstream.opened, upstream.closed) == (1, 1)
    (attempt,) = upstream.attempts
    assert str(attempt.url) == ANTHROPIC_URL
    assert attempt.extensions["timeout"] == {"connect": 5, "read": 60, "write": 10, "pool": 5}
    assert json.loads(attempt.content) == {
        "model": anthropic_env,
        "messages": INPUT["messages"],
        "max_tokens": 64,
        "stream": False,
    }
    entry = terminal_event(caplog, response)
    assert entry["event"] == "request.completed"
    assert entry["provider"] == "anthropic" and entry["upstream_model"] == anthropic_env
    assert entry["model_alias"] == ANTHROPIC_ALIAS and entry["upstream_status_code"] == 200
    assert {key: entry[key] for key in data["usage"]} == data["usage"]


@pytest.mark.parametrize("credential", [None, "invalid", "anthropic", "openai"])
def test_anthropic_requires_the_gateway_key_before_dispatch(
    gateway: tuple[FastAPI, FakeProviders],
    anthropic_key: str,
    provider_key: str,
    credential: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app, upstream = gateway
    keys = {"invalid": "z" * 43, "anthropic": anthropic_key, "openai": provider_key}
    headers = {"Authorization": f"Bearer {keys[credential]}"} if credential else {}
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=headers, json=INPUT)
    assert_error(response, 401, "INVALID_API_KEY")
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert upstream.attempts == []
    entry = terminal_event(caplog, response)
    assert entry["phase"] == "authentication" and "provider" not in entry


@pytest.mark.parametrize(
    ("overrides", "status", "code"),
    [
        ({"temperature": 0}, 422, "UNSUPPORTED_FEATURE"),
        ({"stream": True}, 422, "UNSUPPORTED_FEATURE"),
        (
            {"messages": [{"role": "developer", "content": "No rewrite"}]},
            422,
            "UNSUPPORTED_FEATURE",
        ),
        ({"messages": [{"role": "tool", "content": "Tool result"}]}, 422, "UNSUPPORTED_FEATURE"),
        (
            {"messages": [{"role": "user", "content": [{"type": "image"}]}]},
            422,
            "UNSUPPORTED_FEATURE",
        ),
        (
            {"messages": [{"role": "user", "content": [{"type": "thinking"}]}]},
            422,
            "UNSUPPORTED_FEATURE",
        ),
        (
            {"messages": [{"role": "user", "content": "x", "signature": "opaque"}]},
            422,
            "UNSUPPORTED_FEATURE",
        ),
        (
            {"messages": [{"role": "user", "content": "x", "cache_control": {}}]},
            422,
            "UNSUPPORTED_FEATURE",
        ),
        ({"messages": [{"role": "user", "content": None}]}, 422, "INVALID_REQUEST"),
        ({"messages": [{"role": "user"}]}, 422, "INVALID_REQUEST"),
        ({"tools": []}, 422, "UNSUPPORTED_FEATURE"),
        ({"response_format": {"type": "json_object"}}, 422, "UNSUPPORTED_FEATURE"),
        ({"top_p": 1}, 422, "UNSUPPORTED_FEATURE"),
        ({"top_k": 1}, 422, "UNSUPPORTED_FEATURE"),
        ({"max_tokens": 64}, 422, "UNSUPPORTED_FEATURE"),
        ({"max_completion_tokens": 8193}, 422, "INVALID_REQUEST"),
        ({"cache_control": {"type": "ephemeral"}}, 422, "UNSUPPORTED_FEATURE"),
        ({"base_url": "https://untrusted.invalid"}, 422, "UNSUPPORTED_FEATURE"),
        ({"model": "https://untrusted.invalid/v1"}, 400, "MODEL_NOT_CONFIGURED"),
        ({"model": "anthropic/unconfigured"}, 400, "MODEL_NOT_CONFIGURED"),
    ],
)
def test_unsupported_or_invalid_anthropic_requests_make_zero_attempts(
    gateway: tuple[FastAPI, FakeProviders],
    auth: dict[str, str],
    overrides: dict[str, object],
    status: int,
    code: str,
) -> None:
    app, upstream = gateway
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=INPUT | overrides)
    assert_error(response, status, code)
    assert upstream.attempts == []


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
        (529, 502, "UPSTREAM_UNAVAILABLE"),
        (307, 502, "UPSTREAM_INVALID_RESPONSE"),
    ],
)
def test_anthropic_statuses_are_sanitized_and_never_retried(
    gateway: tuple[FastAPI, FakeProviders],
    auth: dict[str, str],
    anthropic_key: str,
    provider_key: str,
    configured_gateway_key: str,
    caplog: pytest.LogCaptureFixture,
    upstream_status: int,
    status: int,
    code: str,
) -> None:
    app, upstream = gateway
    upstream.reply = lambda _: httpx2.Response(
        upstream_status,
        headers={
            "Retry-After": "31",
            "Location": "https://untrusted.invalid/redirect",
            "X-Provider-Private": anthropic_key,
        },
        json={"error": {"message": " ".join((PRIVATE_FAULT, anthropic_key, provider_key))}},
    )
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=INPUT)
    assert_error(response, status, code)
    (attempt,) = upstream.attempts
    assert str(attempt.url) == ANTHROPIC_URL
    assert response.headers.get("Retry-After") == ("31" if upstream_status == 429 else None)
    assert {"location", "x-provider-private"}.isdisjoint(response.headers.keys())
    entry = terminal_event(caplog, response)
    assert entry["event"] == "request.failed" and entry["provider"] == "anthropic"
    assert entry["error_code"] == code and entry["phase"] == "upstream_response"
    assert entry["upstream_status_code"] == upstream_status
    evidence = (
        response.text + repr(response.headers) + caplog.text + repr(caplog.records[-1].__dict__)
    )
    for value in (PRIVATE_FAULT, PROMPT, anthropic_key, provider_key, configured_gateway_key):
        assert value not in evidence


@pytest.mark.parametrize(
    ("values", "forwarded"),
    [
        (["Wed, 21 Oct 2026 07:28:00 GMT"], "Wed, 21 Oct 2026 07:28:00 GMT"),
        (["2", "3"], None),
        (["-1"], None),
        (["100000000000"], None),
        (["Tue, 21 Oct 2026 07:28:00 GMT"], None),
        (["unsafe-retry-header"], None),
    ],
)
def test_anthropic_retry_after_uses_shared_validation(
    gateway: tuple[FastAPI, FakeProviders],
    auth: dict[str, str],
    values: list[str],
    forwarded: str | None,
) -> None:
    app, upstream = gateway
    upstream.reply = lambda _: httpx2.Response(
        429, headers=[("Retry-After", item) for item in values]
    )
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=INPUT)
    assert_error(response, 429, "UPSTREAM_RATE_LIMITED")
    assert response.headers.get("Retry-After") == forwarded
    assert len(upstream.attempts) == 1


@pytest.mark.parametrize(
    ("fault", "status", "code", "phase"),
    [
        (httpx2.ConnectError, 502, "UPSTREAM_CONNECTION_FAILED", "upstream_connect"),
        (httpx2.ReadTimeout, 504, "UPSTREAM_TIMEOUT", "upstream_read"),
        (RuntimeError, 500, "INTERNAL_ERROR", "internal"),
    ],
)
def test_anthropic_transport_faults_have_one_attempt(
    gateway: tuple[FastAPI, FakeProviders],
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    fault: type[Exception],
    status: int,
    code: str,
    phase: str,
) -> None:
    app, upstream = gateway

    def raise_fault(_: httpx2.Request) -> httpx2.Response:
        raise fault(PRIVATE_FAULT)

    upstream.reply = raise_fault
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=INPUT)
    assert_error(response, status, code)
    assert PRIVATE_FAULT not in response.text + caplog.text
    assert len(upstream.attempts) == 1
    entry = terminal_event(caplog, response)
    assert entry["phase"] == phase and "upstream_status_code" not in entry


@pytest.mark.parametrize(
    ("content_type", "body", "code"),
    [
        ("application/json", b'{"malformed"', "UPSTREAM_INVALID_RESPONSE"),
        ("application/json", b'{"id": "msg_partial"}', "UPSTREAM_INVALID_RESPONSE"),
        ("text/plain", b"text", "UPSTREAM_INVALID_RESPONSE"),
        ("text/event-stream", b"data: event", "UPSTREAM_UNSUPPORTED_RESPONSE"),
        ("image/png", b"image-placeholder", "UPSTREAM_UNSUPPORTED_RESPONSE"),
    ],
)
def test_invalid_and_unsupported_provider_bodies_are_distinct(
    gateway: tuple[FastAPI, FakeProviders],
    auth: dict[str, str],
    content_type: str,
    body: bytes,
    code: str,
) -> None:
    app, upstream = gateway
    upstream.reply = lambda _: httpx2.Response(
        200, headers={"Content-Type": content_type}, content=body
    )
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=INPUT)
    assert_error(response, 502, code)
    assert len(upstream.attempts) == 1


@pytest.mark.parametrize("field", ["id", "content"])
def test_anthropic_credential_is_rejected_if_echoed_in_success(
    gateway: tuple[FastAPI, FakeProviders],
    auth: dict[str, str],
    anthropic_key: str,
    caplog: pytest.LogCaptureFixture,
    field: str,
) -> None:
    app, upstream = gateway
    raw = message(text=anthropic_key) if field == "content" else message() | {"id": anthropic_key}
    upstream.reply = lambda _: httpx2.Response(200, json=raw)
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=INPUT)
    assert_error(response, 502, "UPSTREAM_INVALID_RESPONSE")
    assert len(upstream.attempts) == 1
    assert anthropic_key not in response.text + caplog.text + repr(caplog.records[-1].__dict__)


def test_production_client_dials_anthropic_once_without_transport_retries(
    anthropic_env: str,
    auth: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connect = AsyncMock(side_effect=httpcore2.ConnectError(PRIVATE_FAULT))
    monkeypatch.setattr(httpcore2.AnyIOBackend, "connect_tcp", connect)
    with TestClient(create_app()) as client:
        response = client.post(CHAT_PATH, headers=auth, json=INPUT)
    assert_error(response, 502, "UPSTREAM_CONNECTION_FAILED")
    connect.assert_awaited_once()
    assert connect.await_args is not None
    assert connect.await_args.args == ("api.anthropic.com", 443)
    assert connect.await_args.kwargs["timeout"] == 5


def test_anthropic_total_deadline_includes_response_body(
    gateway: tuple[FastAPI, FakeProviders],
    auth: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app, upstream = gateway
    monkeypatch.setenv("TENSORSTAND_TOTAL_DEADLINE_S", "0.1")
    close_count = 0

    class StalledBody(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"{"
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            nonlocal close_count
            close_count += 1

    upstream.reply = lambda _: httpx2.Response(
        200, headers={"Content-Type": "application/json"}, stream=StalledBody()
    )
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=INPUT)
    assert_error(response, 504, "UPSTREAM_TIMEOUT")
    assert len(upstream.attempts) == close_count == 1
    entry = terminal_event(caplog, response)
    assert entry["phase"] == "upstream_deadline" and entry["upstream_status_code"] == 200


@pytest.mark.parametrize("model", [OPENAI_ALIAS, ANTHROPIC_ALIAS])
@pytest.mark.parametrize("deadline_expires", [False, True], ids=["cancel", "deadline"])
def test_json_response_is_released_when_interrupted_at_body_eof(
    gateway: tuple[FastAPI, FakeProviders],
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    deadline_expires: bool,
) -> None:
    app, upstream = gateway
    close_started, allow_close = asyncio.Event(), asyncio.Event()

    class HeldRelease(StreamingBody):
        async def aclose(self) -> None:
            close_started.set()
            await allow_close.wait()
            await super().aclose()

    payload = completion() if model == OPENAI_ALIAS else message()
    body = HeldRelease(json.dumps(payload).encode())
    upstream.reply = lambda _: body.response(headers={"Content-Type": "application/json"})

    async def run() -> httpx2.Response | None:
        deadline = asyncio.timeout(None)
        if deadline_expires:
            monkeypatch.setattr(transport, "timeout", lambda _: deadline)
        async with (
            app.router.lifespan_context(app),
            httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app), base_url="http://gateway"
            ) as client,
            asyncio.timeout(3),
        ):
            call = asyncio.create_task(
                client.post(CHAT_PATH, headers=auth, json=INPUT | {"model": model})
            )
            await close_started.wait()
            if deadline_expires:
                deadline.reschedule(asyncio.get_running_loop().time())
                await asyncio.sleep(0)
            else:
                call.cancel()
            allow_close.set()
            if deadline_expires:
                return await call
            with pytest.raises(asyncio.CancelledError):
                await call
            return None

    response = asyncio.run(run())
    assert body.closes == body.reads == len(upstream.attempts) == 1
    (record,) = [record for record in caplog.records if record.name == "tensorstand.requests"]
    entry = json.loads(JsonFormatter().format(record))
    assert entry["event"] == "request.failed" and entry["upstream_status_code"] == 200
    assert entry["model_alias"] == model and entry["stream_requested"] is False
    assert {"prompt_tokens", "completion_tokens", "total_tokens"}.isdisjoint(entry)
    if response is None:
        assert entry["error_code"] == "REQUEST_CANCELLED" and entry["status_code"] is None
        assert "phase" not in entry
    else:
        assert_error(response, 504, "UPSTREAM_TIMEOUT")
        assert entry["request_id"] == response.headers["X-Tensorstand-Request-ID"]
        assert entry["status_code"] == 504 and entry["phase"] == "upstream_deadline"


def assert_sdk_completion(result: SDKCompletion, alias: str) -> None:
    assert result.model == alias and result.object == "chat.completion"
    assert result.id == (MESSAGE_ID if alias == ANTHROPIC_ALIAS else "chatcmpl_fake")
    assert len(result.choices) == 1 and result.choices[0].index == 0
    assert result.choices[0].message.role == "assistant"
    assert result.choices[0].message.content == (
        ANTHROPIC_ANSWER if alias == ANTHROPIC_ALIAS else OPENAI_ANSWER
    )
    assert result.usage is not None
    assert result.usage.total_tokens == (33 if alias == ANTHROPIC_ALIAS else 10)


def test_official_sync_sdk_switches_providers_by_alias(
    gateway: tuple[FastAPI, FakeProviders],
    configured_gateway_key: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app, upstream = gateway
    with (
        caplog.at_level("INFO", logger="tensorstand.requests"),
        TestClient(app) as client,
        OpenAI(
            base_url="http://testserver/v1",
            api_key=configured_gateway_key,
            max_retries=0,
            http_client=client,
        ) as sdk,
    ):
        for alias in (OPENAI_ALIAS, ANTHROPIC_ALIAS):
            result = sdk.chat.completions.with_raw_response.create(
                model=alias,
                messages=[{"role": "user", "content": PROMPT}],
                max_completion_tokens=128,
            )
            assert_sdk_completion(result.parse(), alias)
            assert terminal_event(caplog, result.http_response)["model_alias"] == alias
    assert [str(request.url) for request in upstream.attempts] == [UPSTREAM_URL, ANTHROPIC_URL]
    assert json.loads(upstream.attempts[0].content)["max_completion_tokens"] == 128
    assert json.loads(upstream.attempts[1].content)["max_tokens"] == 128
    assert (upstream.opened, upstream.closed) == (1, 1)


def test_official_async_sdk_switches_providers_and_preserves_rejections(
    gateway: tuple[FastAPI, FakeProviders],
    configured_gateway_key: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app, upstream = gateway

    async def run() -> None:
        async with (
            app.router.lifespan_context(app),
            AsyncOpenAI(
                base_url="http://gateway/v1",
                api_key=configured_gateway_key,
                max_retries=0,
                http_client=httpx2.AsyncClient(transport=httpx2.ASGITransport(app)),
            ) as sdk,
        ):
            for alias in (ANTHROPIC_ALIAS, OPENAI_ALIAS):
                messages: list[ChatCompletionUserMessageParam] = [
                    {"role": "user", "content": PROMPT}
                ]
                result = await sdk.chat.completions.with_raw_response.create(
                    model=alias, messages=messages
                )
                assert_sdk_completion(result.parse(), alias)
                assert terminal_event(caplog, result.http_response)["model_alias"] == alias

                with pytest.raises(APIStatusError) as failure:
                    await sdk.chat.completions.create(
                        model=alias,
                        messages=messages,
                        extra_headers={"Authorization": f"Bearer {'x' * 43}"},
                    )
                assert_error(failure.value.response, 401, "INVALID_API_KEY")
                assert terminal_event(caplog, failure.value.response)["phase"] == "authentication"

    with caplog.at_level("INFO", logger="tensorstand.requests"):
        asyncio.run(run())
    assert [str(request.url) for request in upstream.attempts] == [ANTHROPIC_URL, UPSTREAM_URL]
    assert len([record for record in caplog.records if record.name == "tensorstand.requests"]) == 4


def test_mixed_provider_requests_correlate_independent_latency_and_outcomes(
    gateway: tuple[FastAPI, FakeProviders],
    auth: dict[str, str],
    anthropic_env: str,
    anthropic_key: str,
    provider_key: str,
    configured_gateway_key: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, upstream = gateway
    clock: ContextVar[float] = ContextVar("mixed_request_clock")
    monkeypatch.setattr(request_logging, "perf_counter", clock.get)
    count = 12

    async def run() -> list[httpx2.Response]:
        barrier = asyncio.Barrier(count)

        async def reply(request: httpx2.Request) -> httpx2.Response:
            number = int(json.loads(request.content)["messages"][0]["content"].removeprefix(PROMPT))
            await barrier.wait()
            clock.set(clock.get() + (number + 10) / 1000)
            if number == 1:
                return httpx2.Response(503, content=PRIVATE_FAULT)
            if str(request.url) == ANTHROPIC_URL:
                payload = message(text=f"{ANTHROPIC_ANSWER}-{number}")
                usage = {"input_tokens": number, "output_tokens": 1}
            else:
                payload = completion(text=f"{OPENAI_ANSWER}-{number}")
                usage = {
                    "prompt_tokens": number,
                    "completion_tokens": 1,
                    "total_tokens": number + 1,
                }
            payload.update(id=f"result-{number}", usage=usage)
            return httpx2.Response(200, json=payload)

        upstream.reply = reply
        async with (
            app.router.lifespan_context(app),
            httpx2.AsyncClient(transport=httpx2.ASGITransport(app)) as client,
            asyncio.timeout(5),
        ):

            async def send(number: int) -> httpx2.Response:
                clock.set(float(number))
                return await client.post(
                    f"http://gateway{CHAT_PATH}",
                    headers=auth | {"X-Request-ID": f"spoof-{number}"},
                    json={
                        "model": ANTHROPIC_ALIAS if number % 2 else OPENAI_ALIAS,
                        "messages": [{"role": "user", "content": f"{PROMPT}{number}"}],
                    },
                )

            return await asyncio.gather(*(send(number) for number in range(count)))

    with caplog.at_level("INFO", logger="tensorstand.requests"):
        responses = asyncio.run(run())
    assert len({item.headers["X-Tensorstand-Request-ID"] for item in responses}) == count
    assert len(upstream.attempts) == count
    assert sum(str(attempt.url) == ANTHROPIC_URL for attempt in upstream.attempts) == count // 2
    records = [record for record in caplog.records if record.name == "tensorstand.requests"]
    assert len(records) == count
    for number, response in enumerate(responses):
        entry = terminal_event(caplog, response)
        assert entry["provider"] == ("anthropic" if number % 2 else "openai")
        assert entry["model_alias"] == (ANTHROPIC_ALIAS if number % 2 else OPENAI_ALIAS)
        assert entry["upstream_model"] == (anthropic_env if number % 2 else UPSTREAM_MODEL)
        assert entry["duration_ms"] == number + 10
        if number == 1:
            assert_error(response, 502, "UPSTREAM_UNAVAILABLE")
            assert entry["event"] == "request.failed" and entry["upstream_status_code"] == 503
            assert "total_tokens" not in entry
        else:
            assert response.status_code == 200 and response.json()["id"] == f"result-{number}"
            assert entry["event"] == "request.completed" and entry["upstream_status_code"] == 200
            assert entry["prompt_tokens"] == number and entry["total_tokens"] == number + 1
    diagnostics = caplog.text + repr([record.__dict__ for record in records])
    for value in (
        PROMPT,
        PRIVATE_FAULT,
        ANTHROPIC_ANSWER,
        OPENAI_ANSWER,
        anthropic_key,
        provider_key,
        configured_gateway_key,
    ):
        assert value not in diagnostics
