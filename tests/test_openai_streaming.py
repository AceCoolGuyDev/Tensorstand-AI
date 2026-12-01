import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator

import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.types import Message, Scope, Send

from tensorstand import request_logging
from tensorstand.errors import ErrorCode, GatewayError
from tensorstand.main import create_app
from tensorstand.models import RequestContext
from tensorstand.providers.openai import stream_chunks, validate_chunk
from tensorstand.request_logging import JsonFormatter
from tests.fake_openai import (
    DONE,
    UPSTREAM_MODEL,
    USAGE,
    FakeOpenAI,
    StreamingBody,
    payload_fingerprint,
    sse_event,
    stream_chunk,
)
from tests.test_chat_completions import CHAT_PATH, MODEL_ALIAS, REQUEST, assert_chat_error

STREAM_REQUEST = {**REQUEST, "stream": True}
ROLE = sse_event(stream_chunk({"role": "assistant"}))
CONTENT = sse_event(stream_chunk({"content": "  Café 🐈\n"}))
FINISH = sse_event(stream_chunk(finish="length"))


@pytest.fixture
def upstream(configured_gateway_key: str, provider_key: str, anthropic_key: str) -> FakeOpenAI:
    return FakeOpenAI(
        provider_key=provider_key, gateway_keys=(configured_gateway_key, anthropic_key)
    )


@pytest.fixture
def app(configured_env: None, upstream: FakeOpenAI) -> FastAPI:
    return create_app(provider_transport=upstream)


@pytest.fixture
def auth(configured_gateway_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {configured_gateway_key}"}


@pytest.fixture(autouse=True)
def capture_events(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO", logger="tensorstand.requests")


def events(caplog: pytest.LogCaptureFixture) -> list[dict[str, object]]:
    return [
        json.loads(JsonFormatter().format(record))
        for record in caplog.records
        if record.name == "tensorstand.requests"
    ]


def wire_events(response: httpx2.Response) -> list[object]:
    assert response.content.endswith(b"\n\n")
    assert response.headers["content-type"].split(";")[0] == "text/event-stream"
    payloads = response.content[:-2].split(b"\n\n")
    assert all(part.startswith(b"data: ") and b"\n" not in part for part in payloads)
    return ["[DONE]" if part == DONE[:-2] else json.loads(part[6:]) for part in payloads]


@pytest.mark.parametrize(
    ("include_usage", "finish"), [(None, "stop"), (False, "content_filter"), (True, "length")]
)
def test_streaming_contract(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    include_usage: bool | None,
    finish: str,
) -> None:
    reported_model = f"{UPSTREAM_MODEL}-2024-07-18"
    extra: dict[str, object] = {"model": reported_model}
    if include_usage:
        extra["usage"] = None
    chunks = [
        stream_chunk({"role": "assistant"}) | extra,
        stream_chunk({"content": "  Café 🐈\n"}) | extra,
        stream_chunk({"content": " second  "}) | extra,
        stream_chunk(finish=finish) | extra,
    ]
    if include_usage:
        chunks.append(stream_chunk(choices=[], usage=USAGE, model=reported_model))
    wire = b": ping\n\n" + b"".join(sse_event(chunk) for chunk in chunks) + DONE
    wire = wire.replace(b"\n", b"\r\n")
    first = chunks[0].copy()
    first["obfuscation"] = "padding"
    first["system_fingerprint"] = "fp_fake"
    wire = wire.replace(sse_event(chunks[0]).replace(b"\n", b"\r\n"), sse_event(first))
    split = wire.index("🐈".encode()) + 1
    body = StreamingBody(wire[:9], wire[9:split], wire[split:])

    def reply(request: httpx2.Request) -> httpx2.Response:
        assert request.headers["accept"] == "text/event-stream"
        assert request.headers["accept-encoding"] == "identity"
        return body.response(headers={"Content-Type": "text/event-stream; charset=utf-8"})

    upstream.reply = reply
    payload = STREAM_REQUEST.copy()
    if include_usage is not None:
        payload["stream_options"] = {"include_usage": include_usage}
    with TestClient(app) as client:
        response = client.post(
            CHAT_PATH, headers=auth | {"Accept": "text/event-stream"}, json=payload
        )

    assert response.status_code == 200
    assert "no-cache" in response.headers["cache-control"]
    assert response.headers["x-tensorstand-request-id"] == response.headers["x-request-id"]
    assert wire_events(response) == [
        *(chunk | {"model": MODEL_ALIAS} for chunk in chunks),
        "[DONE]",
    ]
    (attempt,) = upstream.attempts
    assert attempt.payload_sha256 == payload_fingerprint(payload | {"model": UPSTREAM_MODEL})
    assert body.closes == 1


@pytest.mark.parametrize(
    ("fields", "status", "code"),
    [
        ({"stream_options": {"include_usage": "true"}}, 422, "INVALID_REQUEST"),
        ({"stream_options": {"include_usage": 1}}, 422, "INVALID_REQUEST"),
        ({"stream_options": {"include_usage": None}}, 422, "INVALID_REQUEST"),
        ({"stream_options": None}, 422, "INVALID_REQUEST"),
        ({"stream_options": []}, 422, "INVALID_REQUEST"),
        ({"stream_options": {"include_obfuscation": False}}, 422, "UNSUPPORTED_FEATURE"),
        ({"stream": False, "stream_options": {"include_usage": False}}, 422, "UNSUPPORTED_FEATURE"),
        ({"base_url": "https://other.invalid"}, 422, "UNSUPPORTED_FEATURE"),
        ({"tools": []}, 422, "UNSUPPORTED_FEATURE"),
        (
            {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
            422,
            "UNSUPPORTED_FEATURE",
        ),
        ({"model": "https://other.invalid"}, 400, "MODEL_NOT_CONFIGURED"),
        ({"messages": [{"role": "user", "content": "x" * 32_001}]}, 422, "INVALID_REQUEST"),
        ({"messages": [{"role": "user", "content": "x" * (256 * 1024)}]}, 422, "INVALID_REQUEST"),
    ],
)
def test_streaming_validation_runs_before_dispatch(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    fields: dict[str, object],
    status: int,
    code: str,
) -> None:
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=STREAM_REQUEST | fields)
    assert_chat_error(response, status, code, "invalid_request_error")
    assert not upstream.attempts


def test_streaming_authenticates_before_dispatch(app: FastAPI, upstream: FakeOpenAI) -> None:
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, json=STREAM_REQUEST)
    assert_chat_error(response, 401, "INVALID_API_KEY", "authentication_error")
    assert not upstream.attempts


def test_stream_requested_reflects_only_validated_chat_requests(
    app: FastAPI, auth: dict[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    with TestClient(app) as client:
        responses = [
            client.post(CHAT_PATH, json=STREAM_REQUEST),
            client.post(CHAT_PATH, headers=auth, json=REQUEST | {"stream": "true"}),
            client.post(CHAT_PATH, headers=auth, json=REQUEST),
            client.post(CHAT_PATH, headers=auth, json=REQUEST | {"stream": False}),
            client.post(CHAT_PATH, headers=auth, json=STREAM_REQUEST | {"model": "disabled"}),
        ]
    records = {entry["request_id"]: entry for entry in events(caplog)}
    assert len(records) == len(responses)
    assert [response.status_code for response in responses] == [401, 422, 200, 200, 400]
    unauthenticated, invalid, omitted, explicit, unresolved = [
        records[response.headers["x-tensorstand-request-id"]] for response in responses
    ]
    for record in (unauthenticated, invalid):
        assert "stream_requested" not in record
    for record in (omitted, explicit):
        assert record["stream_requested"] is False
    for record in (unauthenticated, invalid, omitted, explicit):
        assert "stream_outcome" not in record
    assert unresolved["stream_requested"] is True
    assert unresolved["stream_outcome"] == "failed_before_headers"
    assert "upstream_status_code" not in unresolved and "stream_stage" not in unresolved


@pytest.mark.parametrize(
    "frames",
    [
        (DONE,),
        (ROLE, DONE),
        (ROLE, CONTENT),
        (ROLE, CONTENT, FINISH),
        (ROLE, CONTENT, FINISH, b"data: [DONE]\n"),
        (ROLE, FINISH, FINISH, DONE),
        (ROLE, FINISH, CONTENT, DONE),
        (ROLE, sse_event(stream_chunk(index=1, finish="length")), DONE),
        (ROLE, sse_event(stream_chunk(id="chatcmpl_other", finish="length")), DONE),
        (ROLE, sse_event(stream_chunk(created=1795737601, finish="length")), DONE),
        (
            ROLE,
            sse_event(stream_chunk(model=f"{UPSTREAM_MODEL}-2024-07-18", finish="length")),
            DONE,
        ),
        (sse_event(stream_chunk(choices=[], usage=USAGE)), DONE),
        (ROLE, FINISH, sse_event(stream_chunk(choices=[], usage=None)), DONE),
        (ROLE, FINISH, sse_event(stream_chunk(choices=[], usage=USAGE)) * 2, DONE),
        (sse_event(stream_chunk({"content": "text"}, usage=USAGE)), FINISH, DONE),
        (ROLE, FINISH, b"data: [DONE]unexpected\n\n"),
    ],
    ids=[
        "leading-marker",
        "missing-finish",
        "content-eof",
        "finish-eof",
        "partial-marker",
        "duplicate-finish",
        "late-content",
        "different-index",
        "different-id",
        "different-timestamp",
        "different-model",
        "early-usage",
        "null-usage-only",
        "repeated-usage",
        "usage-on-choice",
        "invalid-marker",
    ],
)
def test_incomplete_provider_sequences_raise(frames: tuple[bytes, ...], provider_key: str) -> None:
    async def run() -> None:
        async def source() -> AsyncIterator[bytes]:
            for frame in frames:
                yield frame

        chunks = stream_chunks(
            source(),
            model=UPSTREAM_MODEL,
            alias=MODEL_ALIAS,
            credential=provider_key,
            include_usage=True,
            context=RequestContext("req_test"),
        )
        with pytest.raises(GatewayError) as exc:
            async for _ in chunks:
                pass
        assert exc.value.code is ErrorCode.UPSTREAM_INVALID_RESPONSE

    asyncio.run(run())


def test_missing_optional_usage_does_not_prevent_completion(
    app: FastAPI, upstream: FakeOpenAI, auth: dict[str, str]
) -> None:
    body = StreamingBody(ROLE, CONTENT, FINISH, DONE)
    upstream.reply = lambda _: body.response()
    payload = STREAM_REQUEST | {"stream_options": {"include_usage": True}}
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=payload)
    frames = wire_events(response)
    assert len(frames) == 4 and frames[-1] == "[DONE]"
    assert all(isinstance(frame, dict) and "usage" not in frame for frame in frames[:-1])
    assert body.closes == 1


@pytest.mark.parametrize(
    ("provider_status", "status", "code", "retry_after", "forwarded"),
    [
        (400, 400, "UPSTREAM_REJECTED_REQUEST", None, None),
        (401, 502, "UPSTREAM_AUTHENTICATION_FAILED", None, None),
        (403, 502, "UPSTREAM_AUTHENTICATION_FAILED", None, None),
        (429, 429, "UPSTREAM_RATE_LIMITED", "17", "17"),
        (
            429,
            429,
            "UPSTREAM_RATE_LIMITED",
            "Wed, 02 Dec 2026 12:00:00 GMT",
            "Wed, 02 Dec 2026 12:00:00 GMT",
        ),
        (429, 429, "UPSTREAM_RATE_LIMITED", "private-retry-canary", None),
        (500, 502, "UPSTREAM_UNAVAILABLE", None, None),
        (502, 502, "UPSTREAM_UNAVAILABLE", None, None),
        (503, 502, "UPSTREAM_UNAVAILABLE", "17", None),
        (307, 502, "UPSTREAM_INVALID_RESPONSE", None, None),
    ],
)
def test_streaming_provider_status_is_mapped_before_headers(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    provider_status: int,
    status: int,
    code: str,
    retry_after: str | None,
    forwarded: str | None,
) -> None:
    body = StreamingBody(b"private-error-body-canary")
    headers = {"Location": "https://other.invalid/"}
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    upstream.reply = lambda _: body.response(provider_status, headers)
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=STREAM_REQUEST)
    request_id = assert_chat_error(response, status, code, "upstream_error")
    assert response.headers.get("retry-after") == forwarded
    assert "location" not in response.headers
    assert len(upstream.attempts) == body.closes == 1 and body.reads == 0
    (entry,) = events(caplog)
    assert (entry["request_id"], entry["event"], entry["error_code"]) == (
        request_id,
        "request.failed",
        code,
    )
    assert (entry["status_code"], entry["upstream_status_code"]) == (status, provider_status)
    assert (entry["stream_outcome"], entry["stream_stage"]) == (
        "failed_before_headers",
        "upstream_headers",
    )
    assert "private-error-body-canary" not in response.text + repr(entry)
    assert entry["stream_requested"] is True and entry["chunks_forwarded"] == 0
    assert not {"ttft_ms", "last_provider_event_type"} & entry.keys()


@pytest.mark.parametrize(
    ("headers", "first", "code", "stage"),
    [
        (
            {"Content-Type": "application/json"},
            ROLE,
            "UPSTREAM_INVALID_RESPONSE",
            "upstream_headers",
        ),
        ({"Content-Encoding": "gzip"}, ROLE, "UPSTREAM_INVALID_RESPONSE", "upstream_headers"),
        (
            {},
            b"data: private-malformed-event-canary\n\n",
            "UPSTREAM_INVALID_RESPONSE",
            "first_event",
        ),
        ({}, b"data: " + b"x" * (64 * 1024), "UPSTREAM_INVALID_RESPONSE", "first_event"),
        ({}, b": only a comment\n\n", "UPSTREAM_INVALID_RESPONSE", "first_event"),
        ({}, DONE, "UPSTREAM_INVALID_RESPONSE", "first_event"),
        (
            {},
            sse_event(stream_chunk({"tool_calls": [{"index": 0}]})),
            "UPSTREAM_UNSUPPORTED_RESPONSE",
            "first_event",
        ),
        (
            {},
            sse_event(stream_chunk(model="unconfigured-model")),
            "UPSTREAM_INVALID_RESPONSE",
            "first_event",
        ),
    ],
)
def test_preflight_requires_sse_and_a_supported_first_event(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    headers: dict[str, str],
    first: bytes,
    code: str,
    stage: str,
) -> None:
    body = StreamingBody(first)
    upstream.reply = lambda _: body.response(headers=headers)
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=STREAM_REQUEST)
    assert_chat_error(response, 502, code, "upstream_error")
    (entry,) = events(caplog)
    assert (entry["stream_outcome"], entry["stream_stage"]) == ("failed_before_headers", stage)
    assert b"[DONE]" not in response.content
    assert "private-malformed-event-canary" not in response.text + repr(entry)
    assert len(upstream.attempts) == body.closes == 1
    assert body.reads == (0 if headers else 1)


@pytest.mark.parametrize(
    ("fault", "status", "code", "phase"),
    [
        (httpx2.ConnectError, 502, "UPSTREAM_CONNECTION_FAILED", "upstream_connect"),
        (httpx2.ConnectTimeout, 504, "UPSTREAM_TIMEOUT", "upstream_connect"),
        (httpx2.ReadTimeout, 504, "UPSTREAM_TIMEOUT", "upstream_read"),
        (httpx2.PoolTimeout, 504, "UPSTREAM_TIMEOUT", "upstream_pool"),
        (httpx2.WriteTimeout, 504, "UPSTREAM_TIMEOUT", "upstream_write"),
        (RuntimeError, 500, "INTERNAL_ERROR", "internal"),
    ],
)
def test_streaming_transport_faults_before_upstream_headers(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    fault: type[Exception],
    status: int,
    code: str,
    phase: str,
) -> None:
    def raise_fault(_: httpx2.Request) -> httpx2.Response:
        raise fault("private-transport-fault-canary")

    upstream.reply = raise_fault
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=STREAM_REQUEST)
    assert_chat_error(
        response, status, code, "internal_error" if status == 500 else "upstream_error"
    )
    (entry,) = events(caplog)
    assert "upstream_status_code" not in entry
    assert (entry["phase"], entry["stream_outcome"], entry["stream_stage"]) == (
        phase,
        "failed_before_headers",
        "upstream_headers",
    )
    assert len(upstream.attempts) == 1
    assert "private-transport-fault-canary" not in response.text + repr(entry)


@pytest.mark.parametrize("first_event", [False, True], ids=["headers", "first-event"])
def test_total_deadline_before_sse_headers(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    first_event: bool,
) -> None:
    monkeypatch.setenv("TENSORSTAND_TOTAL_DEADLINE_S", "0.08")

    async def keepalives() -> AsyncGenerator[bytes, None]:
        while True:
            yield b": keepalive\n\n"
            await asyncio.sleep(0.01)

    body = StreamingBody(tail=keepalives())

    async def reply(_: httpx2.Request) -> httpx2.Response:
        if not first_event:
            await asyncio.Event().wait()
        return body.response()

    upstream.reply = reply
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=STREAM_REQUEST)
    assert_chat_error(response, 504, "UPSTREAM_TIMEOUT", "upstream_error")
    assert len(upstream.attempts) == 1
    (entry,) = events(caplog)
    assert entry["phase"] == "upstream_deadline"
    assert entry["stream_outcome"] == "failed_before_headers"
    assert entry["stream_stage"] == ("first_event" if first_event else "upstream_headers")
    if first_event:
        assert entry["upstream_status_code"] == 200 and body.closes == 1 and body.reads > 0
    else:
        assert "upstream_status_code" not in entry and body.closes == 0


def assert_incomplete(
    response: httpx2.Response,
    caplog: pytest.LogCaptureFixture,
    body: StreamingBody,
    code: str,
    phase: str | None,
    *,
    finish: bool = False,
    stage: str = "body",
) -> None:
    assert response.status_code == 200
    expected = [stream_chunk({"role": "assistant"}), stream_chunk({"content": "  Café 🐈\n"})]
    if finish:
        expected.append(stream_chunk(finish="length"))
    assert wire_events(response) == [chunk | {"model": MODEL_ALIAS} for chunk in expected]
    (entry,) = events(caplog)
    assert entry["request_id"] == response.headers["x-tensorstand-request-id"]
    assert (
        entry["status_code"],
        entry["upstream_status_code"],
        entry["provider"],
        entry["model_alias"],
    ) == (200, 200, "openai", MODEL_ALIAS)
    assert (
        entry["event"],
        entry["stream_outcome"],
        entry["stream_stage"],
        entry["error_code"],
    ) == ("request.failed", "incomplete", stage, code)
    assert entry.get("phase") == phase
    assert entry["stream_requested"] is True and entry["chunks_forwarded"] == len(expected)
    assert isinstance(entry["ttft_ms"], float) and entry["ttft_ms"] >= 0
    assert entry["last_provider_event_type"] == (
        "done" if stage == "provider_done" else "finish" if finish else "content"
    )
    assert "total_tokens" not in entry
    assert body.closes == 1
    assert "private-" not in response.text + repr(entry) + caplog.text
    assert "Café" not in repr(entry) + caplog.text


@pytest.mark.parametrize(
    ("end", "code", "phase", "has_finish"),
    [
        ((), "UPSTREAM_INVALID_RESPONSE", "upstream_stream_eof", False),
        ((FINISH,), "UPSTREAM_INVALID_RESPONSE", "upstream_stream_eof", True),
        ((FINISH, b"data: [DONE]\r\n"), "UPSTREAM_INVALID_RESPONSE", "upstream_stream_eof", True),
        ((DONE,), "UPSTREAM_INVALID_RESPONSE", "upstream_response", False),
        (
            (b"data: private-bad-json-canary\n\n",),
            "UPSTREAM_INVALID_RESPONSE",
            "upstream_response",
            False,
        ),
        ((b"data: \xff\n\n",), "UPSTREAM_INVALID_RESPONSE", "upstream_response", False),
        (
            (b"data: " + b"x" * (64 * 1024),),
            "UPSTREAM_INVALID_RESPONSE",
            "upstream_response",
            False,
        ),
        (
            (sse_event(stream_chunk({"tool_calls": [{"index": 0, "id": "private-tool-canary"}]})),),
            "UPSTREAM_UNSUPPORTED_RESPONSE",
            "upstream_response",
            False,
        ),
        (
            (FINISH, sse_event(stream_chunk(choices=[], usage=USAGE)), DONE),
            "UPSTREAM_INVALID_RESPONSE",
            "upstream_response",
            True,
        ),
    ],
    ids=[
        "content-eof",
        "finish-eof",
        "partial-done",
        "no-finish",
        "json",
        "utf8",
        "oversized",
        "tool",
        "unrequested-usage",
    ],
)
def test_invalid_streams_close_without_synthetic_success(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    end: tuple[bytes, ...],
    code: str,
    phase: str,
    has_finish: bool,
) -> None:
    body = StreamingBody(ROLE, CONTENT, *end)
    upstream.reply = lambda _: body.response()
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=STREAM_REQUEST)
    assert len(upstream.attempts) == 1
    assert_incomplete(response, caplog, body, code, phase, finish=has_finish)


@pytest.mark.parametrize(
    ("fault", "code", "phase"),
    [
        (httpx2.ReadTimeout, "UPSTREAM_TIMEOUT", "upstream_read"),
        (httpx2.ReadError, "UPSTREAM_CONNECTION_FAILED", "upstream_read"),
        (httpx2.RemoteProtocolError, "UPSTREAM_CONNECTION_FAILED", None),
        (RuntimeError, "INTERNAL_ERROR", "internal"),
    ],
)
def test_streaming_transport_failures_retain_http_200(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    fault: type[Exception],
    code: str,
    phase: str | None,
) -> None:
    async def broken() -> AsyncGenerator[bytes, None]:
        yield b": keepalive\n\n"
        raise fault("private-midstream-fault-canary")

    body = StreamingBody(ROLE, CONTENT, tail=broken())
    upstream.reply = lambda _: body.response()
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=STREAM_REQUEST)
    assert len(upstream.attempts) == 1
    assert_incomplete(response, caplog, body, code, phase)


@pytest.mark.parametrize("has_content", [False, True], ids=["before-text", "after-text"])
def test_total_deadline_during_stream_ends_after_the_delivered_chunks(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    has_content: bool,
) -> None:
    monkeypatch.setenv("TENSORSTAND_TOTAL_DEADLINE_S", "0.08")

    async def stalled() -> AsyncGenerator[bytes, None]:
        yield b": keepalive\n\n"
        await asyncio.Event().wait()

    body = StreamingBody(ROLE, *((CONTENT,) if has_content else ()), tail=stalled())
    upstream.reply = lambda _: body.response()
    with TestClient(app) as client:
        response = client.post(
            CHAT_PATH,
            headers=auth,
            json=STREAM_REQUEST | {"stream_options": {"include_usage": True}},
        )
    assert len(upstream.attempts) == 1
    if has_content:
        assert_incomplete(response, caplog, body, "UPSTREAM_TIMEOUT", "upstream_deadline")
    else:
        assert response.status_code == 200 and len(wire_events(response)) == 1
        assert DONE not in response.content and body.closes == 1
        (entry,) = events(caplog)
        assert (
            entry["event"],
            entry["status_code"],
            entry["error_code"],
            entry["stream_outcome"],
        ) == ("request.failed", 200, "UPSTREAM_TIMEOUT", "incomplete")
        assert entry["chunks_forwarded"] == 1 and entry["last_provider_event_type"] == "role"
        assert not {"ttft_ms", "total_tokens"} & entry.keys()


class ASGIExchange:
    def __init__(self, auth: dict[str, str], payload: dict[str, object] | None = None) -> None:
        self.scope: Scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": CHAT_PATH,
            "query_string": b"",
            "headers": [(k.lower().encode(), v.encode()) for k, v in auth.items()]
            + [(b"content-type", b"application/json")],
        }
        self.messages: list[Message] = []
        self.body = json.dumps(STREAM_REQUEST if payload is None else payload).encode()
        self.disconnected = asyncio.Event()
        self._request_sent = False

    async def receive(self) -> Message:
        if not self._request_sent:
            self._request_sent = True
            return {"type": "http.request", "body": self.body, "more_body": False}
        await self.disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(self, message: Message) -> None:
        self.messages.append(message)

    async def run(self, app: FastAPI, send: Send | None = None) -> None:
        await app(self.scope, self.receive, send or self.send)

    @property
    def wire(self) -> bytes:
        return b"".join(message["body"] for message in self.messages if "body" in message)


@pytest.mark.parametrize(("first_handoff", "expected_ttft"), [(10.480, 480.0), (9.9, 0.0)])
def test_ttft_uses_request_entry_and_first_successful_content_handoff(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    first_handoff: float,
    expected_ttft: float,
) -> None:
    now = 10.0
    monkeypatch.setattr(request_logging, "perf_counter", lambda: now)
    payload = STREAM_REQUEST | {"stream_options": {"include_usage": True}}
    wire = StreamingBody(
        b": keepalive\n\n",
        ROLE,
        sse_event(stream_chunk({"content": ""})),
        sse_event(stream_chunk({"content": " "})),
        CONTENT,
        FINISH,
        sse_event(stream_chunk(choices=[], usage=USAGE)),
        DONE,
    )

    def reply(_: httpx2.Request) -> httpx2.Response:
        nonlocal now
        now = 10.15
        return wire.response()

    async def run() -> None:
        exchange = ASGIExchange(auth, payload)

        async def send(frame: Message) -> None:
            nonlocal now
            body = frame.get("body", b"")
            if frame["type"] == "http.response.start":
                now = 10.2
            elif b'"role":"assistant"' in body:
                now = 10.3
            elif b'"content":" "' in body:
                now = 10.4
                await asyncio.sleep(0)
                now = first_handoff
            elif body == DONE:
                now = 22.0
            else:
                now = 10.6
            assert events(caplog) == []
            await exchange.send(frame)

        async with app.router.lifespan_context(app):
            await exchange.run(app, send)
        assert exchange.wire.endswith(DONE) and wire.closes == 1

    upstream.reply = reply
    asyncio.run(run())
    (entry,) = events(caplog)
    assert (entry["ttft_ms"], entry["duration_ms"]) == (expected_ttft, 12_000.0)
    assert entry["event"] == "request.completed"


def test_stream_without_nonempty_text_omits_ttft_even_with_usage(
    app: FastAPI, upstream: FakeOpenAI, auth: dict[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    body = StreamingBody(
        b": keepalive\n\n",
        ROLE,
        sse_event(stream_chunk({"content": None})),
        FINISH,
        sse_event(stream_chunk(choices=[], usage=USAGE)),
        DONE,
    )
    upstream.reply = lambda _: body.response()
    with TestClient(app) as client:
        response = client.post(
            CHAT_PATH,
            headers=auth,
            json=STREAM_REQUEST | {"stream_options": {"include_usage": True}},
        )
    (entry,) = events(caplog)
    assert wire_events(response)[-1] == "[DONE]"
    assert entry["event"] == "request.completed" and entry["total_tokens"] == USAGE["total_tokens"]
    assert "ttft_ms" not in entry


@pytest.mark.parametrize(
    ("frames", "last_event", "count", "has_text"),
    [
        ((ROLE,), "role", 1, False),
        ((ROLE, CONTENT), "content", 2, True),
        ((ROLE, sse_event(stream_chunk({"content": ""}))), "other_supported", 2, False),
        ((sse_event(stream_chunk({"role": "assistant", "content": "first"})),), "content", 1, True),
        ((ROLE, FINISH), "finish", 2, False),
        ((ROLE, sse_event(stream_chunk({"content": "last"}, finish="stop"))), "finish", 2, True),
        (
            (ROLE, CONTENT, FINISH, sse_event(stream_chunk(choices=[], usage=USAGE))),
            "usage",
            4,
            True,
        ),
        (
            (ROLE, CONTENT, FINISH, sse_event(stream_chunk(choices=[], usage=USAGE)), DONE),
            "done",
            4,
            True,
        ),
    ],
    ids=[
        "role",
        "content",
        "empty",
        "role-and-content",
        "finish",
        "content-and-finish",
        "usage",
        "done",
    ],
)
def test_last_accepted_provider_event_and_forwarded_count(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    frames: tuple[bytes, ...],
    last_event: str,
    count: int,
    has_text: bool,
) -> None:
    wire = b"".join(frames) + b": keepalive is not completion progress\n\n"
    body = StreamingBody(*(wire[start : start + 7] for start in range(0, len(wire), 7)))
    upstream.reply = lambda _: body.response()
    payload = STREAM_REQUEST | {"stream_options": {"include_usage": True}}
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=payload)
    delivered = wire_events(response)
    complete = last_event == "done"
    assert len(delivered) == count + complete
    assert (delivered[-1] == "[DONE]") == complete
    (entry,) = events(caplog)
    assert (entry["last_provider_event_type"], entry["chunks_forwarded"]) == (last_event, count)
    assert entry["stream_requested"] is True and ("ttft_ms" in entry) == has_text
    assert entry["stream_outcome"] == ("completed" if complete else "incomplete")
    assert entry["request_id"] == response.headers["x-tensorstand-request-id"]
    assert body.reads > count and body.closes == len(upstream.attempts) == 1


@pytest.mark.parametrize("stage", ["upstream_headers", "first_event", "body"])
def test_receive_disconnect_cancels_upstream_and_joins_tasks(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    stage: str,
) -> None:
    async def run() -> None:
        exchange = ASGIExchange(auth)
        waiting, unwound = asyncio.Event(), asyncio.Event()

        async def stall() -> None:
            waiting.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                unwound.set()

        async def tail() -> AsyncGenerator[bytes, None]:
            yield b": waiting\n\n"
            await stall()

        body = StreamingBody(*((ROLE, CONTENT) if stage == "body" else ()), tail=tail())

        async def reply(_: httpx2.Request) -> httpx2.Response:
            if stage == "upstream_headers":
                await stall()
            return body.response()

        upstream.reply = reply
        async with app.router.lifespan_context(app):
            tasks_before = asyncio.all_tasks()
            request = asyncio.create_task(exchange.run(app))
            await asyncio.wait_for(waiting.wait(), 2)
            assert events(caplog) == []
            exchange.disconnected.set()
            await asyncio.wait_for(request, 0.5)
            assert asyncio.all_tasks() == tasks_before

        assert unwound.is_set() and len(upstream.attempts) == 1
        assert body.closes == (0 if stage == "upstream_headers" else 1)
        (entry,) = events(caplog)
        assert (
            entry["event"],
            entry["error_code"],
            entry["stream_outcome"],
            entry["stream_stage"],
        ) == ("request.failed", "CLIENT_DISCONNECTED", "client_disconnected", stage)
        assert entry["status_code"] == (200 if stage == "body" else None)
        assert b"[DONE]" not in exchange.wire
        if stage == "body":
            headers = httpx2.Headers(exchange.messages[0]["headers"])
            assert headers["x-tensorstand-request-id"] == entry["request_id"]
            assert "Café" in exchange.wire.decode()
        else:
            assert exchange.messages == []

    asyncio.run(run())


def test_cancelling_asgi_task_unwinds_and_is_reraised(
    app: FastAPI, upstream: FakeOpenAI, auth: dict[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    async def run() -> None:
        exchange = ASGIExchange(auth)
        waiting = asyncio.Event()

        async def tail() -> AsyncGenerator[bytes, None]:
            yield b": waiting\n\n"
            waiting.set()
            await asyncio.Event().wait()

        body = StreamingBody(ROLE, CONTENT, tail=tail())
        upstream.reply = lambda _: body.response()
        async with app.router.lifespan_context(app):
            before = asyncio.all_tasks()
            request = asyncio.create_task(exchange.run(app))
            await asyncio.wait_for(waiting.wait(), 2)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(request, 2)
            assert asyncio.all_tasks() == before
        assert body.closes == 1 and len(upstream.attempts) == 1
        assert b"[DONE]" not in exchange.wire
        (entry,) = events(caplog)
        assert (
            entry["event"],
            entry["stream_outcome"],
            entry["error_code"],
            entry["status_code"],
        ) == ("request.failed", "unknown", "REQUEST_CANCELLED", 200)

    asyncio.run(run())


def test_timeout_during_sse_header_handoff_is_unknown_without_observed_status(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TENSORSTAND_TOTAL_DEADLINE_S", "0.08")

    async def run() -> None:
        exchange = ASGIExchange(auth)
        body = StreamingBody(ROLE, CONTENT, FINISH, DONE)
        upstream.reply = lambda _: body.response()

        async def send(frame: Message) -> None:
            if frame["type"] == "http.response.start":
                await asyncio.Event().wait()
            await exchange.send(frame)

        async with app.router.lifespan_context(app):
            await asyncio.wait_for(exchange.run(app, send), 2)
        assert exchange.wire == b""
        assert body.reads == body.closes == len(upstream.attempts) == 1

    asyncio.run(run())
    (entry,) = events(caplog)
    assert entry["status_code"] is None and entry["upstream_status_code"] == 200
    assert (entry["event"], entry["stream_outcome"], entry["error_code"], entry["phase"]) == (
        "request.failed",
        "unknown",
        "UPSTREAM_TIMEOUT",
        "upstream_deadline",
    )
    assert entry["chunks_forwarded"] == 0 and entry["last_provider_event_type"] == "role"
    assert "ttft_ms" not in entry


def test_known_provider_failure_survives_request_cancellation_during_final_send(
    app: FastAPI, upstream: FakeOpenAI, auth: dict[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    async def run() -> None:
        exchange = ASGIExchange(auth)
        finishing = asyncio.Event()

        async def fail_read() -> AsyncGenerator[bytes, None]:
            yield b": stalled\n\n"
            raise httpx2.ReadTimeout("private-read-timeout-race")

        body = StreamingBody(ROLE, CONTENT, tail=fail_read())
        upstream.reply = lambda _: body.response()

        async def send(frame: Message) -> None:
            if frame.get("body") == b"":
                finishing.set()
                await asyncio.Event().wait()
            await exchange.send(frame)

        async with app.router.lifespan_context(app):
            request = asyncio.create_task(exchange.run(app, send))
            await asyncio.wait_for(finishing.wait(), 2)
            assert events(caplog) == [] and body.closes == 1
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(request, 2)
        assert DONE not in exchange.wire and len(upstream.attempts) == 1

    asyncio.run(run())
    (entry,) = events(caplog)
    assert (
        entry["event"],
        entry["status_code"],
        entry["stream_outcome"],
        entry["error_code"],
        entry["phase"],
    ) == ("request.failed", 200, "incomplete", "UPSTREAM_TIMEOUT", "upstream_read")
    assert entry["chunks_forwarded"] == 2 and entry["last_provider_event_type"] == "content"


@pytest.mark.parametrize("forwarded", [0, 1], ids=["role-write", "first-text-write"])
def test_send_disconnect_closes_a_suspended_upstream_iterator(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    forwarded: int,
) -> None:
    async def run() -> None:
        exchange = ASGIExchange(auth)
        exchange.scope["asgi"]["spec_version"] = "2.4"
        body = StreamingBody(ROLE, CONTENT, FINISH, DONE)
        upstream.reply = lambda _: body.response()

        async def send(frame: Message) -> None:
            if frame["type"] == "http.response.body" and len(exchange.messages) == 1 + forwarded:
                raise OSError("private-downstream-error-canary")
            await exchange.send(frame)

        async with app.router.lifespan_context(app):
            await exchange.run(app, send)
        assert body.reads == forwarded + 1 and body.closes == len(upstream.attempts) == 1
        (entry,) = events(caplog)
        assert (
            entry["event"],
            entry["stream_outcome"],
            entry["error_code"],
            entry["status_code"],
        ) == ("request.failed", "client_disconnected", "CLIENT_DISCONNECTED", 200)
        assert entry["chunks_forwarded"] == forwarded and "ttft_ms" not in entry
        assert entry["last_provider_event_type"] == ("content" if forwarded else "role")
        assert "private-downstream-error-canary" not in repr(entry) + caplog.text

    asyncio.run(run())


@pytest.mark.parametrize("expired", [False, True], ids=["client-resumes", "deadline"])
def test_backpressure_stops_read_ahead_and_respects_deadline(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    expired: bool,
) -> None:
    if expired:
        monkeypatch.setenv("TENSORSTAND_TOTAL_DEADLINE_S", "0.15")

    async def run() -> None:
        exchange = ASGIExchange(auth)
        blocked, resume = asyncio.Event(), asyncio.Event()
        body = StreamingBody(ROLE, CONTENT, FINISH, DONE)
        upstream.reply = lambda _: body.response()

        async def send(frame: Message) -> None:
            if frame.get("more_body") and not blocked.is_set():
                blocked.set()
                await resume.wait()
            if expired and frame.get("body") == b"":
                # Force the server to abort when even the failure's final write is blocked.
                await resume.wait()
            await exchange.send(frame)

        async with app.router.lifespan_context(app):
            request = asyncio.create_task(exchange.run(app, send))
            await asyncio.wait_for(blocked.wait(), 2)
            assert body.reads == 1 and body.closes == 0 and events(caplog) == []
            if expired:
                await asyncio.wait_for(body.closed.wait(), 2)
                with pytest.raises(RuntimeError, match="Response failed after it started"):
                    await asyncio.wait_for(request, 2)
            else:
                resume.set()
                await asyncio.wait_for(request, 2)

        assert body.closes == len(upstream.attempts) == 1
        (entry,) = events(caplog)
        assert entry["status_code"] == 200
        if expired:
            assert body.reads == 1 and exchange.wire == b""
            assert (
                entry["event"],
                entry["stream_outcome"],
                entry["error_code"],
                entry["phase"],
            ) == ("request.failed", "incomplete", "UPSTREAM_TIMEOUT", "upstream_deadline")
        else:
            assert body.reads == 4 and exchange.wire.endswith(DONE)
            assert (entry["event"], entry["stream_outcome"], entry["stream_stage"]) == (
                "request.completed",
                "completed",
                "provider_done",
            )

    asyncio.run(run())


@pytest.mark.parametrize("complete", [False, True], ids=["eof", "verified-done"])
@pytest.mark.parametrize(
    "cancel_parent", [False, True], ids=["client-only", "racing-parent-cancel"]
)
def test_disconnect_during_upstream_close_still_releases_the_response(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    complete: bool,
    cancel_parent: bool,
) -> None:
    async def run() -> None:
        exchange = ASGIExchange(auth)
        closing, release_close = asyncio.Event(), asyncio.Event()

        class DelayedClose(StreamingBody):
            async def aclose(self) -> None:
                closing.set()
                await release_close.wait()
                await super().aclose()

        body = DelayedClose(ROLE, CONTENT, *((FINISH, DONE) if complete else ()))
        upstream.reply = lambda _: body.response()
        async with app.router.lifespan_context(app):
            before = asyncio.all_tasks()
            request = asyncio.create_task(exchange.run(app))
            await asyncio.wait_for(closing.wait(), 2)
            exchange.disconnected.set()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            if cancel_parent:
                request.cancel()
                await asyncio.sleep(0)
            assert events(caplog) == []
            release_close.set()
            if cancel_parent:
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(request, 2)
            else:
                await asyncio.wait_for(request, 2)
            assert asyncio.all_tasks() == before

        assert body.closes == len(upstream.attempts) == 1
        assert b"[DONE]" not in exchange.wire
        (entry,) = events(caplog)
        assert (entry["event"], entry["stream_outcome"], entry["error_code"]) == (
            "request.failed",
            "client_disconnected",
            "CLIENT_DISCONNECTED",
        )
        assert entry["last_provider_event_type"] == ("done" if complete else "content")
        assert entry["chunks_forwarded"] == (3 if complete else 2)

    asyncio.run(run())


def test_provider_credential_echo_split_across_deltas_stops_stream(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    provider_key: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    first, second = provider_key[:20], provider_key[20:]
    body = StreamingBody(
        ROLE,
        sse_event(stream_chunk({"content": first})),
        sse_event(stream_chunk({"content": second})),
        FINISH,
        DONE,
    )
    upstream.reply = lambda _: body.response()
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=STREAM_REQUEST)

    assert response.status_code == 200 and len(wire_events(response)) == 2
    assert second not in response.text and "[DONE]" not in response.text
    (entry,) = events(caplog)
    assert (entry["event"], entry["error_code"]) == ("request.failed", "UPSTREAM_INVALID_RESPONSE")
    assert first not in repr(entry) + caplog.text and second not in repr(entry) + caplog.text
    assert body.reads == 3 and body.closes == len(upstream.attempts) == 1


@pytest.mark.parametrize(
    "chunk",
    [
        stream_chunk({"function_call": {"name": "unsupported"}}),
        stream_chunk({"reasoning_content": "unsupported"}),
        stream_chunk({"audio": {"data": "unsupported"}}),
        stream_chunk({"image": {"data": "unsupported"}}),
        stream_chunk({"video": {"data": "unsupported"}}),
        stream_chunk({"content": [{"type": "text", "text": "unsupported"}]}),
        stream_chunk({"refusal": "unsupported"}),
        stream_chunk({"unknown": 1}),
        stream_chunk(moderation={"input": {}, "output": {}}),
        stream_chunk(finish="function_call"),
        stream_chunk(finish="tool_calls"),
        stream_chunk(choices=[{}, {}]),
        stream_chunk(choices=[], usage=USAGE | {"prompt_tokens_details": {"image_tokens": 1}}),
    ],
)
def test_meaningful_unsupported_chunk_data_is_rejected(chunk: dict[str, object]) -> None:
    with pytest.raises(GatewayError) as exc:
        validate_chunk(json.dumps(chunk).encode())
    assert exc.value.code is ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE


@pytest.mark.parametrize(
    "chunk",
    [
        stream_chunk(object="chat.completion"),
        stream_chunk(id=" "),
        stream_chunk(created=-1),
        stream_chunk(created=True),
        stream_chunk(choices=[{"index": "0", "delta": {}}]),
        stream_chunk(choices=[{"index": 0, "delta": None}]),
        stream_chunk({"content": 7}),
        stream_chunk({"content": "\ud800"}),
        stream_chunk(choices=[], usage={"prompt_tokens": 4, "completion_tokens": 6}),
        stream_chunk(choices=[], usage=USAGE | {"total_tokens": 11}),
        stream_chunk(choices=[], usage=USAGE | {"completion_tokens": True}),
        stream_chunk(choices=[], usage=USAGE | {"prompt_tokens": -1}),
        stream_chunk(
            choices=[], usage=USAGE | {"completion_tokens_details": {"reasoning_tokens": -1}}
        ),
        stream_chunk(choices=[], usage=USAGE | {"completion_tokens_details": {"unknown": 1}}),
        stream_chunk(obfuscation=[]),
    ],
)
def test_malformed_chunk_and_usage_are_rejected(chunk: dict[str, object]) -> None:
    with pytest.raises(GatewayError) as exc:
        validate_chunk(json.dumps(chunk).encode())
    assert exc.value.code is ErrorCode.UPSTREAM_INVALID_RESPONSE


@pytest.mark.parametrize("complete", [True, False], ids=["verified-done", "usage-before-eof"])
def test_usage_preserves_reported_breakdown_even_if_later_interrupted(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    complete: bool,
) -> None:
    reported_usage = USAGE | {
        "prompt_tokens_details": {"cached_tokens": 2},
        "completion_tokens_details": {"reasoning_tokens": 1, "audio_tokens": 0},
    }
    usage = sse_event(stream_chunk(choices=[], usage=reported_usage))
    body = StreamingBody(ROLE, CONTENT, FINISH, usage, *((DONE, b"unread") if complete else ()))
    upstream.reply = lambda _: body.response()
    with TestClient(app) as client:
        response = client.post(
            CHAT_PATH,
            headers=auth,
            json=STREAM_REQUEST | {"stream_options": {"include_usage": True}},
        )
    frames = wire_events(response)
    assert frames[3] == stream_chunk(choices=[], usage=reported_usage, model=MODEL_ALIAS)
    assert frames[4:] == (["[DONE]"] if complete else [])
    (entry,) = events(caplog)
    assert (entry["event"], entry["stream_outcome"]) == (
        ("request.completed", "completed") if complete else ("request.failed", "incomplete")
    )
    assert {key: entry[key] for key in USAGE} == USAGE
    assert "completion_tokens_details" not in entry
    assert body.reads == (5 if complete else 4) and body.closes == 1


def test_typed_close_error_after_provider_done_fails_the_stream(
    app: FastAPI, upstream: FakeOpenAI, auth: dict[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    class BrokenClose(StreamingBody):
        async def aclose(self) -> None:
            await super().aclose()
            raise httpx2.CloseError("private-upstream-close-fault")

    body = BrokenClose(ROLE, CONTENT, FINISH, DONE)
    upstream.reply = lambda _: body.response()
    with TestClient(app) as client:
        response = client.post(CHAT_PATH, headers=auth, json=STREAM_REQUEST)
    assert_incomplete(
        response,
        caplog,
        body,
        "UPSTREAM_CONNECTION_FAILED",
        None,
        finish=True,
        stage="provider_done",
    )


@pytest.mark.parametrize("fault", ["preflight-body", "malformed-sse", "raw-exception"])
def test_stream_diagnostics_allowlist_excludes_sensitive_canaries_and_injected_fields(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    configured_gateway_key: str,
    provider_key: str,
    anthropic_key: str,
    fault: str,
) -> None:
    secrets = (configured_gateway_key, provider_key, anthropic_key)
    prompt = "private-diagnostics-prompt"
    output = "private-diagnostics-output"
    private_header = "private-diagnostics-header"
    upstream_error = "private-diagnostics-error-body"
    private_exception = "private-diagnostics-exception"
    event_name = "private-diagnostics-event-name"
    injected_key = "private_diagnostics_injected_key"
    injection = {
        injected_key: "\n\x00\x1b" + " ".join((*secrets, prompt, output, upstream_error)),
        "event": "request.completed",
        "last_provider_event_type": event_name,
    }
    supported_content = sse_event(stream_chunk({"content": output}))

    async def fail() -> AsyncGenerator[bytes, None]:
        yield b": keepalive\n\n"
        raise RuntimeError(private_exception + " " + repr(injection))

    if fault == "preflight-body":
        body = StreamingBody(json.dumps(injection).encode())
    elif fault == "malformed-sse":
        frame = f"event: {event_name}\r\n".encode() + sse_event(injection)
        body = StreamingBody(ROLE, supported_content, frame)
    else:
        body = StreamingBody(ROLE, supported_content, tail=fail())
    upstream.reply = lambda _: body.response(429 if fault == "preflight-body" else 200)

    with TestClient(app) as client:
        response = client.post(
            CHAT_PATH,
            headers=auth | {"x-request-id": private_header},
            json=STREAM_REQUEST | {"messages": [{"role": "user", "content": prompt}]},
        )

    (entry,) = events(caplog)
    assert entry["event"] == "request.failed"
    assert entry["request_id"] == response.headers["x-tensorstand-request-id"]
    assert entry.keys() <= {
        "timestamp",
        "level",
        "logger",
        "event",
        "method",
        "route",
        "request_id",
        "status_code",
        "duration_ms",
        "error_code",
        "phase",
        "provider",
        "model_alias",
        "upstream_model",
        "upstream_status_code",
        "stream_requested",
        "stream_outcome",
        "stream_stage",
        "ttft_ms",
        "chunks_forwarded",
        "last_provider_event_type",
    }
    forbidden = (
        *secrets,
        prompt,
        private_header,
        upstream_error,
        private_exception,
        event_name,
        injected_key,
    )
    assert all(canary not in repr(entry) + caplog.text for canary in (*forbidden, output))
    assert all(canary not in response.text for canary in forbidden)
    if fault == "preflight-body":
        assert_chat_error(response, 429, "UPSTREAM_RATE_LIMITED", "upstream_error")
        assert output not in response.text and body.reads == 0
        assert entry["chunks_forwarded"] == 0 and "last_provider_event_type" not in entry
    else:
        assert response.status_code == 200 and DONE not in response.content
        assert output in response.text
        assert entry["chunks_forwarded"] == 2 and entry["last_provider_event_type"] == "content"
        assert entry["error_code"] == (
            "UPSTREAM_INVALID_RESPONSE" if fault == "malformed-sse" else "INTERNAL_ERROR"
        )
    assert len(upstream.attempts) == body.closes == 1


def test_terminal_log_sink_failure_does_not_repeat_inference_or_cleanup(
    app: FastAPI, upstream: FakeOpenAI, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    emissions = 0

    def fail_log(level: int, message: str, *, extra: dict[str, object]) -> None:
        nonlocal emissions
        emissions += 1
        assert message == "request.completed" and extra["stream_outcome"] == "completed"
        raise RuntimeError("synthetic log sink failure")

    monkeypatch.setattr(request_logging.logger, "log", fail_log)

    async def run() -> None:
        exchange = ASGIExchange(auth)
        body = StreamingBody(ROLE, CONTENT, FINISH, DONE)
        upstream.reply = lambda _: body.response()
        async with app.router.lifespan_context(app):
            with pytest.raises(RuntimeError, match="synthetic log sink failure"):
                await exchange.run(app)
        assert (
            exchange.wire.endswith(DONE) and body.closes == len(upstream.attempts) == emissions == 1
        )
        assert "request_context" not in exchange.scope["state"]

    asyncio.run(run())


@pytest.mark.parametrize(
    ("scenario", "status", "outcome", "count", "last_event", "error_code"),
    [
        ("completed", 200, "completed", 4, "done", None),
        ("rate-limit", 429, "failed_before_headers", 0, None, "UPSTREAM_RATE_LIMITED"),
        ("stalled", 200, "incomplete", 7, "content", "UPSTREAM_TIMEOUT"),
        ("disconnected", 200, "client_disconnected", 4, "content", "CLIENT_DISCONNECTED"),
    ],
    ids=["completed", "rate-limit", "stalled", "disconnected"],
)
def test_offline_stream_diagnostics_demo(
    app: FastAPI,
    upstream: FakeOpenAI,
    auth: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    status: int,
    outcome: str,
    count: int,
    last_event: str | None,
    error_code: str | None,
) -> None:
    if scenario == "stalled":
        monkeypatch.setenv("TENSORSTAND_TOTAL_DEADLINE_S", "0.10")

    async def run() -> ASGIExchange:
        payload = STREAM_REQUEST | {"stream_options": {"include_usage": True}}
        exchange = ASGIExchange(auth, payload)
        waiting = asyncio.Event()

        async def stop_progress() -> AsyncGenerator[bytes, None]:
            yield b": keepalive\n\n"
            waiting.set()
            await asyncio.Event().wait()

        if scenario == "completed":
            body = StreamingBody(
                ROLE, CONTENT, FINISH, sse_event(stream_chunk(choices=[], usage=USAGE)), DONE
            )
        elif scenario == "rate-limit":
            body = StreamingBody(b"private-demo-provider-error")
        else:
            body = StreamingBody(ROLE, *([CONTENT] * (count - 1)), tail=stop_progress())
        upstream.reply = lambda _: body.response(429 if scenario == "rate-limit" else 200)

        async with app.router.lifespan_context(app):
            if scenario == "disconnected":
                request = asyncio.create_task(exchange.run(app))
                await asyncio.wait_for(waiting.wait(), 2)
                exchange.disconnected.set()
                await asyncio.wait_for(request, 2)
            else:
                await exchange.run(app)
        assert body.closes == len(upstream.attempts) == 1
        return exchange

    exchange = asyncio.run(run())
    start = exchange.messages[0]
    request_id = httpx2.Headers(start["headers"])["x-tensorstand-request-id"]
    (entry,) = events(caplog)
    assert start["status"] == status == entry["status_code"]
    assert entry["request_id"] == request_id
    assert entry["event"] == ("request.completed" if outcome == "completed" else "request.failed")
    assert entry["stream_outcome"] == outcome and entry.get("error_code") == error_code
    assert (
        entry["chunks_forwarded"] == count and entry.get("last_provider_event_type") == last_event
    )
    assert entry["upstream_status_code"] == status and entry["stream_requested"] is True
    assert ("ttft_ms" in entry) == (count > 0)
    assert (DONE in exchange.wire) == (outcome == "completed")
    assert "private-" not in repr(entry)
    print(json.dumps({"case": scenario, "client_status": status, "client_request_id": request_id}))
    print(json.dumps(entry))
