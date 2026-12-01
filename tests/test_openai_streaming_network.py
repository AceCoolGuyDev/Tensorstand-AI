import asyncio
import json
import socket
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import Any

import httpcore2
import httpx2
import pytest
import uvicorn
from fastapi import FastAPI
from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletionChunk, ChatCompletionUserMessageParam

from tensorstand import request_logging
from tensorstand.main import create_app
from tests.fake_anthropic import ANTHROPIC_URL, message
from tests.fake_openai import (
    DONE,
    USAGE,
    FakeOpenAI,
    StreamingBody,
    completion,
    sse_event,
    stream_chunk,
)
from tests.test_anthropic_gateway import FakeProviders
from tests.test_chat_completions import CHAT_PATH, MODEL_ALIAS
from tests.test_openai_streaming import CONTENT, FINISH, ROLE, events, wire_events

CONNECT_ASYNC = httpcore2.AnyIOBackend.connect_tcp
CONNECT_SYNC = httpcore2.SyncBackend.connect_tcp
ANTHROPIC_ALIAS = "anthropic/default"
SDK_MESSAGES: list[ChatCompletionUserMessageParam] = [
    {"role": "user", "content": "Offline SDK canary"}
]


@asynccontextmanager
async def loopback_server(app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[str]:
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener,
        monkeypatch.context() as patch,
    ):
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

        # Keep the suite's network guard in place for every destination except this socket.
        async def dial_async(
            self: httpcore2.AnyIOBackend, host: str, port: int, **options: Any
        ) -> httpcore2.AsyncNetworkStream:
            assert (host, port) == listener.getsockname()
            return await CONNECT_ASYNC(self, host, port, **options)

        def dial_sync(
            self: httpcore2.SyncBackend, host: str, port: int, **options: Any
        ) -> httpcore2.NetworkStream:
            assert (host, port) == listener.getsockname()
            return CONNECT_SYNC(self, host, port, **options)

        patch.setattr(httpcore2.AnyIOBackend, "connect_tcp", dial_async)
        patch.setattr(httpcore2.SyncBackend, "connect_tcp", dial_sync)
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                log_config=None,
                access_log=False,
                http="h11",
                lifespan="on",
                timeout_graceful_shutdown=2,
            )
        )
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(3):
                while not server.started:
                    if task.done():
                        task.result()
                        pytest.fail("Loopback Uvicorn server exited before starting")
                    await asyncio.sleep(0.005)
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 4)


def sync_chunks(
    base_url: str, key: str, early_content: Callable[[], None]
) -> tuple[str, list[ChatCompletionChunk]]:
    with (
        OpenAI(
            base_url=f"{base_url}/v1",
            api_key=key,
            max_retries=0,
            http_client=httpx2.Client(trust_env=False, timeout=3, follow_redirects=False),
        ) as sdk,
        sdk.chat.completions.create(
            model=MODEL_ALIAS,
            messages=SDK_MESSAGES,
            stream=True,
            stream_options={"include_usage": True},
        ) as stream,
    ):
        assert stream.response.status_code == 200
        received = []
        for chunk in stream:
            received.append(chunk)
            if chunk.choices and chunk.choices[0].delta.content:
                early_content()
        return stream.response.headers["x-tensorstand-request-id"], received


async def async_chunks(
    base_url: str, key: str, early_content: Callable[[], None]
) -> tuple[str, list[ChatCompletionChunk]]:
    async with AsyncOpenAI(
        base_url=f"{base_url}/v1",
        api_key=key,
        max_retries=0,
        http_client=httpx2.AsyncClient(trust_env=False, timeout=3, follow_redirects=False),
    ) as sdk:
        stream = await sdk.chat.completions.create(
            model=MODEL_ALIAS,
            messages=SDK_MESSAGES,
            stream=True,
            stream_options={"include_usage": True},
        )
        async with stream:
            assert stream.response.status_code == 200
            received = []
            async for chunk in stream:
                received.append(chunk)
                if chunk.choices and chunk.choices[0].delta.content:
                    early_content()
            return stream.response.headers["x-tensorstand-request-id"], received


@pytest.mark.parametrize("sync", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize("end", ["complete", "content-eof", "finish-eof"])
def test_official_sdk_reads_live_chunks_and_exposes_truncated_eof(
    configured_env: None,
    configured_gateway_key: str,
    provider_key: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    sync: bool,
    end: str,
) -> None:
    caplog.set_level("INFO", logger="tensorstand.requests")
    upstream = FakeOpenAI(provider_key=provider_key, gateway_keys=(configured_gateway_key,))
    app = create_app(provider_transport=upstream)

    async def run() -> tuple[str, list[ChatCompletionChunk]]:
        received_content, allow_finish = asyncio.Event(), asyncio.Event()
        loop = asyncio.get_running_loop()

        def receive_from_thread() -> None:
            loop.call_soon_threadsafe(received_content.set)

        async def later() -> AsyncGenerator[bytes, None]:
            await allow_finish.wait()
            if end != "content-eof":
                yield FINISH
            if end == "complete":
                yield sse_event(stream_chunk(choices=[], usage=USAGE))
                yield DONE

        body = StreamingBody(ROLE, CONTENT, tail=later())
        upstream.reply = lambda _: body.response()
        async with loopback_server(app, monkeypatch) as url:
            call = (
                asyncio.to_thread(
                    sync_chunks,
                    url,
                    configured_gateway_key,
                    receive_from_thread,
                )
                if sync
                else async_chunks(url, configured_gateway_key, received_content.set)
            )
            client = asyncio.create_task(call)
            try:
                await asyncio.wait_for(received_content.wait(), 2)
                assert body.reads == 2 and body.closes == 0 and events(caplog) == []
            finally:
                allow_finish.set()
                result = await asyncio.wait_for(client, 4)
        assert body.closes == len(upstream.attempts) == 1
        return result

    request_id, received = asyncio.run(run())
    assert len(received) == {"complete": 4, "content-eof": 2, "finish-eof": 3}[end]
    assert all(
        chunk.id == "chatcmpl_fake_stream" and chunk.model == MODEL_ALIAS for chunk in received
    )
    assert received[0].choices[0].delta.role == "assistant"
    assert received[1].choices[0].delta.content == "  Café 🐈\n"
    (entry,) = events(caplog)
    assert entry["request_id"] == request_id and entry["status_code"] == 200
    assert entry["stream_requested"] is True and entry["chunks_forwarded"] == len(received)
    assert isinstance(entry["ttft_ms"], float) and entry["ttft_ms"] >= 0
    assert (
        entry["last_provider_event_type"]
        == {"complete": "done", "content-eof": "content", "finish-eof": "finish"}[end]
    )
    if end != "content-eof":
        assert received[2].choices[0].finish_reason == "length"
    if end == "complete":
        assert received[3].choices == [] and received[3].usage is not None
        assert received[3].usage.total_tokens == entry["total_tokens"] == USAGE["total_tokens"]
        assert (entry["event"], entry["stream_outcome"]) == ("request.completed", "completed")
    else:
        assert all(chunk.usage is None for chunk in received)
        assert entry["event"] == "request.failed" and entry["stream_outcome"] == "incomplete"
        assert entry["phase"] == "upstream_stream_eof" and "total_tokens" not in entry


def test_concurrent_requests_isolate_stream_progress_credentials_and_logs(
    anthropic_env: str,
    anthropic_key: str,
    configured_gateway_key: str,
    provider_key: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caplog.set_level("INFO", logger="tensorstand.requests")
    clock = ContextVar("synthetic_request_time", default=0.0)
    monkeypatch.setattr(request_logging, "perf_counter", clock.get)
    upstream = FakeProviders(configured_gateway_key, provider_key, anthropic_key, anthropic_env)
    app = create_app(provider_transport=upstream)
    auth = {"Authorization": f"Bearer {configured_gateway_key}"}
    response_ids: dict[int, str] = {}
    bodies: dict[int, StreamingBody] = {}
    prompts = [f"private-mixed-prompt-canary-{number:02}" for number in range(14)]
    answers = [f"private-mixed-answer-canary-{number:02}" for number in range(len(prompts))]

    async def run() -> None:
        all_dispatched = asyncio.Event()
        seen: set[int] = set()

        async def never_finishes() -> AsyncGenerator[bytes, None]:
            yield b": waiting\n\n"
            await asyncio.Event().wait()

        async def interrupted(fault: type[httpx2.TransportError]) -> AsyncGenerator[bytes, None]:
            yield b": waiting\n\n"
            raise fault("private-mixed-read-fault")

        async def reply(request: httpx2.Request) -> httpx2.Response:
            data = json.loads(request.content)
            number = prompts.index(data["messages"][0]["content"])
            assert number not in seen
            seen.add(number)
            if len(seen) == len(prompts):
                all_dispatched.set()
            await all_dispatched.wait()
            clock.set((number + 1) / 1000)

            if str(request.url) == ANTHROPIC_URL:
                return httpx2.Response(200, json=message(text=answers[number]))
            if not data.get("stream", False):
                return httpx2.Response(200, json=completion(text=answers[number]))
            if number == 9:
                body = StreamingBody(b"private-mixed-rate-limit-body")
                bodies[number] = body
                return body.response(429, {"Retry-After": "2"})

            content = sse_event(stream_chunk({"content": answers[number]}))
            prefix = [ROLE, *([sse_event(stream_chunk())] * number), content]
            if number == 10:
                body = StreamingBody(*prefix, b"data: private-mixed-malformed-frame\n\n")
            elif number == 11:
                body = StreamingBody(*prefix, tail=never_finishes())
            elif number == 12:
                body = StreamingBody(*prefix, tail=interrupted(httpx2.ReadTimeout))
            elif number == 13:
                body = StreamingBody(*prefix, tail=interrupted(httpx2.RemoteProtocolError))
            else:
                body = StreamingBody(*prefix, FINISH, DONE)
            bodies[number] = body
            return body.response()

        upstream.reply = reply
        async with (
            loopback_server(app, monkeypatch) as url,
            httpx2.AsyncClient(
                base_url=url,
                headers=auth,
                trust_env=False,
                timeout=3,
            ) as client,
        ):

            async def send_request(number: int) -> None:
                stream = number < 4 or number >= 9
                alias = ANTHROPIC_ALIAS if 6 <= number <= 8 else MODEL_ALIAS
                payload = {
                    "model": alias,
                    "messages": [{"role": "user", "content": prompts[number]}],
                    "stream": stream,
                }
                if number == 11:
                    async with client.stream("POST", CHAT_PATH, json=payload) as result:
                        assert result.status_code == 200
                        response_ids[number] = result.headers["x-tensorstand-request-id"]
                        async for line in result.aiter_lines():
                            if answers[number] in line:
                                assert sum(answer in line for answer in answers) == 1
                                break
                        else:
                            pytest.fail("Cancelled request never received its own early delta")
                    return

                result = await client.post(CHAT_PATH, json=payload)
                response_ids[number] = result.headers["x-tensorstand-request-id"]
                if number == 9:
                    assert result.status_code == 429 and result.headers["retry-after"] == "2"
                    assert result.json()["error"]["request_id"] == response_ids[number]
                    assert result.json()["error"]["code"] == "UPSTREAM_RATE_LIMITED"
                    return

                assert result.status_code == 200
                assert [answer for answer in answers if answer in result.text] == [answers[number]]
                if stream:
                    frames = wire_events(result)
                    assert (frames[-1] == "[DONE]") == (number < 4)
                else:
                    assert result.json()["choices"][0]["message"]["content"] == answers[number]

            async with asyncio.TaskGroup() as requests:
                for number in range(len(prompts)):
                    requests.create_task(send_request(number))
            await asyncio.wait_for(bodies[11].closed.wait(), 2)
        assert seen == set(range(len(prompts)))

    asyncio.run(run())
    assert len(upstream.attempts) == len(response_ids) == len(set(response_ids.values())) == 14
    assert len(bodies) == 9 and all(body.closes == 1 for body in bodies.values())
    assert bodies[9].reads == 0 and (upstream.opened, upstream.closed) == (1, 1)
    records = events(caplog)
    assert len(records) == len(prompts)
    failures = {
        9: ("UPSTREAM_RATE_LIMITED", "upstream_response"),
        10: ("UPSTREAM_INVALID_RESPONSE", "upstream_response"),
        11: ("CLIENT_DISCONNECTED", None),
        12: ("UPSTREAM_TIMEOUT", "upstream_read"),
        13: ("UPSTREAM_CONNECTION_FAILED", None),
    }
    for number, request_id in response_ids.items():
        (entry,) = [entry for entry in records if entry["request_id"] == request_id]
        assert entry["event"] == ("request.failed" if number >= 9 else "request.completed")
        assert entry["provider"] == ("anthropic" if 6 <= number <= 8 else "openai")
        assert (
            entry["status_code"] == entry["upstream_status_code"] == (429 if number == 9 else 200)
        )
        assert (entry.get("error_code"), entry.get("phase")) == failures.get(number, (None, None))
        stream = number < 4 or number >= 9
        assert entry["stream_requested"] is stream
        if not stream:
            assert (
                not {"stream_outcome", "chunks_forwarded", "ttft_ms", "last_provider_event_type"}
                & entry.keys()
            )
        elif number == 9:
            assert (
                entry["stream_outcome"] == "failed_before_headers"
                and entry["chunks_forwarded"] == 0
            )
            assert "ttft_ms" not in entry and "last_provider_event_type" not in entry
        else:
            complete = number < 4
            assert entry["stream_outcome"] == (
                "completed" if complete else "client_disconnected" if number == 11 else "incomplete"
            )
            assert entry["chunks_forwarded"] == number + (3 if complete else 2)
            assert entry["ttft_ms"] == float(number + 1)
            assert entry["last_provider_event_type"] == ("done" if complete else "content")
    logged = repr(records) + caplog.text
    assert all(
        canary not in logged
        for canary in (
            *prompts,
            *answers,
            provider_key,
            anthropic_key,
            configured_gateway_key,
            "private-mixed-rate-limit-body",
            "private-mixed-malformed-frame",
            "private-mixed-read-fault",
        )
    )
