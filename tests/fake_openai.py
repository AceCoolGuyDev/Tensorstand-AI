"""Deterministic OpenAI test transport with no network fallback."""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from hashlib import sha256
from inspect import isawaitable
from typing import Self

import httpx2
import pytest

UPSTREAM_URL = "https://api.openai.com/v1/chat/completions"
UPSTREAM_MODEL = "configured-openai-model"
ANSWER = "private-provider-completion-test-canary"
USAGE = {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10}
DONE = b"data: [DONE]\n\n"


def completion(
    *, text: str = ANSWER, finish_reason: str = "length", index: int = 0
) -> dict[str, object]:
    return {
        "id": "chatcmpl_fake",
        "object": "chat.completion",
        "created": 1795737600,
        "model": UPSTREAM_MODEL,
        "choices": [
            {
                "index": index,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
            }
        ],
        "usage": USAGE.copy(),
    }


def stream_chunk(
    delta: dict[str, object] | None = None,
    *,
    finish: str | None = None,
    index: int = 0,
    **fields: object,
) -> dict[str, object]:
    return {
        "id": "chatcmpl_fake_stream",
        "object": "chat.completion.chunk",
        "created": 1795737600,
        "model": UPSTREAM_MODEL,
        "choices": [{"index": index, "delta": delta or {}, "finish_reason": finish}],
        **fields,
    }


def sse_event(data: object) -> bytes:
    return b"data: " + json.dumps(data, ensure_ascii=False).encode() + b"\n\n"


class StreamingBody(httpx2.AsyncByteStream):
    def __init__(self, *chunks: bytes, tail: AsyncGenerator[bytes, None] | None = None) -> None:
        self.chunks = chunks
        self.tail = tail
        self.reads = 0
        self.closes = 0
        self.closed = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            self.reads += 1
            yield chunk
        if self.tail is not None:
            async for chunk in self.tail:
                self.reads += 1
                yield chunk

    async def aclose(self) -> None:
        if self.tail is not None:
            await self.tail.aclose()
        await asyncio.sleep(0)
        self.closes += 1
        self.closed.set()

    def response(self, status: int = 200, headers: dict[str, str] | None = None) -> httpx2.Response:
        return httpx2.Response(
            status,
            headers={"Content-Type": "text/event-stream"} | (headers or {}),
            stream=self,
        )


def payload_fingerprint(payload: object) -> str:
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Attempt:
    payload_sha256: str
    timeouts: object


class FakeOpenAI(httpx2.MockTransport):
    def __init__(
        self, *, provider_key: str, gateway_keys: tuple[str, ...], model: str = UPSTREAM_MODEL
    ) -> None:
        self.attempts: list[Attempt] = []
        self.opened = 0
        self.closed = 0
        self.reply: Callable[[httpx2.Request], httpx2.Response | Awaitable[httpx2.Response]] = (
            lambda _: httpx2.Response(200, json=completion())
        )
        self._provider_key = provider_key
        self._gateway_keys = gateway_keys
        self._model = model
        super().__init__(self._respond)

    async def _respond(self, request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content)
        self.attempts.append(
            Attempt(payload_fingerprint(payload), request.extensions.get("timeout"))
        )
        if self.opened != self.closed + 1:
            pytest.fail("Provider request fell outside the application's lifespan")
        if request.method != "POST" or str(request.url) != UPSTREAM_URL:
            pytest.fail("Provider received an unexpected method or destination")
        if payload.get("model") != self._model:
            pytest.fail("Provider did not receive the configured model")
        if request.headers.get_list("authorization") != [f"Bearer {self._provider_key}"]:
            pytest.fail("Provider did not receive exactly its own credential")
        if {"cookie", "x-request-id", "x-tensorstand-request-id"} & request.headers.keys():
            pytest.fail("Provider received client-only headers")
        wire = repr(request.headers.raw) + request.content.decode()
        if any(key in wire for key in self._gateway_keys):
            pytest.fail("Provider received a gateway credential")
        reply = self.reply(request)
        return await reply if isawaitable(reply) else reply

    async def __aenter__(self) -> Self:
        self.opened += 1
        return self

    async def aclose(self) -> None:
        self.closed += 1
