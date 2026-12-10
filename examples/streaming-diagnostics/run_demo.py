"""Exercise Tensorstand's streaming diagnostics with a local fake OpenAI provider."""

import asyncio
import json
import logging
import sys
from collections.abc import AsyncGenerator, Callable
from contextlib import nullcontext
from hashlib import sha256
from io import StringIO
from pathlib import Path
from secrets import token_urlsafe
from typing import Any
from unittest.mock import patch

import httpx2
from fastapi.testclient import TestClient
from pydantic import SecretStr


async def interrupted_stream(last_frame: bytes) -> AsyncGenerator[bytes, None]:
    yield last_frame
    raise httpx2.RemoteProtocolError("Simulated provider disconnect")


async def collect_sse(body: bytes) -> list[bytes]:
    from tensorstand.providers.sse import sse_data

    async def response_bytes() -> AsyncGenerator[bytes, None]:
        yield body

    return [frame async for frame in sse_data(response_bytes())]


def show_result(
    response: httpx2.Response,
    entry: dict[str, Any],
    describe: Callable[[list[bytes]], None] | None = None,
) -> None:
    request_id = response.headers["x-tensorstand-request-id"]
    assert request_id == entry["request_id"]
    assert response.status_code == entry["status_code"]

    print(f"  Client      HTTP {response.status_code}")
    print(f"  Response ID {request_id}")
    if response.headers["content-type"].startswith("text/event-stream"):
        frames = asyncio.run(collect_sse(response.content))
        done = bool(frames and frames[-1] == b"[DONE]")
        chunks = frames[:-1] if done else frames
        assert done == (entry["stream_outcome"] == "completed")
        assert len(chunks) == entry["chunks_forwarded"]
        if describe is None:
            answer = "".join(
                json.loads(chunk)["choices"][0]["delta"].get("content", "") for chunk in chunks
            )
            if answer:
                print(f"  Text        {answer.rstrip()}")
        else:
            describe(frames)
        print(f"  SSE         [DONE] {'received' if done else 'missing'}")
    else:
        error = response.json()["error"]
        assert (error["code"], error["request_id"]) == (entry["error_code"], request_id)
        print(f"  JSON error  {error['code']}")

    print(f"  Log ID      {entry['request_id']} | {entry['event']}")
    print(
        f"              stream_outcome={entry['stream_outcome']} | "
        f"chunks_forwarded={entry['chunks_forwarded']}"
    )
    if "ttft_ms" in entry:
        print(f"              ttft_ms={entry['ttft_ms']}")
    if "last_provider_event_type" in entry:
        print(
            f"              last_provider_event_type={entry['last_provider_event_type']} | "
            f"stream_stage={entry['stream_stage']}"
        )
    if "error_code" in entry:
        phase = f" | phase={entry['phase']}" if "phase" in entry else ""
        print(f"              error_code={entry['error_code']}{phase}")


def main() -> None:
    from tool_stream_demo import (
        ARGUMENT_CANARY,
        disconnect_after,
        show_tool_stream,
        tool_call_frames,
        validate_demo_tool_chunk,
    )

    from tensorstand import request_logging
    from tensorstand.config import Settings
    from tensorstand.main import create_app
    from tensorstand.providers import openai as openai_provider
    from tests.fake_openai import (
        DONE,
        UPSTREAM_MODEL,
        FakeOpenAI,
        StreamingBody,
        sse_event,
        stream_chunk,
    )

    client_key = token_urlsafe(32)
    fake_provider_key = "local-streaming-demo-provider-key"
    settings = Settings(
        log_level="INFO",
        gateway_key_sha256=SecretStr(sha256(client_key.encode()).hexdigest()),
        openai_api_key=SecretStr(fake_provider_key),
        openai_model=UPSTREAM_MODEL,
    )
    upstream = FakeOpenAI(provider_key=fake_provider_key, gateway_keys=(client_key,))
    deltas = (
        "A gateway ",
        "streams text ",
        "to the ",
        "client as ",
        "the provider ",
        "generates it.",
    )
    frames = [sse_event(stream_chunk({"role": "assistant"}))]
    frames.extend(sse_event(stream_chunk({"content": delta})) for delta in deltas)
    finish = sse_event(stream_chunk(finish="stop"))
    tool_frames = tool_call_frames()
    demo_tool_cases = {"Complete tool call", "Interrupted tool arguments"}
    cases = {
        "Normal completion": (
            StreamingBody(*frames, finish, DONE).response(),
            (200, "completed", 8, None),
        ),
        "Interrupted SSE": (
            StreamingBody(*frames[:3], tail=interrupted_stream(frames[3])).response(),
            (200, "incomplete", 4, "UPSTREAM_CONNECTION_FAILED"),
        ),
        "Provider rate limit": (
            httpx2.Response(429, json={"error": {"message": "Simulated rate limit"}}),
            (429, "failed_before_headers", 0, "UPSTREAM_RATE_LIMITED"),
        ),
        "Complete tool call": (
            StreamingBody(*tool_frames).response(),
            (200, "completed", 5, None),
        ),
        "Interrupted tool arguments": (
            StreamingBody(*tool_frames[:2], tail=disconnect_after(tool_frames[2])).response(),
            (200, "incomplete", 3, "UPSTREAM_CONNECTION_FAILED"),
        ),
        "Tool stream with standard decoder": (
            StreamingBody(*tool_frames).response(),
            (200, "incomplete", 1, "UPSTREAM_UNSUPPORTED_RESPONSE"),
        ),
    }

    def reply(request: httpx2.Request) -> httpx2.Response:
        title = json.loads(request.content)["messages"][0]["content"]
        return cases[title][0]

    upstream.reply = reply
    app = create_app(settings, provider_transport=upstream)
    logger = request_logging.logger
    original_level = logger.level

    print("Why HTTP 200 Doesn't Mean Your AI Request Succeeded")
    print("Simulated OpenAI provider | No API key required")
    print("Tool-call cases use a demo-only decoder. The standard decoder supports text chat.")
    with StringIO() as logs, TestClient(app) as client:
        handler = logging.StreamHandler(logs)
        handler.setFormatter(request_logging.JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        try:
            for title, (_, expected) in cases.items():
                demo_tools = title in demo_tool_cases
                decoder = (
                    patch.object(openai_provider, "validate_chunk", new=validate_demo_tool_chunk)
                    if demo_tools
                    else nullcontext()
                )
                with decoder:
                    response = client.post(
                        "/v1/chat/completions",
                        headers={"Authorization": f"Bearer {client_key}"},
                        json={
                            "model": settings.model_alias,
                            "messages": [{"role": "user", "content": title}],
                            "stream": True,
                        },
                    )
                log = logs.getvalue()
                entry = json.loads(log)
                logs.seek(0)
                logs.truncate()
                if demo_tools:
                    assert ARGUMENT_CANARY in response.text
                assert ARGUMENT_CANARY not in log
                assert (
                    response.status_code,
                    entry["stream_outcome"],
                    entry["chunks_forwarded"],
                    entry.get("error_code"),
                ) == expected, entry
                print(f"\n{title}")
                show_result(response, entry, show_tool_stream if demo_tools else None)
        finally:
            logger.removeHandler(handler)
            logger.setLevel(original_level)


if __name__ == "__main__":
    # This checkout runs from source. Python starts with the script directory on sys.path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    main()
