"""Fixture decoding and a single-call reference client for the offline demo."""

import json
from collections.abc import AsyncGenerator, Callable, Sequence
from dataclasses import dataclass
from typing import Annotated, Any

import httpx2
from openai.types.chat import ChatCompletionChunk as OpenAIChunk
from pydantic import Field, PrivateAttr, SerializerFunctionWrapHandler, model_serializer
from pydantic_core import from_json

from tensorstand.json_payload import decode_json
from tensorstand.models import ChatCompletionChunk, StrictModel
from tensorstand.providers.openai import validate_chunk
from tests.fake_openai import DONE, sse_event, stream_chunk

TOOL_NAME = "record_preview"
ARGUMENT_CANARY = "private-tool-argument-demo-canary"


def tool_call_frames() -> tuple[bytes, ...]:
    fragments = ('{"label":', json.dumps(ARGUMENT_CANARY), "}")
    first_delta = {
        "index": 0,
        "id": "call_demo",
        "type": "function",
        "function": {"name": TOOL_NAME, "arguments": fragments[0]},
    }
    frames = [
        sse_event(stream_chunk({"role": "assistant"})),
        sse_event(stream_chunk({"tool_calls": [first_delta]})),
    ]
    frames.extend(
        sse_event(stream_chunk({"tool_calls": [{"index": 0, "function": {"arguments": part}}]}))
        for part in fragments[1:]
    )
    return (*frames, sse_event(stream_chunk(finish="tool_calls")), DONE)


async def disconnect_after(last_frame: bytes) -> AsyncGenerator[bytes, None]:
    yield last_frame
    raise httpx2.ReadError("Simulated read disconnect during tool arguments")


class DemoToolChunk(ChatCompletionChunk):
    _tool_calls: list[dict[str, object]] | None = PrivateAttr(default=None)
    _tool_finish: bool = PrivateAttr(default=False)

    @model_serializer(mode="wrap")
    def serialize_tool_fields(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        frame: dict[str, Any] = handler(self)
        if self._tool_calls is not None:
            frame["choices"][0]["delta"]["tool_calls"] = self._tool_calls
        if self._tool_finish:
            frame["choices"][0]["finish_reason"] = "tool_calls"
        return frame


def validate_demo_tool_chunk(payload: bytes) -> ChatCompletionChunk:
    # Project the fixed tool fixtures onto the gateway's text chunk model for transport
    # and sequence handling. The serializer restores the tool fields on the SSE wire.
    frame = json.loads(payload)
    choice = frame["choices"][0]
    tool_calls = choice["delta"].pop("tool_calls", None)
    tool_finish = choice["finish_reason"] == "tool_calls"
    if tool_calls is None and not tool_finish:
        return validate_chunk(payload)
    if tool_finish:
        choice["finish_reason"] = "stop"
    base = validate_chunk(json.dumps(frame).encode())
    demo_chunk = DemoToolChunk.model_validate(base.model_dump(exclude_unset=True))
    demo_chunk._tool_calls = tool_calls
    demo_chunk._tool_finish = tool_finish
    return demo_chunk


class PreviewArguments(StrictModel):
    label: Annotated[str, Field(min_length=1)]


@dataclass(frozen=True)
class ToolObservation:
    fragments: int
    finish: str | None
    partial_schema_valid: bool
    strict_json_valid: bool
    strict_schema_valid: bool


def receive_tool_call(
    frames: Sequence[bytes], execute: Callable[[PreviewArguments], None]
) -> ToolObservation:
    """Handle one indexed function call from dispatched SSE data events."""
    done = bool(frames and frames[-1] == b"[DONE]")
    fragments: list[str] = []
    finish = None
    call_id = None
    completion_id = None
    for frame in frames[:-1] if done else frames:
        try:
            chunk = OpenAIChunk.model_validate(decode_json(frame), strict=True)
            (choice,) = chunk.choices
        except (ValueError, RecursionError):
            raise ValueError("Invalid tool stream frame.") from None
        if not chunk.id or (completion_id is not None and chunk.id != completion_id):
            raise ValueError("Invalid tool stream completion identity.")
        completion_id = chunk.id
        if choice.index != 0 or finish is not None:
            raise ValueError("Unexpected tool stream sequence.")
        finish = choice.finish_reason
        if not choice.delta.tool_calls:
            continue
        if len(choice.delta.tool_calls) != 1:
            raise ValueError("Expected one tool call.")
        (tool,) = choice.delta.tool_calls
        function = tool.function
        if tool.index != 0 or function is None:
            raise ValueError("Unexpected tool delta.")
        if tool.id is not None:
            if not tool.id or call_id is not None or tool.type != "function":
                raise ValueError("Invalid tool identity.")
            if function.name != TOOL_NAME:
                raise ValueError("Tool is outside the demo allowlist.")
            call_id = tool.id
        elif call_id is None or function.name is not None or tool.type is not None:
            raise ValueError("Invalid tool continuation.")
        if function.arguments is not None:
            fragments.append(function.arguments)

    arguments = "".join(fragments)
    strict_json_valid = False
    validated = None
    try:
        decoded = decode_json(arguments.encode())
        strict_json_valid = True
        validated = PreviewArguments.model_validate(decoded)
    except (ValueError, RecursionError):
        pass
    if done and finish == "tool_calls" and call_id is not None and validated is not None:
        execute(validated)

    # The permissive result is observed separately and never enters the execution path.
    partial_schema_valid = False
    try:
        PreviewArguments.model_validate(from_json(arguments, allow_partial=True))
        partial_schema_valid = True
    except (ValueError, RecursionError):
        pass
    return ToolObservation(
        len(fragments), finish, partial_schema_valid, strict_json_valid, validated is not None
    )


def show_tool_stream(frames: list[bytes]) -> None:
    recorded: list[PreviewArguments] = []
    observation = receive_tool_call(frames, recorded.append)
    print(
        f"  Tool        fragments={observation.fragments} | finish={observation.finish or 'missing'}"
    )
    print(
        f"              partial_schema_valid={observation.partial_schema_valid} | "
        f"strict_json_valid={observation.strict_json_valid} | "
        f"strict_schema_valid={observation.strict_schema_valid} | executed={len(recorded)}"
    )
