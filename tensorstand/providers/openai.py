import re
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from contextlib import AbstractAsyncContextManager, aclosing, asynccontextmanager
from dataclasses import dataclass
from enum import Enum, auto
from typing import get_args

import httpx2
from pydantic import SecretStr, ValidationError

from ..errors import ErrorCode, GatewayError
from ..json_payload import decode_json, media_type
from ..models import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatRequest,
    FailurePhase,
    FinishReason,
    ProviderEventType,
    RequestContext,
    StrictModel,
)
from .sse import sse_data
from .transport import completion_response, identity_body, post_completion

CHAT_COMPLETIONS_URL = "https://api.openai.com/v1/chat/completions"
TEXT_FINISH_REASONS = frozenset(get_args(FinishReason.__value__))
MODEL_SNAPSHOT_SUFFIX = re.compile(r"-[0-9]{4}-[0-9]{2}-[0-9]{2}")


class ChunkSequence(Enum):
    ACTIVE = auto()
    FINISH_RECEIVED = auto()
    USAGE_RECEIVED = auto()


@dataclass(frozen=True, slots=True)
class OpenAIStream:
    chunks: AbstractAsyncContextManager[AsyncIterator[ChatCompletionChunk]]
    total_deadline_s: float


def remove_empty_fields(data: dict[str, object], empty_fields: Mapping[str, object]) -> None:
    for name, empty in empty_fields.items():
        value = data.pop(name, None)
        if value is not None and value != empty:
            raise GatewayError(ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE)


def check_usage_details(usage: object) -> None:
    if not isinstance(usage, dict):
        return
    for key in ("prompt_tokens_details", "completion_tokens_details"):
        details = usage.pop(key, None)
        if details is None:
            continue
        if not isinstance(details, dict) or any(
            count is not None and (type(count) is not int or count < 0)
            for count in details.values()
        ):
            raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
        if details.get("audio_tokens"):
            raise GatewayError(ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE)


def discard_metadata(data: dict[str, object], *fields: str) -> None:
    for name in fields:
        metadata = data.pop(name, None)
        if metadata is not None and not isinstance(metadata, str):
            raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
    remove_empty_fields(data, {"metadata": {}, "moderation": None})


def validate_response[Result: StrictModel](model: type[Result], data: object) -> Result:
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        errors = exc.errors(include_url=False, include_context=False, include_input=False)
        if all(
            error["type"] == "extra_forbidden" and error["loc"][:1] != ("usage",)
            for error in errors
        ):
            raise GatewayError(ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE) from None
        raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE) from None


def validate_completion(data: object) -> ChatCompletion:
    if not isinstance(data, dict) or "error" in data:
        raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
    object_type = data.get("object")
    if object_type == "chat.completion.chunk":
        raise GatewayError(ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE)
    if object_type != "chat.completion":
        raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)

    discard_metadata(data, "service_tier", "system_fingerprint")
    check_usage_details(data.get("usage"))

    choices = data.get("choices")
    if isinstance(choices, list):
        if len(choices) > 1:
            raise GatewayError(ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE)
        if choices and isinstance(choices[0], dict):
            choice = choices[0]
            remove_empty_fields(choice, {"logprobs": None})
            reason = choice.get("finish_reason")
            if "delta" in choice or (isinstance(reason, str) and reason not in TEXT_FINISH_REASONS):
                raise GatewayError(ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE)
            message = choice.get("message")
            if isinstance(message, dict):
                remove_empty_fields(
                    message,
                    {
                        "refusal": "",
                        "annotations": [],
                        "tool_calls": [],
                        "function_call": None,
                        "audio": None,
                    },
                )
                if isinstance(message.get("content"), list):
                    raise GatewayError(ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE)

    return validate_response(ChatCompletion, data)


def validate_chunk(payload: bytes) -> ChatCompletionChunk:
    try:
        data = decode_json(payload)
    except (ValueError, RecursionError):
        raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE) from None
    if (
        not isinstance(data, dict)
        or data.get("object") != "chat.completion.chunk"
        or "error" in data
    ):
        raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)

    discard_metadata(data, "service_tier", "system_fingerprint", "obfuscation")
    choices = data.get("choices")
    if isinstance(choices, list):
        if len(choices) > 1:
            raise GatewayError(ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE)
        if choices and isinstance(choices[0], dict):
            choice = choices[0]
            remove_empty_fields(choice, {"logprobs": None})
            reason = choice.get("finish_reason")
            if isinstance(reason, str) and reason not in TEXT_FINISH_REASONS:
                raise GatewayError(ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE)
            delta = choice.get("delta")
            if isinstance(delta, dict):
                remove_empty_fields(
                    delta,
                    {
                        "refusal": "",
                        "tool_calls": [],
                        "function_call": None,
                        "audio": None,
                        "annotations": [],
                    },
                )
                if isinstance(delta.get("content"), list) or delta.get("role") in (
                    "tool",
                    "function",
                ):
                    raise GatewayError(ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE)

    chunk = validate_response(ChatCompletionChunk, data)
    if chunk.usage is not None:
        prompt = chunk.usage.prompt_tokens_details or {}
        completion = chunk.usage.completion_tokens_details or {}
        if (
            prompt.get("audio_tokens")
            or prompt.get("image_tokens")
            or completion.get("audio_tokens")
        ):
            raise GatewayError(ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE)
    return chunk


async def stream_chunks(
    body: AsyncIterator[bytes],
    *,
    model: str,
    alias: str,
    credential: str,
    include_usage: bool,
    context: RequestContext,
) -> AsyncGenerator[ChatCompletionChunk, None]:
    state = ChunkSequence.ACTIVE
    identity: tuple[str, int, str] | None = None
    index: int | None = None
    text_tail = ""
    overlap = len(credential) - 1
    async with aclosing(sse_data(body)) as events:
        async for event in events:
            if event == b"[DONE]":
                if state is ChunkSequence.ACTIVE:
                    raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
                context.last_provider_event_type = ProviderEventType.DONE
                return
            chunk = validate_chunk(event)
            reported_identity = (chunk.id, chunk.created, chunk.model)
            if identity is None:
                # A floating OpenAI model alias can return its dated snapshot.
                if chunk.model != model and not (
                    chunk.model.startswith(model)
                    and MODEL_SNAPSHOT_SUFFIX.fullmatch(chunk.model[len(model) :])
                ):
                    raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
                identity = reported_identity
            elif identity != reported_identity:
                raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)

            if chunk.choices:
                choice = chunk.choices[0]
                if (
                    state is not ChunkSequence.ACTIVE
                    or chunk.usage is not None
                    or (index is not None and choice.index != index)
                ):
                    raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
                index = choice.index
                if choice.finish_reason is not None:
                    state = ChunkSequence.FINISH_RECEIVED
                    event_type = ProviderEventType.FINISH
                elif choice.delta.content:
                    event_type = ProviderEventType.CONTENT
                elif choice.delta.role is not None:
                    event_type = ProviderEventType.ROLE
                else:
                    event_type = ProviderEventType.OTHER_SUPPORTED
                if choice.delta.content:
                    text = text_tail + choice.delta.content
                    if credential in text:
                        raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
                    text_tail = text[-overlap:] if overlap else ""
            else:
                if (
                    state is not ChunkSequence.FINISH_RECEIVED
                    or not include_usage
                    or chunk.usage is None
                ):
                    raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
                state = ChunkSequence.USAGE_RECEIVED
                event_type = ProviderEventType.USAGE

            if credential in chunk.id:
                raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
            context.last_provider_event_type = event_type
            yield chunk.model_copy(update={"model": alias})
    raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE, phase=FailurePhase.UPSTREAM_STREAM_EOF)


class OpenAIProvider:
    def __init__(
        self, client: httpx2.AsyncClient, api_key: SecretStr, total_deadline_s: float
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._total_deadline_s = total_deadline_s

    async def complete(
        self, request: ChatRequest, *, model: str, context: RequestContext
    ) -> ChatCompletion:
        payload = request.model_dump(mode="json", exclude_unset=True)
        payload["model"] = model
        return await post_completion(
            self._client,
            url=CHAT_COMPLETIONS_URL,
            payload=payload,
            api_key=self._api_key,
            total_deadline_s=self._total_deadline_s,
            context=context,
            normalize=validate_completion,
        )

    def stream(self, request: ChatRequest, *, model: str, context: RequestContext) -> OpenAIStream:
        return OpenAIStream(
            self._open_stream(request, model=model, context=context), self._total_deadline_s
        )

    @asynccontextmanager
    async def _open_stream(
        self, request: ChatRequest, *, model: str, context: RequestContext
    ) -> AsyncIterator[AsyncIterator[ChatCompletionChunk]]:
        payload = request.model_dump(mode="json", exclude_unset=True)
        payload["model"] = model
        async with completion_response(
            self._client,
            url=CHAT_COMPLETIONS_URL,
            payload=payload,
            api_key=self._api_key,
            context=context,
            accept="text/event-stream",
        ) as response:
            content_types = response.headers.get_list("content-type")
            if (
                len(content_types) != 1
                or media_type(content_types[0]) != "text/event-stream"
                or response.headers.get("content-encoding", "identity").lower() != "identity"
            ):
                raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
            async with (
                identity_body(response) as body,
                aclosing(
                    stream_chunks(
                        body,
                        model=model,
                        alias=request.model,
                        credential=self._api_key.get_secret_value(),
                        include_usage=bool(
                            request.stream_options and request.stream_options.include_usage
                        ),
                        context=context,
                    )
                ) as chunks,
            ):
                yield chunks
