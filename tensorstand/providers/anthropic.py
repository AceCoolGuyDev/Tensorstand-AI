"""Adapter for the text-only subset of Anthropic Messages."""

from time import time
from typing import Annotated, Literal

import httpx2
from pydantic import Field, NonNegativeInt, ValidationError

from ..config import AnthropicSettings
from ..errors import ErrorCode, GatewayError
from ..models import (
    AssistantMessage,
    ChatCompletion,
    ChatRequest,
    CompletionChoice,
    CompletionUsage,
    FinishReason,
    RequestContext,
    StrictModel,
    Text,
)
from .transport import post_completion

MESSAGES_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"

FINISH_REASONS: dict[str, FinishReason] = {
    "end_turn": "stop",
    "max_tokens": "length",
    "stop_sequence": "stop",
}

type NonBlankText = Annotated[Text, Field(pattern=r"\S")]


class AnthropicUsage(StrictModel):
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    cache_creation_input_tokens: NonNegativeInt | None = None
    cache_read_input_tokens: NonNegativeInt | None = None
    cache_creation: dict[str, NonNegativeInt] | None = None
    output_tokens_details: dict[str, NonNegativeInt] | None = None
    server_tool_use: dict[str, NonNegativeInt] | None = None
    inference_geo: Text | None = None
    service_tier: Text | None = None
    speed: Text | None = None

    def normalized(self) -> CompletionUsage:
        cache_writes = self.cache_creation_input_tokens or 0
        # The TTL breakdown accounts for the same writes as the aggregate.
        if self.cache_creation is not None and sum(self.cache_creation.values()) != cache_writes:
            raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)

        output_details = self.output_tokens_details or {}
        if output_details.get("thinking_tokens", 0) > self.output_tokens:
            raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
        if any(output_details.values()) or any((self.server_tool_use or {}).values()):
            raise GatewayError(ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE)

        prompt_tokens = self.input_tokens + cache_writes + (self.cache_read_input_tokens or 0)
        return CompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=self.output_tokens,
            total_tokens=prompt_tokens + self.output_tokens,
        )


class AnthropicMessage(StrictModel):
    id: NonBlankText
    type: Literal["message"]
    role: Literal["assistant"]
    model: NonBlankText
    content: list[dict[str, object]]
    stop_reason: NonBlankText
    stop_sequence: Annotated[Text, Field(min_length=1)] | None = None
    usage: AnthropicUsage | None = None
    container: dict[str, object] | None = None
    diagnostics: dict[str, object] | None = None
    stop_details: dict[str, object] | None = None


class AnthropicTextBlock(StrictModel):
    type: Literal["text"]
    text: Text
    citations: list[dict[str, object]] | None = None


def normalize_message(data: object) -> ChatCompletion:
    if isinstance(data, dict) and "error" in data:
        raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
    try:
        message = AnthropicMessage.model_validate(data)
        finish_reason = FINISH_REASONS.get(message.stop_reason)
        if (
            finish_reason is None
            or not message.content
            or any(
                item is not None
                for item in (message.container, message.diagnostics, message.stop_details)
            )
        ):
            raise GatewayError(ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE)
        if (message.stop_reason == "stop_sequence") != (message.stop_sequence is not None):
            raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)

        text = join_text_blocks(message.content)
        usage = message.usage.normalized() if message.usage is not None else None
        return ChatCompletion(
            id=message.id,
            object="chat.completion",
            created=int(time()),
            model=message.model,
            choices=[
                CompletionChoice(
                    index=0,
                    message=AssistantMessage(role="assistant", content=text),
                    finish_reason=finish_reason,
                )
            ],
            usage=usage,
        )
    except ValidationError as exc:
        errors = exc.errors(include_url=False, include_context=False, include_input=False)
        if all(error["type"] == "extra_forbidden" for error in errors):
            raise GatewayError(ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE) from None
        raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE) from None


def join_text_blocks(blocks: list[dict[str, object]]) -> str:
    parts = []
    for block in blocks:
        kind = block.get("type")
        if not isinstance(kind, str) or not kind.strip():
            raise GatewayError(ErrorCode.UPSTREAM_INVALID_RESPONSE)
        if kind != "text":
            raise GatewayError(ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE)
        text_block = AnthropicTextBlock.model_validate(block)
        if text_block.citations:
            raise GatewayError(ErrorCode.UPSTREAM_UNSUPPORTED_RESPONSE)
        parts.append(text_block.text)
    return "".join(parts)


def translate_request(
    request: ChatRequest, *, model: str, default_max_tokens: int
) -> dict[str, object]:
    if request.stream or "temperature" in request.model_fields_set:
        raise GatewayError(ErrorCode.UNSUPPORTED_FEATURE)

    messages = request.messages
    system = None
    if messages[0].role == "system":
        system = messages[0].content
        messages = messages[1:]

    # Anthropic combines adjacent turns and treats a final assistant message as prefill.
    if (
        not messages
        or messages[-1].role != "user"
        or any(
            message.role != ("user" if index % 2 == 0 else "assistant")
            for index, message in enumerate(messages)
        )
    ):
        raise GatewayError(ErrorCode.UNSUPPORTED_FEATURE)

    payload: dict[str, object] = {
        "model": model,
        "messages": [message.model_dump(mode="json") for message in messages],
        "max_tokens": request.max_completion_tokens or default_max_tokens,
        "stream": False,
    }
    if system is not None:
        payload["system"] = system
    return payload


class AnthropicProvider:
    def __init__(
        self, client: httpx2.AsyncClient, settings: AnthropicSettings, total_deadline_s: float
    ) -> None:
        self._client = client
        self._settings = settings
        self._total_deadline_s = total_deadline_s

    async def complete(
        self, request: ChatRequest, *, model: str, context: RequestContext
    ) -> ChatCompletion:
        payload = translate_request(
            request, model=model, default_max_tokens=self._settings.default_max_tokens
        )
        return await post_completion(
            self._client,
            url=MESSAGES_URL,
            payload=payload,
            api_key=self._settings.api_key,
            total_deadline_s=self._total_deadline_s,
            context=context,
            normalize=normalize_message,
            headers={"anthropic-version": API_VERSION},
        )
