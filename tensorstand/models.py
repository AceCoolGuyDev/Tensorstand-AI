from dataclasses import dataclass, field
from enum import StrEnum
from time import perf_counter
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

MAX_MESSAGES = 100
MAX_MESSAGE_CHARACTERS = 32_000
MAX_TOTAL_CHARACTERS = 128_000
MAX_COMPLETION_TOKENS = 8192
MAX_UNIX_TIMESTAMP = 253_402_300_799  # Last whole second in year 9999 (UTC).
UNSUPPORTED_FEATURE = "unsupported_feature"


def utf8_text(value: str) -> str:
    # json.loads accepts escaped lone surrogates, which cannot be sent as UTF-8.
    value.encode("utf-8")
    return value


type Text = Annotated[str, AfterValidator(utf8_text)]
type NonBlankText = Annotated[Text, Field(pattern=r"\S")]
type CreationTimestamp = Annotated[int, Field(ge=0, le=MAX_UNIX_TIMESTAMP)]
type Temperature = Annotated[int | Annotated[float, Field(allow_inf_nan=False)], Field(ge=0, le=2)]
type MaxCompletionTokens = Annotated[int, Field(ge=1, le=MAX_COMPLETION_TOKENS)]
type FinishReason = Literal["stop", "length", "content_filter"]
type ProviderName = Literal["openai", "anthropic"]


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


class ChatMessage(StrictModel):
    role: Literal["system", "developer", "user", "assistant"]
    content: Annotated[Text, Field(min_length=1, max_length=MAX_MESSAGE_CHARACTERS)]

    @field_validator("role", "content", mode="before")
    @classmethod
    def text_messages_only(cls, value: object, info: ValidationInfo) -> object:
        if (info.field_name == "role" and value in ("tool", "function")) or (
            info.field_name == "content" and isinstance(value, list)
        ):
            raise PydanticCustomError(UNSUPPORTED_FEATURE, "Only text messages are supported.")
        return value


class StreamOptions(StrictModel):
    include_usage: bool = False


class ChatRequest(StrictModel):
    model: Annotated[Text, Field(min_length=1)]
    messages: Annotated[list[ChatMessage], Field(min_length=1, max_length=MAX_MESSAGES)]
    stream: bool = False
    stream_options: StreamOptions | None = None
    temperature: Temperature | None = None
    max_completion_tokens: MaxCompletionTokens | None = None
    n: int = 1

    @field_validator("n")
    @classmethod
    def single_choice(cls, value: int) -> int:
        if value != 1:
            raise PydanticCustomError(UNSUPPORTED_FEATURE, "Only one choice is supported.")
        return value

    @field_validator("stream_options", "temperature", "max_completion_tokens", mode="before")
    @classmethod
    def optional_fields_cannot_be_null(cls, value: object) -> object:
        if value is None:
            raise ValueError("Omit unused optional parameters.")
        return value

    @model_validator(mode="after")
    def validate_options_and_size(self) -> Self:
        if self.stream_options is not None and not self.stream:
            raise PydanticCustomError(UNSUPPORTED_FEATURE, "Stream options require streaming.")
        if sum(len(message.content) for message in self.messages) > MAX_TOTAL_CHARACTERS:
            raise ValueError("Total message content exceeds the limit.")
        return self


class AssistantMessage(StrictModel):
    role: Literal["assistant"]
    content: Text


class CompletionChoice(StrictModel):
    index: NonNegativeInt
    message: AssistantMessage
    finish_reason: FinishReason


class CompletionUsage(StrictModel):
    prompt_tokens: NonNegativeInt
    completion_tokens: NonNegativeInt
    total_tokens: NonNegativeInt

    @model_validator(mode="after")
    def validate_total(self) -> Self:
        if self.total_tokens != self.prompt_tokens + self.completion_tokens:
            raise ValueError("Inconsistent token counts.")
        return self


class ChatCompletion(StrictModel):
    id: NonBlankText
    object: Literal["chat.completion"]
    created: CreationTimestamp
    model: NonBlankText
    choices: Annotated[list[CompletionChoice], Field(min_length=1, max_length=1)]
    usage: CompletionUsage | None = None


class ChunkUsage(CompletionUsage):
    prompt_tokens_details: (
        dict[
            Literal[
                "audio_tokens", "cache_write_tokens", "cached_tokens", "image_tokens", "text_tokens"
            ],
            NonNegativeInt | None,
        ]
        | None
    ) = None
    completion_tokens_details: (
        dict[
            Literal[
                "accepted_prediction_tokens",
                "audio_tokens",
                "reasoning_tokens",
                "rejected_prediction_tokens",
                "text_tokens",
            ],
            NonNegativeInt | None,
        ]
        | None
    ) = None


class CompletionDelta(StrictModel):
    role: Literal["assistant"] | None = None
    content: Text | None = None


class ChunkChoice(StrictModel):
    index: NonNegativeInt
    delta: CompletionDelta
    finish_reason: FinishReason | None = None


class ChatCompletionChunk(StrictModel):
    id: NonBlankText
    object: Literal["chat.completion.chunk"]
    created: CreationTimestamp
    model: NonBlankText
    choices: Annotated[list[ChunkChoice], Field(max_length=1)]
    usage: ChunkUsage | None = None


class FailurePhase(StrEnum):
    AUTHENTICATION = "authentication"
    REQUEST_VALIDATION = "request_validation"
    MODEL_RESOLUTION = "model_resolution"
    UPSTREAM_CONNECT = "upstream_connect"
    UPSTREAM_WRITE = "upstream_write"
    UPSTREAM_READ = "upstream_read"
    UPSTREAM_POOL = "upstream_pool"
    UPSTREAM_DEADLINE = "upstream_deadline"
    UPSTREAM_RESPONSE = "upstream_response"
    UPSTREAM_STREAM_EOF = "upstream_stream_eof"
    INTERNAL = "internal"


class StreamOutcome(StrEnum):
    FAILED_BEFORE_HEADERS = "failed_before_headers"
    INCOMPLETE = "incomplete"
    COMPLETED = "completed"
    CLIENT_DISCONNECTED = "client_disconnected"
    UNKNOWN = "unknown"


class StreamStage(StrEnum):
    UPSTREAM_HEADERS = "upstream_headers"
    FIRST_EVENT = "first_event"
    BODY = "body"
    PROVIDER_DONE = "provider_done"


class ProviderEventType(StrEnum):
    ROLE = "role"
    CONTENT = "content"
    FINISH = "finish"
    USAGE = "usage"
    DONE = "done"
    OTHER_SUPPORTED = "other_supported"


@dataclass(slots=True)
class RequestContext:
    """Correlation and safe diagnostics for a single HTTP request."""

    request_id: str
    started_at: float = field(default_factory=perf_counter, kw_only=True, repr=False)
    error_code: str | None = None
    provider: ProviderName | None = None
    model_alias: str | None = None
    upstream_model: str | None = None
    upstream_status_code: int | None = None
    phase: FailurePhase | None = None
    stream_requested: bool | None = None
    stream_stage: StreamStage | None = None
    stream_completed: bool = False
    client_disconnected: bool = False
    ttft_ms: float | None = None
    chunks_forwarded: int = 0
    last_provider_event_type: ProviderEventType | None = None
    usage: CompletionUsage | None = None
